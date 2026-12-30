"""LiteLLM client calls to Claude are priced like the Anthropic integration (BACK-3992).

Anthropic charges a one-hour cache write at twice the input rate and a
five-minute write at 1.25 times. LiteLLM hands the split over under
``prompt_tokens_details.cache_creation_token_details`` and folds every cache
token into ``prompt_tokens``. The row must carry the split and count only the
uncached prompt as input, or the write is priced at the five-minute rate and
billed a second time inside the input count.

Every call here is a real ``litellm.completion`` or ``litellm.acompletion``
against a local Anthropic-shaped upstream, so the usage is LiteLLM's own.
"""
import asyncio
import datetime
import logging
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("litellm")

import litellm  # noqa: E402
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig  # noqa: E402
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (  # noqa: E402
    VertexAIAnthropicConfig,
)

from revenium_middleware._core import cache_tokens  # noqa: E402
from revenium_middleware.litellm.client import middleware as mw  # noqa: E402

from . import fake_anthropic_upstream, fake_bedrock_upstream, fake_openai_upstream  # noqa: E402

ANTHROPIC_MODEL = "anthropic/claude-haiku-4-5"
MESSAGES = [{"role": "user", "content": "Say ok"}]
CONTRADICTION_WARNING = "Usage counts contradict each other"


def anthropic_usage(input_tokens=16, cache_read=0, five_minute=0, one_hour=3000):
    return {
        "input_tokens": input_tokens,
        "output_tokens": 6,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": five_minute + one_hour,
        "cache_creation": {"ephemeral_5m_input_tokens": five_minute, "ephemeral_1h_input_tokens": one_hour},
    }


def run_in_own_thread(coro):
    thread = threading.Thread(target=asyncio.run, args=(coro,))
    thread.start()
    thread.join()
    return thread


@pytest.fixture
def payloads():
    recorded = []
    with patch.object(mw, "run_async_in_thread", side_effect=run_in_own_thread), \
            patch.object(mw, "submit_ai_event", side_effect=lambda op, args: recorded.append(args)):
        yield recorded


@pytest.fixture
def anthropic_upstream():
    servers = []

    def start(usage):
        server = fake_anthropic_upstream.start_upstream(usage)
        servers.append(server)
        return fake_anthropic_upstream.api_base(server)

    yield start
    fake_anthropic_upstream.stop_upstreams(servers)


def call_kwargs(api_base, **extra):
    return {"model": ANTHROPIC_MODEL, "messages": MESSAGES, "api_base": api_base, "api_key": "sk-ant-fake", **extra}


def sync_call(api_base):
    return litellm.completion(**call_kwargs(api_base))


def sync_stream(api_base):
    return list(litellm.completion(**call_kwargs(api_base, stream=True)))


def async_call(api_base):
    return asyncio.run(litellm.acompletion(**call_kwargs(api_base)))


def async_stream(api_base):
    async def drain():
        stream = await litellm.acompletion(**call_kwargs(api_base, stream=True))
        return [chunk async for chunk in stream]

    return asyncio.run(drain())


CALL_STYLES = {
    "completion": sync_call,
    "completion-stream": sync_stream,
    "acompletion": async_call,
    "acompletion-stream": async_stream,
}


def only_row(payloads):
    assert len(payloads) == 1, payloads
    return payloads[0]


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_one_hour_cache_write_is_sent_as_one_hour(style, payloads, anthropic_upstream):
    CALL_STYLES[style](anthropic_upstream(anthropic_usage()))

    row = only_row(payloads)
    assert row["input_token_count"] == 16
    assert row["cache_creation_token_count"] == 3000
    assert row["cache_creation1h_token_count"] == 3000
    assert row["cache_creation5m_token_count"] == 0


def test_five_minute_cache_write_stays_five_minute(payloads, anthropic_upstream):
    sync_call(anthropic_upstream(anthropic_usage(five_minute=3000, one_hour=0)))

    row = only_row(payloads)
    assert row["input_token_count"] == 16
    assert row["cache_creation_token_count"] == 3000
    assert row["cache_creation5m_token_count"] == 3000
    assert row["cache_creation1h_token_count"] == 0


def test_mixed_cache_write_keeps_both_buckets(payloads, anthropic_upstream):
    sync_call(anthropic_upstream(anthropic_usage(five_minute=1000, one_hour=2000)))

    row = only_row(payloads)
    assert row["input_token_count"] == 16
    assert row["cache_creation_token_count"] == 3000
    assert row["cache_creation5m_token_count"] == 1000
    assert row["cache_creation1h_token_count"] == 2000


def test_large_uncached_input_is_netted_once(payloads, anthropic_upstream, caplog):
    """LiteLLM reports 14,000 prompt tokens; 9,000 of them are uncached input."""
    with caplog.at_level(logging.WARNING):
        response = sync_call(anthropic_upstream(anthropic_usage(input_tokens=9000, cache_read=2000)))

    assert response.usage.prompt_tokens == 14000
    row = only_row(payloads)
    assert row["input_token_count"] == 9000
    assert row["cache_read_token_count"] == 2000
    assert row["cache_creation_token_count"] == 3000
    assert row["cache_creation1h_token_count"] == 3000
    assert CONTRADICTION_WARNING not in caplog.text


def test_a_forwarding_entry_point_still_nets_the_cache(payloads, anthropic_upstream):
    """An entry point taking ``*args, **kwargs`` still names the model it was handed."""
    def forwarding_entry_point(*args, **kwargs):
        return litellm.completion.__wrapped__(*args, **kwargs)

    mw.completion_wrapper(forwarding_entry_point, None, (), call_kwargs(anthropic_upstream(anthropic_usage())))

    row = only_row(payloads)
    assert row["input_token_count"] == 16
    assert row["cache_creation1h_token_count"] == 3000


def test_openai_shaped_prompt_count_stays_gross(payloads, monkeypatch):
    """The platform nets OpenAI cache reads itself, so the row keeps LiteLLM's gross count."""
    monkeypatch.setattr(fake_openai_upstream, "USAGE", {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "total_tokens": 110,
        "prompt_tokens_details": {"cached_tokens": 80},
    })
    server = fake_openai_upstream.start_upstream()
    try:
        litellm.completion(
            model="openai/gpt-4o-mini", messages=MESSAGES,
            api_base=fake_openai_upstream.api_base(server), api_key="sk-fake",
        )
    finally:
        server.shutdown()
        server.server_close()

    row = only_row(payloads)
    assert row["input_token_count"] == 100
    assert row["cache_read_token_count"] == 80
    assert "cache_creation5m_token_count" not in row
    assert "cache_creation1h_token_count" not in row


# --- Claude on LiteLLM's Bedrock and Vertex AI routes (BACK-4162) ---------
#
# LiteLLM folds the cache into prompt_tokens on these routes too, so a Claude
# call there is netted like a direct Anthropic one. Bedrock runs a real
# litellm.completion against a local Converse upstream; Vertex AI cannot be
# pointed at one without Google credentials, so its usage is built by
# LiteLLM's own Vertex transformations and handed to handle_response.

BEDROCK_CLAUDE = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
BEDROCK_NOVA = "us.amazon.nova-micro-v1:0"
BEDROCK_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
VERTEX_CLAUDE = "claude-haiku-4-5@20251001"
VERTEX_GEMINI = "gemini-2.5-flash-lite"


@pytest.fixture
def bedrock_upstream():
    servers = []

    def start(usage):
        server = fake_bedrock_upstream.start_upstream(usage)
        servers.append(server)
        return fake_bedrock_upstream.endpoint(server)

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def bedrock_kwargs(endpoint, model=BEDROCK_CLAUDE, **extra):
    return {
        "model": "bedrock/" + model,
        "messages": MESSAGES,
        "aws_bedrock_runtime_endpoint": endpoint,
        "aws_access_key_id": "AKIAFAKEFORTESTS",
        "aws_secret_access_key": "fake-secret-for-tests",
        "aws_region_name": "us-east-1",
        **extra,
    }


def call_in_style(style, kwargs):
    streamed = style.endswith("-stream")
    if streamed:
        kwargs["stream"] = True
    if style.startswith("acompletion"):
        async def run():
            response = await litellm.acompletion(**kwargs)
            return [chunk async for chunk in response] if streamed else response

        return asyncio.run(run())
    response = litellm.completion(**kwargs)
    return list(response) if streamed else response


def bedrock_call(style, endpoint, model=BEDROCK_CLAUDE):
    return call_in_style(style, bedrock_kwargs(endpoint, model))


BEDROCK_CACHE_CASES = {
    "write": {"cache_write": 4700},
    "read": {"cache_read": 4700},
    "read-and-write": {"cache_read": 2000, "cache_write": 3000},
}


@pytest.mark.parametrize("case", sorted(BEDROCK_CACHE_CASES))
@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_bedrock_claude_counts_only_uncached_input(style, case, payloads, bedrock_upstream):
    cache = BEDROCK_CACHE_CASES[case]
    bedrock_call(style, bedrock_upstream(fake_bedrock_upstream.converse_usage(input_tokens=12, **cache)))

    row = only_row(payloads)
    assert row["input_token_count"] == 12
    assert row["cache_read_token_count"] == cache.get("cache_read", 0)
    assert row["cache_creation_token_count"] == cache.get("cache_write", 0)


@pytest.mark.parametrize("style", ["completion", "completion-stream"])
def test_bedrock_nova_counts_only_uncached_input(style, payloads, bedrock_upstream):
    """Nova folds the cache into ``prompt_tokens`` on Converse like Claude, so the row carries Bedrock's own input."""
    endpoint = bedrock_upstream(fake_bedrock_upstream.converse_usage(input_tokens=5, cache_read=4507))
    bedrock_call(style, endpoint, model=BEDROCK_NOVA)

    row = only_row(payloads)
    assert row["input_token_count"] == 5
    assert row["cache_read_token_count"] == 4507
    assert row["cache_creation_token_count"] == 0


@pytest.mark.parametrize("case", sorted(BEDROCK_CACHE_CASES))
@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_bedrock_arn_counts_only_uncached_input(style, case, payloads, bedrock_upstream):
    cache = BEDROCK_CACHE_CASES[case]
    bedrock_call(style, bedrock_upstream(fake_bedrock_upstream.converse_usage(input_tokens=12, **cache)),
                 model=BEDROCK_ARN)

    row = only_row(payloads)
    assert row["input_token_count"] == 12
    assert row["cache_read_token_count"] == cache.get("cache_read", 0)
    assert row["cache_creation_token_count"] == cache.get("cache_write", 0)


def test_the_client_judges_the_deployment_not_the_stripped_response_model(payloads):
    usage = SimpleNamespace(
        prompt_tokens=5012, completion_tokens=5, total_tokens=5017,
        prompt_tokens_details=SimpleNamespace(cached_tokens=2000, cache_write_tokens=0),
    )
    response = SimpleNamespace(
        id="chatcmpl-mantle-gpt", model="openai.gpt-5.5", usage=usage, finish_reason="stop",
        _hidden_params={"litellm_model_name": "bedrock/mantle/openai.gpt-5.5"},
    )

    mw.handle_response(response, datetime.datetime.now(datetime.timezone.utc), {}, False,
                       upstream_provider="bedrock")

    row = only_row(payloads)
    assert row["input_token_count"] == 5012
    assert row["cache_read_token_count"] == 2000


@pytest.mark.parametrize("streamed", [False, True], ids=["non-streamed", "streamed"])
def test_a_bedrock_chat_completions_call_counts_its_cached_read_once_streamed_or_not(
        streamed, payloads, monkeypatch):
    monkeypatch.setattr(fake_openai_upstream, "USAGE", {
        "prompt_tokens": 5012,
        "completion_tokens": 5,
        "total_tokens": 5017,
        "prompt_tokens_details": {"cached_tokens": 2000},
    })
    server = fake_openai_upstream.start_upstream()
    try:
        endpoint = fake_openai_upstream.api_base(server)
        kwargs = bedrock_kwargs(endpoint, "chat_completions/us.openai.gpt-5.6-luna",
                                api_base=endpoint, stream=streamed)
        if streamed:
            kwargs["stream_options"] = {"include_usage": True}
        response = litellm.completion(**kwargs)
        if streamed:
            list(response)
    finally:
        server.shutdown()
        server.server_close()

    row = only_row(payloads)
    assert row["input_token_count"] == 3012
    assert row["cache_read_token_count"] == 2000


@pytest.mark.parametrize("cache_read", [0, None])
def test_bedrock_claude_without_cache_keeps_its_input(cache_read, payloads, bedrock_upstream):
    usage = fake_bedrock_upstream.converse_usage(input_tokens=900)
    usage["cacheReadInputTokens"] = cache_read
    if cache_read is None:
        del usage["cacheReadInputTokens"], usage["cacheWriteInputTokens"]
    bedrock_call("completion", bedrock_upstream(usage))

    row = only_row(payloads)
    assert row["input_token_count"] == 900
    assert row["cache_read_token_count"] == 0
    assert row["cache_creation_token_count"] == 0


def meter_directly(response, upstream_provider, usage=None, is_streaming=False):
    mw.handle_response(response, datetime.datetime.now(datetime.timezone.utc), {}, is_streaming,
                       usage=usage, upstream_provider=upstream_provider)


def vertex_claude_response(usage_block, litellm_model_name="vertex_ai/" + VERTEX_CLAUDE):
    usage = VertexAIAnthropicConfig().calculate_usage(dict(usage_block), None)
    response = litellm.ModelResponse(model=VERTEX_CLAUDE)
    response.usage = usage
    response._hidden_params["litellm_model_name"] = litellm_model_name
    return response


@pytest.mark.parametrize("litellm_model_name", [
    pytest.param("vertex_ai/" + VERTEX_CLAUDE, id="non-streamed"),
    pytest.param(None, id="streamed-usage-chunk"),
])
def test_vertex_claude_counts_only_uncached_input(litellm_model_name, payloads):
    """A streamed usage chunk names the model on ``response.model`` alone."""
    response = vertex_claude_response(
        {"input_tokens": 12, "output_tokens": 5, "cache_read_input_tokens": 2000,
         "cache_creation_input_tokens": 3000},
        litellm_model_name=litellm_model_name,
    )
    assert response.usage.prompt_tokens == 5012

    meter_directly(response, "vertex_ai", is_streaming=litellm_model_name is None)

    row = only_row(payloads)
    assert row["input_token_count"] == 12
    assert row["cache_read_token_count"] == 2000
    assert row["cache_creation_token_count"] == 3000


def test_vertex_gemini_prompt_count_stays_gross(payloads):
    usage = VertexGeminiConfig._calculate_usage({"usageMetadata": {
        "promptTokenCount": 4911, "candidatesTokenCount": 1, "totalTokenCount": 4912,
        "cachedContentTokenCount": 4084,
    }})
    response = litellm.ModelResponse(model=VERTEX_GEMINI)
    response.usage = usage
    response._hidden_params["litellm_model_name"] = "vertex_ai/" + VERTEX_GEMINI

    meter_directly(response, "vertex_ai")

    row = only_row(payloads)
    assert row["input_token_count"] == 4911
    assert row["cache_read_token_count"] == 4084


def test_cache_larger_than_the_claude_prompt_is_reported_unchanged(payloads, caplog):
    response = litellm.ModelResponse(model=BEDROCK_CLAUDE)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, cache_read_input_tokens=2000,
                            cache_creation_input_tokens=3000)

    with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
        meter_directly(response, "bedrock", usage=usage)

    row = only_row(payloads)
    assert row["input_token_count"] == 10
    assert row["cache_read_token_count"] == 2000
    assert row["cache_creation_token_count"] == 3000
    assert CONTRADICTION_WARNING in caplog.text


@pytest.mark.parametrize("upstream_provider, model", [
    ("anthropic", "claude-haiku-4-5"),
    ("bedrock", BEDROCK_CLAUDE),
])
def test_a_litellm_that_folds_only_the_read_has_only_the_read_taken_out(
        upstream_provider, model, payloads, monkeypatch, caplog):
    """LiteLLM 1.66 to 1.77.2 added the cache read to ``prompt_tokens`` but not the write.

    6,000 uncached input, 2,000 read and 4,700 written arrive as a prompt
    count of 8,000. Taking the write out as well would bill 1,300.
    """
    monkeypatch.setattr(cache_tokens, "_installed_litellm_version", lambda: "1.70.0", raising=False)
    response = litellm.ModelResponse(model=model)
    usage = SimpleNamespace(prompt_tokens=8000, completion_tokens=5, cache_read_input_tokens=2000,
                            cache_creation_input_tokens=4700)

    with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
        meter_directly(response, upstream_provider, usage=usage)

    row = only_row(payloads)
    assert row["input_token_count"] == 6000
    assert row["cache_read_token_count"] == 2000
    assert row["cache_creation_token_count"] == 4700
    assert CONTRADICTION_WARNING not in caplog.text


def test_litellm_1_77_3_direct_anthropic_has_the_write_taken_out(payloads, monkeypatch, caplog):
    """From 1.77.3 ``AnthropicConfig.calculate_usage`` adds the write to ``prompt_tokens`` again.

    10 uncached input and 4,700 written arrive as a prompt count of 4,710.
    Leaving the write in would bill it at the input rate as well.
    """
    monkeypatch.setattr(cache_tokens, "_installed_litellm_version", lambda: "1.77.3", raising=False)
    response = litellm.ModelResponse(model="claude-haiku-4-5")
    usage = SimpleNamespace(prompt_tokens=4710, completion_tokens=5, cache_read_input_tokens=0,
                            cache_creation_input_tokens=4700)

    with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
        meter_directly(response, "anthropic", usage=usage)

    row = only_row(payloads)
    assert row["input_token_count"] == 10
    assert row["cache_creation_token_count"] == 4700
    assert CONTRADICTION_WARNING not in caplog.text


def test_litellm_1_77_3_bedrock_converse_claude_has_only_the_read_taken_out(payloads, monkeypatch, caplog):
    """Converse kept adding only the read until 1.78.0."""
    monkeypatch.setattr(cache_tokens, "_installed_litellm_version", lambda: "1.77.3", raising=False)
    response = litellm.ModelResponse(model=BEDROCK_CLAUDE)
    usage = SimpleNamespace(prompt_tokens=8000, completion_tokens=5, cache_read_input_tokens=2000,
                            cache_creation_input_tokens=4700)

    with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
        meter_directly(response, "bedrock", usage=usage)

    row = only_row(payloads)
    assert row["input_token_count"] == 6000
    assert row["cache_read_token_count"] == 2000
    assert row["cache_creation_token_count"] == 4700
    assert CONTRADICTION_WARNING not in caplog.text


# --- OpenAI's 12-hour cache writes -----------------------------------------
#
# LiteLLM 1.115.1 answers a chat call it serves through OpenAI's Responses API with
# chat usage that carries the 12-hour share of the write.

BRIDGED_GPT = "gpt-6.1-sol"


def meter_bridged_gpt(is_streaming, split):
    usage = SimpleNamespace(
        prompt_tokens=2000,
        completion_tokens=5,
        total_tokens=2005,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=0,
            cache_write_tokens=1500,
            cache_creation_tokens=1500,
            cache_creation_token_details=split and SimpleNamespace(**split),
        ),
    )
    meter_directly(
        litellm.ModelResponse(model=BRIDGED_GPT),
        "openai",
        usage=usage,
        is_streaming=is_streaming,
    )


def token_counts(row):
    return {name: value for name, value in row.items() if name.endswith("_token_count")}


COUNTS_WITHOUT_A_SPLIT = {
    "input_token_count": 500,
    "output_token_count": 5,
    "total_token_count": 2005,
    "reasoning_token_count": 0,
    "cache_read_token_count": 0,
    "cache_creation_token_count": 1500,
}


@pytest.mark.parametrize(
    "is_streaming", [False, True], ids=["non-streamed", "streamed"]
)
def test_a_bridged_openai_12h_cache_write_is_sent_as_12h(is_streaming, payloads):
    meter_bridged_gpt(
        is_streaming,
        {"ephemeral_12h_input_tokens": 1000, "ephemeral_30m_input_tokens": 500},
    )

    assert token_counts(only_row(payloads)) == {
        **COUNTS_WITHOUT_A_SPLIT,
        "cache_creation12h_token_count": 1000,
    }


@pytest.mark.parametrize(
    "is_streaming", [False, True], ids=["non-streamed", "streamed"]
)
@pytest.mark.parametrize(
    "split",
    [
        pytest.param(None, id="no-split"),
        pytest.param(
            {"ephemeral_12h_input_tokens": 1501, "ephemeral_30m_input_tokens": 0},
            id="larger-than-the-write",
        ),
        pytest.param(
            {"ephemeral_12h_input_tokens": -1, "ephemeral_30m_input_tokens": 1500},
            id="negative",
        ),
    ],
)
def test_a_bridged_openai_write_without_a_usable_12h_share_sends_the_write_alone(
    split, is_streaming, payloads
):
    meter_bridged_gpt(is_streaming, split)

    assert token_counts(only_row(payloads)) == COUNTS_WITHOUT_A_SPLIT


AZURE_CLAUDE = "azure_ai/claude-haiku-4-5"
AZURE_GPT = "azure_ai/gpt-oss-120b"
# Azure's own usage for claude-haiku-4-5, captured 2026-12-29.
AZURE_CAPTURED = {"write": (12, 0, 7520), "read": (12, 7520, 0)}
AZURE_CASES = {**AZURE_CAPTURED, "large-uncached-read": (10000, 4000, 0), "read-and-write": (10000, 4000, 3000)}


def azure_usage(uncached, read, write):
    return {"input_tokens": uncached, "output_tokens": 4, "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write}


@pytest.mark.parametrize("case", sorted(AZURE_CASES))
@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_claude_on_azure_counts_only_uncached_input(style, case, payloads, anthropic_upstream):
    uncached, read, write = AZURE_CASES[case]
    call_in_style(style, {**call_kwargs(anthropic_upstream(azure_usage(uncached, read, write))), "model": AZURE_CLAUDE})
    row = only_row(payloads)
    assert row["provider"] == "Foundry"
    assert row["input_token_count"] == uncached
    assert row["cache_read_token_count"] == read
    assert row["cache_creation_token_count"] == write
    assert row["total_token_count"] == uncached + read + write + 4


@pytest.fixture
def gpt_upstream(monkeypatch):
    monkeypatch.setattr(fake_openai_upstream, "USAGE", {
        "prompt_tokens": 14000, "completion_tokens": 4, "total_tokens": 14004,
        "prompt_tokens_details": {"cached_tokens": 4000}})
    server = fake_openai_upstream.start_upstream()
    yield fake_openai_upstream.api_base(server)
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("style", ["completion", "acompletion"])
@pytest.mark.parametrize("requested, answering, uncached", [
    pytest.param(AZURE_CLAUDE, AZURE_GPT, 14000, id="claude-to-gpt"),
    pytest.param(AZURE_GPT, AZURE_CLAUDE, 10000, id="gpt-to-claude")])
def test_a_fallback_on_azure_is_counted_by_the_model_that_answered(
        requested, answering, uncached, style, payloads, anthropic_upstream, gpt_upstream):
    base = gpt_upstream if answering == AZURE_GPT else anthropic_upstream(azure_usage(10000, 4000, 0))
    call_in_style(style, {"model": requested, "messages": MESSAGES, "api_key": "fake",
                          "mock_response": Exception("primary unavailable"),
                          "fallbacks": [{"model": answering, "api_base": base, "api_key": "fake",
                                         "mock_response": None}]})
    row = only_row(payloads)
    assert (row["input_token_count"], row["cache_read_token_count"]) == (uncached, 4000)


@pytest.mark.parametrize("requested, fallback, provider, named_by_litellm, answered, uncached", [
    pytest.param(AZURE_CLAUDE, AZURE_GPT, "azure_ai", AZURE_CLAUDE, "gpt-oss-120b", 14000,
                 id="string-gpt-after-claude"),
    pytest.param(AZURE_GPT, AZURE_CLAUDE, "azure_ai", AZURE_GPT, "claude-haiku-4-5", 10000,
                 id="string-claude-after-gpt"),
    pytest.param(AZURE_CLAUDE, {"api_key": "k"}, "azure_ai", None, "claude-haiku-4-5", 10000,
                 id="no-model-after-claude-streamed"),
    pytest.param(AZURE_GPT, {"api_key": "k"}, "azure_ai", AZURE_GPT, "gpt-oss-120b", 14000,
                 id="no-model-after-gpt"),
    pytest.param("vertex_ai/" + VERTEX_CLAUDE, "vertex_ai/" + VERTEX_GEMINI, "vertex_ai",
                 "vertex_ai/" + VERTEX_CLAUDE, VERTEX_GEMINI, 10000, id="vertex-left-as-it-is"),
])
def test_only_an_azure_fallback_brings_its_own_model(
        requested, fallback, provider, named_by_litellm, answered, uncached, payloads):
    hidden_params = {"custom_llm_provider": provider, "additional_headers": {mw.FALLBACKS_ATTEMPTED_HEADER: 1}}
    if named_by_litellm:
        hidden_params["litellm_model_name"] = named_by_litellm
    kwargs = {"model": requested, "messages": MESSAGES, "fallbacks": [fallback]}
    now = datetime.datetime.now(datetime.timezone.utc)
    call = mw._PreparedCall(kwargs, {}, now, False, True, model=requested, route=mw._call_route(requested, kwargs))
    response = SimpleNamespace(
        id="r", model=answered, finish_reason="stop",
        usage=SimpleNamespace(prompt_tokens=14000, completion_tokens=4, total_tokens=14004,
                              prompt_tokens_details=SimpleNamespace(cached_tokens=4000)),
        _hidden_params=hidden_params)
    mw.handle_response(response, now, {}, False, route=mw._served_route(call, response))
    row = only_row(payloads)
    assert (row["input_token_count"], row["cache_read_token_count"]) == (uncached, 4000)


def test_an_answer_a_fallback_gave_keeps_its_read_when_litellms_cache_returns_it(payloads, gpt_upstream, monkeypatch):
    """LiteLLM's response cache names the requested Claude, stamps no fallback, and returns GPT's answer."""
    pytest.importorskip("fastapi", reason="LiteLLM's response cache imports its proxy")
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    request = {"model": AZURE_CLAUDE, "messages": MESSAGES, "api_key": "fake", "caching": True,
               "mock_response": Exception("primary unavailable"),
               "fallbacks": [{"model": AZURE_GPT, "api_base": gpt_upstream, "api_key": "fake", "mock_response": None}]}
    litellm.completion(**request)
    litellm.completion(**request)

    assert [(row["input_token_count"], row["cache_read_token_count"]) for row in payloads] == [(14000, 4000)] * 2
