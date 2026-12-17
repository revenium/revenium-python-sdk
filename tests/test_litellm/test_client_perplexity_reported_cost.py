"""LiteLLM client calls served by Perplexity carry the cost Perplexity reported (BACK-4356).

Perplexity's ``total_cost`` includes a flat request fee and search fees that no
token count can rebuild, so a record priced from tokens alone is hundreds of
times too low. The fixture's total is deliberately not the sum of the token
parts, so only forwarding Perplexity's own figure passes.

Every call here is a real ``litellm.completion`` or ``litellm.acompletion``
against a local Perplexity-shaped upstream, so the usage shapes are LiteLLM's
own: the cost dict on a plain answer, a bare number on a stream's usage chunk.
That bare number is LiteLLM's bill, so a stream's cost is read from Perplexity's
breakdown, which LiteLLM keeps on the streamed chunks' hidden usage, and on an
async stream only on its own list of the stream's pieces.
"""
import asyncio
import datetime
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("litellm")

import litellm  # noqa: E402

from revenium_middleware._core import litellm_provider  # noqa: E402
from revenium_middleware.litellm.client import middleware as mw  # noqa: E402

from . import fake_perplexity_upstream  # noqa: E402

PERPLEXITY_MODEL = "perplexity/sonar"
MESSAGES = [{"role": "user", "content": "Say ok"}]
REPORTED_TOTAL = fake_perplexity_upstream.COST["total_cost"]
REPORTED_INPUT = fake_perplexity_upstream.COST["input_tokens_cost"]
REPORTED_OUTPUT = fake_perplexity_upstream.COST["output_tokens_cost"]
COST_FIELDS = ("input_token_cost", "output_token_cost", "total_cost")
NO_COST = {"input_token_cost": None, "output_token_cost": None, "total_cost": None}
REPORTED_COST = {
    "input_token_cost": pytest.approx(REPORTED_INPUT),
    "output_token_cost": pytest.approx(REPORTED_OUTPUT),
    "total_cost": pytest.approx(REPORTED_TOTAL),
}
CUSTOM_PRICES = {"input_cost_per_token": 0.5, "output_cost_per_token": 0.5}


def run_in_own_thread(coro):
    thread = threading.Thread(target=asyncio.run, args=(coro,))
    thread.start()
    thread.join()
    return thread


@pytest.fixture
def payloads():
    recorded = []
    with patch.object(mw, "run_async_in_thread", side_effect=run_in_own_thread), \
            patch.object(mw, "submit_ai_event", side_effect=lambda op, args, **_: recorded.append(args)):
        yield recorded


@pytest.fixture(scope="module")
def upstream():
    server = fake_perplexity_upstream.start_upstream()
    yield server
    server.shutdown()
    server.server_close()


def call_kwargs(api_base, model=PERPLEXITY_MODEL, **extra):
    return {"model": model, "messages": MESSAGES, "api_base": api_base, "api_key": "pplx-fake", **extra}


def sync_call(**kwargs):
    return [litellm.completion(**kwargs)]


def sync_stream(**kwargs):
    return list(litellm.completion(stream=True, **kwargs))


def async_call(**kwargs):
    return [asyncio.run(litellm.acompletion(**kwargs))]


def async_stream(**kwargs):
    async def drain():
        stream = await litellm.acompletion(stream=True, **kwargs)
        return [chunk async for chunk in stream]

    return asyncio.run(drain())


CALL_STYLES = {
    "completion": sync_call,
    "completion-stream": sync_stream,
    "acompletion": async_call,
    "acompletion-stream": async_stream,
}
PLAIN_STYLES = ["acompletion", "completion"]
STREAM_STYLES = ["acompletion-stream", "completion-stream"]


def only_row(payloads):
    assert len(payloads) == 1, payloads
    return payloads[0]


def sent_cost(row):
    return {field: row.get(field) for field in COST_FIELDS}


@pytest.mark.parametrize("style", PLAIN_STYLES)
def test_a_perplexity_answer_through_litellm_is_recorded_at_perplexitys_reported_cost(style, payloads, upstream):
    CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream)))

    row = only_row(payloads)
    assert row["provider"] == "PERPLEXITY"
    assert row["is_streamed"] is False
    assert sent_cost(row) == {
        "input_token_cost": pytest.approx(REPORTED_INPUT),
        "output_token_cost": pytest.approx(REPORTED_OUTPUT),
        "total_cost": pytest.approx(REPORTED_TOTAL),
    }


@pytest.mark.parametrize("style", ["acompletion", "completion", "acompletion-stream"])
def test_a_perplexity_fallback_answering_a_failed_call_is_recorded_at_perplexitys_reported_cost(
        style, payloads, upstream):
    """LiteLLM 1.105.7's own sync stream breaks once a fallback answers, so only the async stream is driven."""
    fallback = {**call_kwargs(fake_perplexity_upstream.api_base(upstream)), "mock_response": None}
    del fallback["messages"]
    CALL_STYLES[style](model="anthropic/claude-haiku-4-5", messages=MESSAGES, api_key="sk-fake",
                       mock_response=Exception("primary unavailable"), fallbacks=[fallback])

    row = only_row(payloads)
    assert (row["provider"], row["model_host"]) == ("PERPLEXITY", "perplexity")
    assert sent_cost(row) == REPORTED_COST


@pytest.mark.parametrize("style", STREAM_STYLES)
def test_a_streamed_perplexity_answer_through_litellm_is_recorded_at_perplexitys_reported_cost(
        style, payloads, upstream):
    chunks = CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream)))

    row = only_row(payloads)
    assert row["is_streamed"] is True
    assert sent_cost(row) == REPORTED_COST
    assert all(chunk.choices for chunk in chunks), "the usage chunk the SDK asked for reached the caller"


@pytest.fixture
def final_chunk_without_cost(monkeypatch):
    """Perplexity's last chunk arrives without its charge; the interim chunks still carry the zero skeleton."""
    monkeypatch.setattr(fake_perplexity_upstream, "USAGE", dict(fake_perplexity_upstream.TOKENS))


@pytest.fixture
def zero_total_reported(monkeypatch):
    monkeypatch.setattr(fake_perplexity_upstream, "USAGE",
                        {**fake_perplexity_upstream.TOKENS, "cost": fake_perplexity_upstream.ZERO_COST_SKELETON})


@pytest.mark.parametrize("style", STREAM_STYLES)
def test_a_streamed_perplexity_answer_with_its_own_token_prices_is_recorded_at_perplexitys_reported_cost(
        style, payloads, upstream):
    CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream), **CUSTOM_PRICES))

    assert sent_cost(only_row(payloads)) == REPORTED_COST


@pytest.mark.parametrize("style", STREAM_STYLES)
def test_a_streamed_perplexity_answer_without_its_charge_sends_no_cost(
        style, payloads, upstream, final_chunk_without_cost):
    CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream)))

    assert sent_cost(only_row(payloads)) == NO_COST


@pytest.mark.parametrize("style", STREAM_STYLES)
def test_a_streamed_perplexity_answer_with_custom_prices_and_no_charge_sends_no_cost(
        style, payloads, upstream, final_chunk_without_cost):
    CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream), **CUSTOM_PRICES))

    assert sent_cost(only_row(payloads)) == NO_COST


@pytest.mark.parametrize("style", PLAIN_STYLES)
def test_a_perplexity_answer_reporting_a_zero_total_sends_no_cost(style, payloads, upstream, zero_total_reported):
    CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream)))

    assert sent_cost(only_row(payloads)) == NO_COST


def meter_perplexity_stream(chunks):
    now = datetime.datetime.now(datetime.timezone.utc)
    list(mw.handle_streaming_response(iter(chunks), now, {}, upstream_provider="perplexity",
                                      served_by_perplexity=True))


def stream_chunk(usage=None, hidden_params=None):
    return SimpleNamespace(id="pplx-unit", model="sonar", choices=[], usage=usage,
                           _hidden_params=hidden_params or {})


def usage_with_cost(cost):
    return SimpleNamespace(prompt_tokens=6, completion_tokens=3, total_tokens=9, cost=cost)


LITELLMS_BILL = 4.5


def test_a_bare_number_in_a_chunks_hidden_usage_is_not_taken_as_perplexitys_charge(payloads):
    meter_perplexity_stream([
        stream_chunk(hidden_params={"usage": usage_with_cost(REPORTED_TOTAL)}),
        stream_chunk(usage=usage_with_cost(LITELLMS_BILL)),
    ])

    assert sent_cost(only_row(payloads)) == NO_COST


def test_a_stream_without_hidden_usage_sends_no_cost_when_litellm_stamped_its_bill_on_the_usage_chunk(payloads):
    meter_perplexity_stream([
        stream_chunk(),
        stream_chunk(usage=usage_with_cost(LITELLMS_BILL), hidden_params={"upstream_usage_cost": None}),
    ])

    assert sent_cost(only_row(payloads)) == NO_COST


def test_a_stream_without_hidden_usage_keeps_perplexitys_breakdown_from_an_unstamped_usage_chunk(payloads):
    meter_perplexity_stream([
        stream_chunk(),
        stream_chunk(usage=usage_with_cost(dict(fake_perplexity_upstream.COST))),
    ])

    assert sent_cost(only_row(payloads)) == REPORTED_COST


class ListingStream:
    """A stream that keeps its own list of pieces in ``chunks``, as LiteLLM's stream wrapper does."""

    def __init__(self, handed_out, chunks):
        self._handed_out = iter(handed_out)
        self.chunks = chunks

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._handed_out)


class UnreadableListStream(ListingStream):
    @property
    def chunks(self):
        raise RuntimeError("LiteLLM moved its list of pieces")

    @chunks.setter
    def chunks(self, _):
        pass


def listed_piece(cost):
    return SimpleNamespace(usage=usage_with_cost(cost))


def meter_listing_stream(stream):
    now = datetime.datetime.now(datetime.timezone.utc)
    return list(mw.handle_streaming_response(stream, now, {}, upstream_provider="perplexity",
                                             served_by_perplexity=True))


def handed_out_without_hidden_usage(usage_chunk_cost):
    return [stream_chunk(), stream_chunk(usage=usage_with_cost(usage_chunk_cost))]


def test_a_stream_whose_list_of_pieces_holds_perplexitys_breakdown_is_recorded_at_it_over_litellms_bill(payloads):
    meter_listing_stream(ListingStream(handed_out_without_hidden_usage(LITELLMS_BILL), [
        listed_piece(dict(fake_perplexity_upstream.ZERO_COST_SKELETON)),
        listed_piece(dict(fake_perplexity_upstream.COST)),
        listed_piece(LITELLMS_BILL),
    ]))

    assert sent_cost(only_row(payloads)) == REPORTED_COST


@pytest.mark.parametrize("stream", [
    pytest.param(lambda handed_out: iter(handed_out), id="no-list"),
    pytest.param(lambda handed_out: ListingStream(handed_out, []), id="empty-list"),
    pytest.param(lambda handed_out: ListingStream(handed_out, "not a list"), id="not-a-list"),
    pytest.param(lambda handed_out: ListingStream(handed_out, [listed_piece(LITELLMS_BILL), listed_piece(None)]),
                 id="only-bare-numbers"),
    pytest.param(lambda handed_out: UnreadableListStream(handed_out, None), id="unreadable-list"),
])
def test_a_stream_whose_list_of_pieces_holds_no_breakdown_keeps_what_its_usage_chunk_reports(stream, payloads):
    chunks = meter_listing_stream(stream(handed_out_without_hidden_usage(REPORTED_TOTAL)))

    assert len(chunks) == 2
    assert sent_cost(only_row(payloads)) == {
        "input_token_cost": None, "output_token_cost": None, "total_cost": pytest.approx(REPORTED_TOTAL)}


def test_a_stream_whose_list_of_pieces_holds_no_breakdown_never_takes_litellms_stamped_bill(payloads):
    meter_listing_stream(ListingStream(
        [stream_chunk(), stream_chunk(usage=usage_with_cost(LITELLMS_BILL), hidden_params={"upstream_usage_cost": None})],
        [listed_piece(LITELLMS_BILL)]))

    assert sent_cost(only_row(payloads)) == NO_COST


def text_stream(**kwargs):
    kwargs = {**kwargs, "prompt": "Say ok"}
    del kwargs["messages"]
    return list(litellm.text_completion(stream=True, **kwargs))


def async_text_stream(**kwargs):
    kwargs = {**kwargs, "prompt": "Say ok"}
    del kwargs["messages"]

    async def drain():
        stream = await litellm.atext_completion(stream=True, **kwargs)
        return [chunk async for chunk in stream]

    return asyncio.run(drain())


@pytest.mark.parametrize("stream", [text_stream, async_text_stream], ids=["text_completion-stream",
                                                                          "atext_completion-stream"])
def test_a_streamed_perplexity_text_completion_keeps_the_total_on_its_usage_chunk(stream, payloads, upstream):
    stream(**call_kwargs(fake_perplexity_upstream.api_base(upstream)))

    assert sent_cost(only_row(payloads)) == {
        "input_token_cost": None, "output_token_cost": None, "total_cost": pytest.approx(REPORTED_TOTAL)}


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_an_openai_route_at_perplexitys_address_is_recorded_at_perplexitys_reported_cost(
        style, payloads, upstream, monkeypatch):
    perplexity_address = fake_perplexity_upstream.api_base(upstream, "/perplexity")
    monkeypatch.setattr(litellm_provider, "is_on_perplexity_domain", lambda api_base: api_base == perplexity_address)

    CALL_STYLES[style](**call_kwargs(perplexity_address, model="openai/sonar"))

    row = only_row(payloads)
    assert row["total_cost"] == pytest.approx(REPORTED_TOTAL)
    assert row["provider"] == "PERPLEXITY"


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_perplexity_routing_through_a_gateway_path_keeps_perplexitys_label_host_and_reported_cost(
        style, payloads, upstream):
    CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream, "/perplexity")))

    row = only_row(payloads)
    assert (row["provider"], row["model_host"]) == ("PERPLEXITY", "perplexity")
    assert row["total_cost"] == pytest.approx(REPORTED_TOTAL)


def stand_in_for_perplexitys_host(monkeypatch, address):
    """The local upstream plays Perplexity's own host, which BACK-4338 requires of an OpenAI-compatible route."""
    monkeypatch.setattr(litellm_provider, "is_on_perplexity_domain", lambda api_base: api_base == address)


def base_url_call_kwargs(base_url, model, **extra):
    kwargs = call_kwargs(None, model=model, base_url=base_url, **extra)
    del kwargs["api_base"]
    return kwargs


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_an_openai_route_given_base_url_at_perplexitys_address_is_recorded_at_perplexitys_reported_cost(
        style, payloads, upstream, monkeypatch):
    perplexity_address = fake_perplexity_upstream.api_base(upstream, "/perplexity")
    stand_in_for_perplexitys_host(monkeypatch, perplexity_address)

    CALL_STYLES[style](**base_url_call_kwargs(perplexity_address, model="openai/sonar"))

    assert only_row(payloads)["total_cost"] == pytest.approx(REPORTED_TOTAL)


@pytest.mark.parametrize("style", PLAIN_STYLES)
def test_base_url_at_perplexitys_address_wins_over_a_plain_api_base_as_it_does_in_litellm(style, payloads, upstream,
                                                                                         monkeypatch):
    plain_address = fake_perplexity_upstream.api_base(upstream)
    perplexity_address = fake_perplexity_upstream.api_base(upstream, "/perplexity")
    stand_in_for_perplexitys_host(monkeypatch, perplexity_address)

    CALL_STYLES[style](**call_kwargs(plain_address, model="openai/sonar", base_url=perplexity_address))

    assert only_row(payloads)["total_cost"] == pytest.approx(REPORTED_TOTAL)


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_a_non_perplexity_call_given_base_url_still_sends_no_cost(style, payloads, upstream):
    plain_address = fake_perplexity_upstream.api_base(upstream)

    CALL_STYLES[style](**base_url_call_kwargs(plain_address, model="openai/gpt-4o-mini"))

    assert sent_cost(only_row(payloads)) == {"input_token_cost": None, "output_token_cost": None, "total_cost": None}


@pytest.mark.parametrize("kwargs, expected", [
    pytest.param({"base_url": "https://api.perplexity.ai"}, "https://api.perplexity.ai", id="base-url-only"),
    pytest.param({"api_base": "https://api.perplexity.ai"}, "https://api.perplexity.ai", id="api-base-only"),
    pytest.param({"api_base": "https://api.openai.com/v1", "base_url": "https://api.perplexity.ai"},
                 "https://api.perplexity.ai", id="both-base-url-wins"),
    pytest.param({}, None, id="neither"),
    pytest.param({"base_url": None, "api_base": "https://api.perplexity.ai"}, "https://api.perplexity.ai",
                 id="base-url-none-falls-back-to-api-base"),
])
def test_the_requested_address_is_read_the_way_litellm_reads_it(kwargs, expected):
    assert litellm_provider.routed_api_base(kwargs) == expected


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_a_non_perplexity_litellm_call_still_sends_no_cost(style, payloads, upstream):
    CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream), model="openai/gpt-4o-mini"))

    assert sent_cost(only_row(payloads)) == {"input_token_cost": None, "output_token_cost": None, "total_cost": None}


def _wire_body_of(call):
    from revenium_middleware._metering import ReveniumMetering

    real_client = ReveniumMetering(api_key="test-key")
    mock_post = MagicMock(return_value=SimpleNamespace(id="evt-1"))
    with patch.object(real_client.ai, "_post", mock_post), \
            patch("revenium_middleware._core.metering.client", real_client):
        call()
        deadline = time.monotonic() + 5.0
        while not mock_post.called and time.monotonic() < deadline:
            time.sleep(0.01)
    assert mock_post.call_count == 1
    return mock_post.call_args.kwargs["body"]


@pytest.mark.parametrize("style", ["completion", "completion-stream"])
def test_perplexitys_reported_cost_reaches_the_wire_as_totalCost(style, upstream):
    body = _wire_body_of(lambda: CALL_STYLES[style](**call_kwargs(fake_perplexity_upstream.api_base(upstream))))

    assert body["totalCost"] == pytest.approx(REPORTED_TOTAL)
    assert body["provider"] == "PERPLEXITY"
    assert "requestCost" not in body
    assert "searchQueriesCost" not in body


@pytest.mark.parametrize("provider, api_base, expected", [
    pytest.param("perplexity", None, True, id="perplexity-provider"),
    pytest.param("openai", "https://api.perplexity.ai", True, id="openai-route-at-perplexity"),
    pytest.param("openai_like", "https://api.perplexity.ai", True, id="openai-like-route-at-perplexity"),
    pytest.param("openai", "https://api.openai.com/v1", False, id="openai-at-openai"),
    pytest.param("anthropic", "https://perplexity-gateway.example.com", False, id="anthropic-at-perplexity-named-host"),
    pytest.param("azure", "https://perplexity.openai.azure.com", False, id="azure-at-perplexity-named-host"),
    pytest.param("hosted_vllm", "https://perplexity.internal", False, id="vllm-at-perplexity-named-host"),
    pytest.param("openai", None, False, id="openai-without-address"),
    pytest.param("openai", "https://gateway.example.com/perplexity-migration/v1", False,
                 id="openai-gateway-whose-path-names-perplexity"),
    pytest.param("openai", "https://perplexity.example.com/v1", False, id="openai-at-a-host-named-perplexity"),
    pytest.param("openai", "https://api.perplexity.ai.example.com/v1", False, id="openai-at-a-lookalike-host"),
    pytest.param("custom_openai", "https://eu.api.perplexity.ai/v1", True, id="openai-route-at-a-perplexity-subdomain"),
])
def test_only_perplexity_or_an_openai_route_at_its_address_counts_as_served_by_perplexity(
        provider, api_base, expected):
    assert mw._served_by_perplexity({"api_base": api_base}, provider) is expected


def close_sync_stream_after_first_chunk(**kwargs):
    stream = litellm.completion(stream=True, **kwargs)
    next(iter(stream))
    stream.close()


def close_async_stream_after_first_chunk(**kwargs):
    async def open_take_one_and_close():
        stream = await litellm.acompletion(stream=True, **kwargs)
        await stream.__anext__()
        await stream.aclose()

    asyncio.run(open_take_one_and_close())


@pytest.mark.parametrize("close_early", [close_sync_stream_after_first_chunk, close_async_stream_after_first_chunk],
                         ids=["close", "aclose"])
def test_a_perplexity_stream_closed_before_its_charge_arrives_is_not_recorded_as_free(
        close_early, payloads, upstream):
    close_early(**call_kwargs(fake_perplexity_upstream.api_base(upstream)))

    assert only_row(payloads)["total_cost"] is None
