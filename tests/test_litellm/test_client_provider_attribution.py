"""A LiteLLM client call is recorded under the vendor that served it (BACK-4338).

Every LiteLLM record used to carry provider LITELLM, so Claude, GPT and Gemini
spend made through LiteLLM was missing from the Anthropic, OpenAI and Google
totals. The record now carries the label the SDK's own integration for that
vendor sends, and LITELLM only for a vendor the SDK has no label for. Its
model_host is LiteLLM's own name for the provider, the host that invoices the
call, and is left out when LiteLLM named none.
"""
import asyncio
import datetime
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("litellm")

import litellm  # noqa: E402
from litellm.litellm_core_utils import fallback_utils  # noqa: E402

from revenium_middleware._core.exceptions import BudgetExceededError  # noqa: E402
from revenium_middleware._core.litellm_provider import (  # noqa: E402
    litellm_routed_provider, model_host, resolved_litellm_provider,
)
from revenium_middleware.litellm.client import middleware as mw  # noqa: E402

MESSAGES = [{"role": "user", "content": "hi"}]

NO_MODEL_HOST = "<absent>"

VENDOR_MODELS = [
    pytest.param("anthropic/claude-haiku-4-5", "ANTHROPIC", "anthropic", id="anthropic"),
    pytest.param("openai/gpt-4o-mini", "OPENAI", "openai", id="openai"),
    pytest.param("gemini/gemini-2.0-flash", "Google", "gemini", id="gemini"),
    pytest.param("vertex_ai/gemini-2.0-flash", "Google", "vertex", id="vertex-gemini"),
    pytest.param("azure/my-deployment", "Azure", "azure", id="azure"),
    pytest.param("vertex_ai/claude-haiku-4-5@20251001", "ANTHROPIC", "vertex", id="vertex-claude"),
    pytest.param("bedrock/anthropic.claude-3-haiku-20240307-v1:0", "Bedrock", "bedrock", id="bedrock"),
    pytest.param("azure_ai/claude-sonnet-4-5", "Foundry", "foundry", id="foundry-claude"),
    pytest.param("azure_ai/mistral-large-latest", "LITELLM", "foundry", id="foundry-other-model"),
    pytest.param("xai/grok-3-mini", "XAI", "xai", id="xai"),
    pytest.param("groq/llama-3.1-8b-instant", "LITELLM", "groq", id="vendor-without-a-label"),
]


def run_in_own_thread(coro):
    thread = threading.Thread(target=asyncio.run, args=(coro,))
    thread.start()
    thread.join()
    return thread


@pytest.fixture
def payloads():
    recorded = []
    with patch.object(mw, "run_async_in_thread", side_effect=run_in_own_thread), \
            patch.object(mw, "submit_ai_event", side_effect=lambda op, args, **kwargs: recorded.append(args)):
        yield recorded


def recorded_providers(payloads):
    return [(payload["provider"], payload["model_source"], payload.get("model_host", NO_MODEL_HOST))
            for payload in payloads]


@pytest.mark.parametrize("model, provider, model_host", VENDOR_MODELS)
def test_a_completion_is_recorded_under_the_vendor_that_served_it(model, provider, model_host, payloads):
    litellm.completion(model=model, messages=MESSAGES, mock_response="hello")

    assert recorded_providers(payloads) == [(provider, "LITELLM", model_host)]


@pytest.mark.parametrize("model, provider, model_host", VENDOR_MODELS)
def test_a_stream_is_recorded_under_the_vendor_that_served_it(model, provider, model_host, payloads):
    list(litellm.completion(model=model, messages=MESSAGES, mock_response="hello", stream=True))

    assert recorded_providers(payloads) == [(provider, "LITELLM", model_host)]


def test_an_async_completion_is_recorded_under_the_vendor_that_served_it(payloads):
    asyncio.run(litellm.acompletion(model="anthropic/claude-haiku-4-5", messages=MESSAGES, mock_response="hello"))

    assert recorded_providers(payloads) == [("ANTHROPIC", "LITELLM", "anthropic")]


def test_a_bare_model_is_recorded_under_the_vendor_custom_llm_provider_names(payloads):
    litellm.completion(model="claude-haiku-4-5", custom_llm_provider="anthropic", messages=MESSAGES,
                       mock_response="hello")

    assert recorded_providers(payloads) == [("ANTHROPIC", "LITELLM", "anthropic")]


@pytest.mark.parametrize("model, provider, model_host", VENDOR_MODELS)
def test_a_failed_call_is_recorded_under_the_vendor_it_was_sent_to(model, provider, model_host, payloads):
    with pytest.raises(Exception):
        litellm.completion(model=model, messages=MESSAGES, mock_response=Exception("boom"))

    assert [(payload["stop_reason"], *recorded_providers([payload])[0]) for payload in payloads] == [
        ("ERROR", provider, "LITELLM", model_host)]


def test_a_failed_call_to_a_provider_litellm_cannot_name_records_no_model_host(payloads):
    with pytest.raises(Exception):
        litellm.completion(model="my-private-model", messages=MESSAGES, mock_response="hello")

    assert recorded_providers(payloads) == [("LITELLM", "LITELLM", NO_MODEL_HOST)]


@pytest.fixture
def cap_checked_providers(monkeypatch):
    """The provider each spending-cap check is told, with the circuit breaker on and every check passing."""
    monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
    monkeypatch.delenv("REVENIUM_BYPASS", raising=False)
    seen = []
    monkeypatch.setattr(mw, "check_enforcement", lambda metadata=None, **keywords: seen.append(keywords["provider"]))
    return seen


@pytest.mark.parametrize("kwargs, provider, model_host", [
    pytest.param({"model": "openai/sonar", "api_base": "https://api.perplexity.ai"}, "PERPLEXITY", "perplexity",
                 id="openai-route-at-perplexitys-host"),
    pytest.param({"model": "claude-haiku-4-5", "custom_llm_provider": "anthropic"}, "ANTHROPIC", "anthropic",
                 id="bare-model-with-custom-llm-provider"),
    pytest.param({"model": "openai/gpt-4o-mini", "api_base": "https://gateway.example.com/perplexity-migration/v1"},
                 "OPENAI", "openai", id="openai-gateway-whose-path-names-perplexity"),
])
def test_the_cap_check_and_the_record_name_the_same_provider(kwargs, provider, model_host, payloads,
                                                             cap_checked_providers):
    """The record's model_host is the host that invoices the call: Perplexity for an OpenAI-compatible route at
    its own host, otherwise the provider LiteLLM routed to."""
    litellm.completion(messages=MESSAGES, mock_response="hello", api_key="sk-fake", **kwargs)

    assert cap_checked_providers == [provider]
    assert [payload["provider"] for payload in payloads] == [provider]
    assert [payload["model_host"] for payload in payloads] == [model_host]


def test_an_openai_cap_holds_a_call_to_an_openai_gateway_whose_path_names_perplexity(payloads, monkeypatch):
    monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
    refused = []

    def check(metadata=None, **keywords):
        if keywords["provider"] == "OPENAI":
            refused.append(keywords["provider"])
            raise BudgetExceededError(message="OpenAI cap breached", rule_name="openai-cap")

    monkeypatch.setattr(mw, "check_enforcement", check)

    with pytest.raises(BudgetExceededError):
        litellm.completion(model="openai/gpt-4o-mini", messages=MESSAGES, mock_response="hello", api_key="sk-fake",
                           api_base="https://gateway.example.com/perplexity-migration/v1")
    assert refused == ["OPENAI"]


INVOICING_HOST_ROUTES = [
    pytest.param({"model": "openai/sonar", "api_base": "https://api.perplexity.ai"}, "perplexity",
                 id="openai-route-at-perplexitys-host"),
    pytest.param({"model": "openai/gpt-4o-mini", "api_base": "https://gateway.example.com/perplexity-migration/v1"},
                 "openai", id="openai-gateway-whose-path-names-perplexity"),
]


def recorded_model_hosts(payloads):
    return [payload.get("model_host", NO_MODEL_HOST) for payload in payloads]


@pytest.mark.parametrize("kwargs, model_host", INVOICING_HOST_ROUTES)
def test_a_failed_call_records_the_host_that_invoices_it(kwargs, model_host, payloads):
    with pytest.raises(Exception):
        litellm.completion(messages=MESSAGES, mock_response=Exception("boom"), api_key="sk-fake", **kwargs)

    assert [payload["stop_reason"] for payload in payloads] == ["ERROR"]
    assert recorded_model_hosts(payloads) == [model_host]


@pytest.mark.parametrize("kwargs, model_host", INVOICING_HOST_ROUTES)
def test_a_stream_closed_before_its_usage_chunk_records_the_host_that_invoices_it(kwargs, model_host, payloads):
    stream = litellm.completion(messages=MESSAGES, mock_response="hello there friend", api_key="sk-fake",
                                stream=True, **kwargs)
    next(iter(stream))
    stream.close()

    assert recorded_model_hosts(payloads) == [model_host]


@pytest.mark.parametrize("kwargs, model_host", INVOICING_HOST_ROUTES)
def test_a_completed_stream_records_the_host_that_invoices_it(kwargs, model_host, payloads):
    list(litellm.completion(messages=MESSAGES, mock_response="hello", api_key="sk-fake", stream=True, **kwargs))

    assert recorded_model_hosts(payloads) == [model_host]


NOW = datetime.datetime.now(datetime.timezone.utc)


def usage_chunk():
    return SimpleNamespace(id="chatcmpl-perplexity", model="sonar", choices=[],
                           usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5))


def recorded_labels(payloads):
    return [(payload["provider"], payload.get("model_host", NO_MODEL_HOST)) for payload in payloads]


def test_a_response_given_no_label_or_host_names_perplexity_for_both_by_one_rule(payloads):
    mw.handle_response(usage_chunk(), NOW, {}, False, upstream_provider="openai", served_by_perplexity=True)

    assert recorded_labels(payloads) == [("PERPLEXITY", "perplexity")]


PERPLEXITY_ROUTE = mw._CallRoute("openai", "PERPLEXITY", "perplexity", perplexity_cost_applies=True)


@pytest.mark.parametrize("loose", [
    pytest.param({"upstream_provider": "anthropic"}, id="upstream-provider"),
    pytest.param({"served_by_perplexity": True}, id="served-by-perplexity"),
])
def test_a_response_given_a_route_and_loose_routing_keywords_is_refused_rather_than_dropping_one(payloads, loose):
    with pytest.raises(TypeError):
        mw.handle_response(usage_chunk(), NOW, {}, False, route=PERPLEXITY_ROUTE, **loose)

    assert payloads == []


def test_a_stream_meter_given_a_call_and_a_route_is_refused_rather_than_dropping_one():
    call = mw._PreparedCall({}, {}, NOW, True, True, model="openai/sonar", route=PERPLEXITY_ROUTE)

    with pytest.raises(TypeError):
        mw._StreamMeter(NOW, {}, True, call=call, route=mw._CallRoute("anthropic"))


def test_a_stream_given_a_call_and_loose_routing_keywords_is_refused_rather_than_dropping_them():
    call = mw._PreparedCall({}, {}, NOW, True, True, model="openai/sonar", route=PERPLEXITY_ROUTE)

    with pytest.raises(TypeError):
        mw.handle_streaming_response(iter([usage_chunk()]), NOW, {}, call=call, upstream_provider="anthropic")


def test_a_stream_metered_for_a_prepared_call_is_filed_under_the_calls_own_label_and_host(payloads):
    call = mw._PreparedCall({}, {}, NOW, True, True, model="openai/sonar",
                            route=mw._CallRoute("openai", "PERPLEXITY", "perplexity", perplexity_cost_applies=True))
    meter = mw._StreamMeter(NOW, {}, True, call=call)

    meter.observe(usage_chunk())
    meter.finish(completed=True)

    assert recorded_labels(payloads) == [("PERPLEXITY", "perplexity")]


def drain(stream):
    list(stream)


def cut_off_after_one_chunk(stream):
    next(iter(stream))
    stream.close()


@pytest.mark.parametrize("ending", [drain, cut_off_after_one_chunk], ids=["completes", "cut off"])
def test_a_stream_given_no_call_is_filed_under_perplexity_whether_it_completes_or_is_cut_off(payloads, ending):
    content_chunk = SimpleNamespace(id="chatcmpl-perplexity", model="sonar", choices=[], usage=None)
    stream = mw.handle_streaming_response(iter([content_chunk, usage_chunk()]), NOW, {},
                                          upstream_provider="openai", served_by_perplexity=True)
    ending(stream)

    assert recorded_labels(payloads) == [("PERPLEXITY", "perplexity")]


def test_a_prepared_call_given_no_label_or_host_names_perplexity_for_both(payloads):
    call = mw._PreparedCall({}, {}, NOW, False, True, model="openai/sonar",
                            route=mw._loose_route("openai", True))

    mw._meter_completion(usage_chunk(), call)

    assert recorded_labels(payloads) == [("PERPLEXITY", "perplexity")]


VERTEX_CLAUDE = "claude-haiku-4-5@20251001"


def vertex_claude_chunk():
    return SimpleNamespace(id="chatcmpl-vertex", model=VERTEX_CLAUDE, choices=[],
                           usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5))


def test_a_vertex_claude_stream_and_response_given_no_call_are_filed_under_one_label_and_host(payloads):
    drain(mw.handle_streaming_response(iter([vertex_claude_chunk()]), NOW, {}, upstream_provider="vertex_ai"))
    mw.handle_response(vertex_claude_chunk(), NOW, {}, False, upstream_provider="vertex_ai")

    assert recorded_labels(payloads) == [("ANTHROPIC", "vertex"), ("ANTHROPIC", "vertex")]


def perplexity_chunk_reporting_cost():
    return SimpleNamespace(id="chatcmpl-perplexity", model="sonar", choices=[],
                           usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5, cost=0.0123))


def test_a_cut_off_perplexity_stream_drops_the_reported_cost_but_keeps_the_perplexity_label_and_host(payloads):
    call = mw._PreparedCall({}, {}, NOW, True, True, model="openai/sonar", route=mw._loose_route("openai", True))
    meter = mw._StreamMeter(NOW, {}, True, call=call)
    meter.observe(SimpleNamespace(id="chatcmpl-perplexity", model="sonar", choices=[], usage=None,
                                  _hidden_params={"usage": perplexity_chunk_reporting_cost().usage}))

    meter.finish(completed=False)

    assert recorded_labels(payloads) == [("PERPLEXITY", "perplexity")]
    assert payloads[0]["total_cost"] is None


def test_a_completed_perplexity_response_sends_the_cost_perplexity_reported(payloads):
    mw.handle_response(perplexity_chunk_reporting_cost(), NOW, {}, False,
                       route=mw._loose_route("openai", True))

    assert recorded_labels(payloads) == [("PERPLEXITY", "perplexity")]
    assert payloads[0]["total_cost"] == 0.0123


@pytest.mark.parametrize("litellm_provider, host", [
    ("anthropic_text", "anthropic"),
    ("text-completion-openai", "openai"),
    ("ollama_chat", "ollama"),
    ("cohere_chat", "cohere"),
    ("azure_text", "azure"),
    ("azure_ai", "foundry"),
    ("vertex_ai_beta", "vertex"),
    ("Bedrock", "bedrock"),
    ("vertex_ai", "vertex"),
    ("groq", "groq"),
])
def test_model_host_spells_the_host_as_coding_assistant_records_spell_it(litellm_provider, host):
    assert model_host(litellm_provider) == host


@pytest.mark.parametrize("litellm_provider", [None, "", "  ", "x" * 65, "has space", "naïve"])
def test_a_provider_name_that_is_not_a_short_slug_sends_no_model_host(litellm_provider):
    assert model_host(litellm_provider) is None


@pytest.mark.parametrize("model, kwargs", [
    pytest.param("anthropic/claude-haiku-4-5", {}, id="route-prefix"),
    pytest.param("claude-haiku-4-5", {"custom_llm_provider": "anthropic"}, id="custom-llm-provider"),
    pytest.param("sonar", {"api_base": "https://api.perplexity.ai"}, id="api-base"),
    pytest.param("gpt-4o-mini", {}, id="bare-model"),
])
def test_the_client_wrap_routes_a_call_to_the_provider_the_gateway_and_callback_resolve(model, kwargs):
    assert mw._call_route(model, kwargs).upstream_provider == resolved_litellm_provider(kwargs, model)


def test_a_route_litellm_cannot_resolve_names_no_provider_in_the_client_wrap_where_the_shared_rule_falls_back():
    model = "no-such-vendor/model"
    with pytest.raises(Exception):
        litellm_routed_provider({}, model)
    assert mw._call_route(model, {}).upstream_provider is None
    assert resolved_litellm_provider({}, model) == "no-such-vendor"


@pytest.mark.parametrize("is_async", [False, True], ids=["text_completion", "atext_completion"])
@pytest.mark.parametrize("model, provider, model_host", [
    pytest.param("anthropic/claude-haiku-4-5", "ANTHROPIC", "anthropic", id="anthropic"),
    pytest.param("text-completion-openai/gpt-3.5-turbo-instruct", "OPENAI", "openai", id="text-completion-openai"),
])
def test_a_text_completion_is_recorded_under_the_vendor_that_served_it(is_async, model, provider, model_host,
                                                                       payloads):
    request = {"model": model, "prompt": "hi", "mock_response": "hello"}
    if is_async:
        run_in_own_thread(litellm.atext_completion(**request))
    else:
        litellm.text_completion(**request)

    assert recorded_providers(payloads) == [(provider, "LITELLM", model_host)]


@pytest.mark.parametrize("is_async", [False, True], ids=["embedding", "aembedding"])
@pytest.mark.parametrize("model, provider, model_host", [
    pytest.param("openai/text-embedding-3-small", "OPENAI", "openai", id="openai"),
    pytest.param("text-embedding-3-small", "OPENAI", "openai", id="bare-openai-model"),
    pytest.param("gemini/text-embedding-004", "Google", "gemini", id="gemini"),
])
def test_an_embedding_is_recorded_under_the_vendor_that_served_it(is_async, model, provider, model_host, payloads):
    request = {"model": model, "input": ["hi"], "mock_response": [0.1, 0.2]}
    if is_async:
        run_in_own_thread(litellm.aembedding(**request))
    else:
        litellm.embedding(**request)

    assert recorded_providers(payloads) == [(provider, "LITELLM", model_host)]
    assert [payload["operation_type"] for payload in payloads] == ["EMBED"]


def test_a_call_to_a_provider_without_a_label_keeps_litellm_and_names_its_host(payloads):
    litellm.completion(model="hosted_vllm/my-model", api_base="http://127.0.0.1:9/v1", messages=MESSAGES,
                       mock_response="hello")

    assert recorded_providers(payloads) == [("LITELLM", "LITELLM", "hosted_vllm")]


def test_a_base_url_naming_perplexitys_host_labels_an_openai_route_as_api_base_does(payloads, cap_checked_providers):
    litellm.completion(model="openai/sonar", base_url="https://api.perplexity.ai", api_key="sk-fake",
                       messages=MESSAGES, mock_response="hello")

    assert cap_checked_providers == ["PERPLEXITY"]
    assert recorded_labels(payloads) == [("PERPLEXITY", "perplexity")]


PRIMARY_DOWN = Exception("primary unavailable")


def served_by_fallback(fallback):
    return {**fallback, "mock_response": "hello"}


FALLBACK_ROUTES = [
    pytest.param({"model": "openai/gpt-4o-mini"}, {"model": "anthropic/claude-haiku-4-5"},
                 ("ANTHROPIC", "anthropic"), id="openai-to-anthropic"),
    pytest.param({"model": "openai/gpt-4o-mini"}, {"model": "vertex_ai/claude-haiku-4-5@20251001"},
                 ("ANTHROPIC", "vertex"), id="openai-to-claude-on-vertex"),
    pytest.param({"model": "anthropic/claude-haiku-4-5"},
                 {"model": "openai/sonar", "api_base": "https://api.perplexity.ai"},
                 ("PERPLEXITY", "perplexity"), id="anthropic-to-openai-route-at-perplexitys-host"),
    pytest.param({"model": "openai/sonar", "api_base": "https://api.perplexity.ai"},
                 {"model": "openai/sonar-pro"},
                 ("PERPLEXITY", "perplexity"), id="same-provider-fallback-inherits-perplexitys-host"),
    pytest.param({"model": "openai/sonar", "api_base": "https://api.perplexity.ai"},
                 {"model": "openai/gpt-4o-mini", "api_base": "https://api.openai.com/v1"},
                 ("OPENAI", "openai"), id="perplexity-to-openai-at-its-own-host"),
    pytest.param({"model": "openai/sonar", "api_base": "https://api.perplexity.ai"},
                 {"model": "anthropic/claude-haiku-4-5"},
                 ("ANTHROPIC", "anthropic"), id="perplexity-to-anthropic"),
]


@pytest.mark.parametrize("request_kwargs, fallback, label", FALLBACK_ROUTES)
def test_a_completion_a_fallback_served_is_recorded_under_the_fallbacks_provider(request_kwargs, fallback, label,
                                                                                 payloads):
    litellm.completion(messages=MESSAGES, mock_response=PRIMARY_DOWN, api_key="sk-fake",
                       fallbacks=[served_by_fallback(fallback)], **request_kwargs)

    assert recorded_labels(payloads) == [label]


@pytest.mark.parametrize("request_kwargs, fallback, label", FALLBACK_ROUTES)
def test_an_async_completion_a_fallback_served_is_recorded_under_the_fallbacks_provider(request_kwargs, fallback,
                                                                                        label, payloads):
    run_in_own_thread(litellm.acompletion(messages=MESSAGES, mock_response=PRIMARY_DOWN, api_key="sk-fake",
                                          fallbacks=[served_by_fallback(fallback)], **request_kwargs))

    assert recorded_labels(payloads) == [label]


async def drain_async(stream):
    async for _ in await stream:
        pass


@pytest.mark.parametrize("request_kwargs, fallback, label", FALLBACK_ROUTES)
def test_an_async_stream_a_fallback_served_is_recorded_under_the_fallbacks_provider(request_kwargs, fallback, label,
                                                                                    payloads):
    run_in_own_thread(drain_async(litellm.acompletion(
        messages=MESSAGES, mock_response=PRIMARY_DOWN, api_key="sk-fake", stream=True,
        fallbacks=[served_by_fallback(fallback)], **request_kwargs)))

    assert recorded_labels(payloads) == [label]


@pytest.mark.parametrize("is_async", [False, True], ids=["text_completion", "atext_completion"])
def test_a_text_completion_a_fallback_served_is_recorded_under_the_fallbacks_provider(is_async, payloads):
    request = {"model": "text-completion-openai/gpt-3.5-turbo-instruct", "prompt": "hi", "api_key": "sk-fake",
               "mock_response": PRIMARY_DOWN,
               "fallbacks": [served_by_fallback({"model": "anthropic/claude-haiku-4-5"})]}
    if is_async:
        run_in_own_thread(litellm.atext_completion(**request))
    else:
        litellm.text_completion(**request)

    assert recorded_labels(payloads) == [("ANTHROPIC", "anthropic")]


GLOBAL_FALLBACK_LIST_ENDS = pytest.mark.skipif(
    not hasattr(fallback_utils, "resolve_fallbacks"),
    reason="LiteLLM before 1.113 re-enters its global fallback list on every attempt, without end")


@GLOBAL_FALLBACK_LIST_ENDS
def test_a_fallback_from_litellms_global_list_is_recorded_under_the_fallbacks_provider(payloads, monkeypatch):
    monkeypatch.setattr(litellm, "model_fallbacks", [served_by_fallback({"model": "anthropic/claude-haiku-4-5"})])

    litellm.completion(model="openai/gpt-4o-mini", messages=MESSAGES, mock_response=PRIMARY_DOWN, api_key="sk-fake")

    assert recorded_labels(payloads) == [("ANTHROPIC", "anthropic")]


def test_a_completion_its_requested_model_served_keeps_the_requested_provider_despite_fallbacks(payloads):
    litellm.completion(model="openai/gpt-4o-mini", messages=MESSAGES, mock_response="hello", api_key="sk-fake",
                       fallbacks=[served_by_fallback({"model": "anthropic/claude-haiku-4-5"})])

    assert recorded_labels(payloads) == [("OPENAI", "openai")]


def test_a_perplexity_fallback_sends_perplexitys_reported_cost_and_a_fallback_away_from_it_does_not(payloads):
    with patch.object(mw, "reported_cost_fields", return_value={"total_cost": 0.0123}):
        litellm.completion(model="anthropic/claude-haiku-4-5", messages=MESSAGES, mock_response=PRIMARY_DOWN,
                           api_key="sk-fake", fallbacks=[served_by_fallback(
                               {"model": "openai/sonar", "api_base": "https://api.perplexity.ai"})])
        litellm.completion(model="openai/sonar", api_base="https://api.perplexity.ai", messages=MESSAGES,
                           mock_response=PRIMARY_DOWN, api_key="sk-fake",
                           fallbacks=[served_by_fallback({"model": "anthropic/claude-haiku-4-5"})])

    assert [payload["total_cost"] for payload in payloads] == [0.0123, None]


def test_the_cap_check_before_a_call_judges_the_requested_provider_while_the_record_names_the_fallbacks(
        payloads, cap_checked_providers):
    """The check runs before LiteLLM knows the primary will fail, so it can only judge the requested route."""
    litellm.completion(model="openai/gpt-4o-mini", messages=MESSAGES, mock_response=PRIMARY_DOWN, api_key="sk-fake",
                       fallbacks=[served_by_fallback({"model": "anthropic/claude-haiku-4-5"})])

    assert cap_checked_providers == ["OPENAI"]
    assert recorded_labels(payloads) == [("ANTHROPIC", "anthropic")]


@GLOBAL_FALLBACK_LIST_ENDS
def test_a_routers_fallback_attempt_keeps_its_own_route_though_the_router_stamps_its_fallback_count(
        payloads, monkeypatch):
    """The Router makes each attempt as its own call and stamps its walk's count on the stream it hands back, so
    the count says nothing about LiteLLM's global fallback list, which a Router's attempts never walk."""
    monkeypatch.setattr(litellm, "model_fallbacks", [{"model": "openai/sonar", "api_base": "https://api.perplexity.ai"}])
    router = litellm.Router(model_list=[
        {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-fake",
                                                 "mock_response": PRIMARY_DOWN}},
        {"model_name": "gpt-backup", "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake",
                                                        "mock_response": "hello"}},
    ], fallbacks=[{"gpt": ["gpt-backup"]}], num_retries=0)

    async def stream_through_the_router():
        async for _ in await router.acompletion(model="gpt", messages=MESSAGES, stream=True):
            pass
    run_in_own_thread(stream_through_the_router())

    served = [payload for payload in payloads if payload["stop_reason"] != "ERROR"]
    assert recorded_labels(served) == [("OPENAI", "openai")]
