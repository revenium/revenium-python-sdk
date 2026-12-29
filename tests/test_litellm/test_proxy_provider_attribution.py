"""A call through the LiteLLM proxy is recorded and capped under the vendor that served it (BACK-4338).

The guardrail recorded every proxied call under provider LITELLM and checked
its caps under that label, so a cap scoped to provider Anthropic never held a
Claude call made through the gateway. The record now names the vendor LiteLLM
routed the call to, with LiteLLM's own name for it as model_host (left out
when LiteLLM named none), and the pre-call check names the vendor the request's
model group is deployed on. The deprecated callback records the same way.
"""
import datetime
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from fastapi import HTTPException  # noqa: E402
from litellm import Router  # noqa: E402

from revenium_middleware._core import enforcement  # noqa: E402
from revenium_middleware.litellm.proxy import middleware as callback  # noqa: E402
from revenium_middleware.litellm.proxy._routed_provider import routed_provider  # noqa: E402
from revenium_middleware.litellm.proxy.guardrail import ReveniumGuardrail  # noqa: E402

from .proxy_hook_harness import (  # noqa: E402
    GuardrailResponse,
    after_pre_call,
    base_kwargs,
    drive_metering,
    guardrail_data,
    make_key_dict,
    make_success_response,
    run_hook,
    run_inline,
    submitted_args,
)

NOW = datetime.datetime(2026, 10, 14, 12, 0, 0, tzinfo=datetime.timezone.utc)

NO_MODEL_HOST = "<absent>"

SERVED_VENDORS = [
    pytest.param("anthropic", "claude-haiku-4-5", "ANTHROPIC", "anthropic", id="anthropic"),
    pytest.param("openai", "gpt-4o-mini", "OPENAI", "openai", id="openai"),
    pytest.param("gemini", "gemini-2.0-flash", "Google", "gemini", id="gemini"),
    pytest.param("azure", "my-deployment", "Azure", "azure", id="azure"),
    pytest.param("vertex_ai", "claude-haiku-4-5@20251001", "ANTHROPIC", "vertex", id="vertex-claude"),
    pytest.param("bedrock", "anthropic.claude-3-haiku-20240307-v1:0", "Bedrock", "bedrock", id="bedrock"),
    pytest.param("azure_ai", "claude-sonnet-4-5", "Foundry", "foundry", id="foundry-claude"),
    pytest.param("azure_ai", "mistral-large-latest", "LITELLM", "foundry", id="foundry-other-model"),
    pytest.param("groq", "llama-3.1-8b-instant", "LITELLM", "groq", id="vendor-without-a-label"),
]

MODEL_GROUPS = [
    {"model_name": "claude", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}},
    {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-4o-mini"}},
    {"model_name": "fast", "litellm_params": {"model": "groq/llama-3.1-8b-instant"}},
    {"model_name": "claude-anywhere", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}},
    {"model_name": "claude-anywhere", "litellm_params": {"model": "bedrock/anthropic.claude-3-haiku-20240307-v1:0"}},
    {"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}},
    {"model_name": "gemini-chat", "litellm_params": {"model": "gemini/gemini-2.0-flash"}},
    {"model_name": "azure-chat", "litellm_params": {"model": "azure/my-deployment"}},
    {"model_name": "claude-foundry", "litellm_params": {"model": "azure_ai/claude-sonnet-4-5"}},
    {"model_name": "claude-bedrock", "litellm_params": {"model": "bedrock/anthropic.claude-3-haiku-20240307-v1:0"}},
]


class Usage:
    prompt_tokens = 5
    completion_tokens = 10
    total_tokens = 15


@pytest.fixture
def guardrail():
    from revenium_middleware.litellm.proxy import _metering_owner

    _metering_owner.reset_metering_owner()
    instance = ReveniumGuardrail(guardrail_name="revenium")
    yield instance
    _metering_owner.reset_metering_owner()


@pytest.fixture
def submit():
    with patch("revenium_middleware.litellm.proxy.guardrail.submit_ai_event") as mock, \
            patch("revenium_middleware.litellm.proxy.guardrail.run_async_in_thread", side_effect=drive_metering):
        yield mock


@pytest.fixture
def proxy_router(monkeypatch):
    """Stand in for the running proxy's ``llm_router``: a real Router over MODEL_GROUPS, or ``router``."""
    def serve(llm_router):
        monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", SimpleNamespace(llm_router=llm_router))

    def install(router=None):
        serve(router if router is not None else Router(model_list=MODEL_GROUPS))
    serve(None)
    return install


@pytest.fixture
def breached_cap(monkeypatch):
    def seed(provider):
        monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
        monkeypatch.delenv("REVENIUM_BYPASS", raising=False)
        monkeypatch.setattr(enforcement, "_cached_rules", [{
            "ruleId": 4338, "name": "%s cap" % provider, "metricType": "TOTAL_COST", "threshold": 10.0,
            "currentValue": 11.5, "periodType": "MONTHLY", "breached": True, "shadowMode": False,
            "filters": [{"dimension": "PROVIDER", "operator": "IS", "value": provider}],
        }])
        monkeypatch.setattr(enforcement, "_cache_timestamp", float("inf"))
        monkeypatch.setattr(enforcement, "_cache_initialized", True)
        monkeypatch.setattr(enforcement, "_load_cache_from_disk", lambda: None)
        monkeypatch.setattr(enforcement, "_ensure_poller_running", lambda: None)
        monkeypatch.setattr(enforcement, "_fetch_rules", lambda: None)
    return seed


def serving(*deployments):
    """A router holding deployments LiteLLM's own Router refuses to load, as an operator's config could still name."""
    return SimpleNamespace(get_model_list=lambda model_name=None: list(deployments))


async def pre_call(guardrail, model):
    return await guardrail.async_pre_call_hook(
        user_api_key_dict=make_key_dict(), cache=MagicMock(), data=guardrail_data(model=model),
        call_type="completion",
    )


def recorded_provider(submit):
    args = submitted_args(submit)
    return args["provider"], args["model_source"], args.get("model_host", NO_MODEL_HOST)


@pytest.fixture
def callback_submit():
    with patch.object(callback, "run_async_in_thread", side_effect=run_inline), \
            patch.object(callback, "get_client", return_value=object()), \
            patch.object(callback, "submit_ai_event") as mock:
        yield mock


class TestTheRecordNamesTheServingVendor:

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_provider, upstream_model, provider, model_host", SERVED_VENDORS)
    async def test_a_successful_call(self, guardrail, submit, litellm_provider, upstream_model, provider, model_host):
        data = guardrail_data(model="team-alias", custom_llm_provider=litellm_provider, upstream_model=upstream_model)

        await guardrail.async_post_call_success_hook(
            data=after_pre_call(data), user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(usage=Usage()),
        )

        assert recorded_provider(submit) == (provider, "LITELLM", model_host)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_provider, upstream_model, provider, model_host", SERVED_VENDORS)
    async def test_a_failed_call(self, guardrail, submit, litellm_provider, upstream_model, provider, model_host):
        data = guardrail_data(model="team-alias", custom_llm_provider=litellm_provider, upstream_model=upstream_model)

        await guardrail.async_post_call_failure_hook(
            request_data=after_pre_call(data), original_exception=Exception("upstream failed"),
            user_api_key_dict=make_key_dict(),
        )

        assert recorded_provider(submit) == (provider, "LITELLM", model_host)

    @pytest.mark.asyncio
    async def test_a_failed_call_reads_the_provider_from_litellms_own_call_details_first(self, guardrail, submit):
        data = guardrail_data(model="team-alias", custom_llm_provider="openai", upstream_model="gpt-4o-mini")
        data["litellm_params"] = {"custom_llm_provider": "anthropic"}

        await guardrail.async_post_call_failure_hook(
            request_data=after_pre_call(data), original_exception=Exception("upstream failed"),
            user_api_key_dict=make_key_dict(),
        )

        assert recorded_provider(submit) == ("OPENAI", "LITELLM", "openai")

    @pytest.mark.asyncio
    async def test_a_streamed_anthropic_route_call(self, guardrail, submit):
        kwargs = {
            "model": "claude-haiku-4-5", "call_type": "anthropic_messages", "stream": True,
            "custom_llm_provider": "anthropic", "litellm_call_id": "litellm-call-id-4338",
            "litellm_params": {"metadata": {"headers": {}}},
        }

        await guardrail.async_log_success_event(kwargs, GuardrailResponse(usage=Usage()), NOW, NOW)

        assert recorded_provider(submit) == ("ANTHROPIC", "LITELLM", "anthropic")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_provider, upstream_model, provider, model_host", [
        pytest.param(None, "claude-haiku-4-5", "ANTHROPIC", "anthropic", id="named-by-the-call-type-alone"),
        pytest.param("bedrock", "anthropic.claude-3-haiku-20240307-v1:0", "Bedrock", "bedrock",
                     id="claude-on-bedrock"),
        pytest.param("vertex_ai", "claude-haiku-4-5@20251001", "ANTHROPIC", "vertex", id="claude-on-vertex"),
    ])
    async def test_a_streamed_messages_call(self, guardrail, submit, litellm_provider, upstream_model, provider,
                                            model_host):
        kwargs = {
            "model": upstream_model, "call_type": "anthropic_messages", "stream": True,
            "litellm_call_id": "litellm-call-id-4338-messages", "litellm_params": {"metadata": {"headers": {}}},
        }
        if litellm_provider:
            kwargs["custom_llm_provider"] = litellm_provider

        await guardrail.async_log_success_event(kwargs, GuardrailResponse(usage=Usage()), NOW, NOW)

        assert recorded_provider(submit) == (provider, "LITELLM", model_host)

    @pytest.mark.asyncio
    async def test_a_streamed_responses_call(self, submit):
        from revenium_middleware.litellm.proxy import _metering_owner

        _metering_owner.reset_metering_owner()
        metering_guardrail = ReveniumGuardrail(
            guardrail_name="revenium", event_hook=["pre_call", "post_call"], default_on=True)
        kwargs = {
            "model": "gpt-5-mini", "call_type": "aresponses", "stream": True, "custom_llm_provider": "openai",
            "litellm_call_id": "litellm-call-id-4338-responses", "litellm_params": {"metadata": {"headers": {}}},
        }
        try:
            await metering_guardrail.async_log_success_event(kwargs, GuardrailResponse(usage=Usage()), NOW, NOW)
        finally:
            _metering_owner.reset_metering_owner()

        assert recorded_provider(submit) == ("OPENAI", "LITELLM", "openai")

    @pytest.mark.asyncio
    async def test_the_requested_models_prefix_never_names_the_vendor_litellm_did_not(self, guardrail, submit):
        """Until LiteLLM routes the call its logging object holds the caller's requested model, so a prefix there
        is the caller's text, not a route LiteLLM took."""
        await guardrail.async_post_call_success_hook(
            data=after_pre_call(guardrail_data(model="anthropic/claude-haiku-4-5")),
            user_api_key_dict=make_key_dict(), response=GuardrailResponse(usage=Usage()),
        )

        assert recorded_provider(submit) == ("LITELLM", "LITELLM", NO_MODEL_HOST)

    @pytest.mark.asyncio
    async def test_a_call_naming_no_vendor_falls_back_to_litellm(self, guardrail, submit):
        await guardrail.async_post_call_success_hook(
            data=after_pre_call(guardrail_data(model="team-alias")),
            user_api_key_dict=make_key_dict(), response=GuardrailResponse(usage=Usage()),
        )

        assert recorded_provider(submit) == ("LITELLM", "LITELLM", NO_MODEL_HOST)


class TestTheDeprecatedCallbackRecordNamesTheServingVendor:

    @pytest.mark.parametrize("litellm_provider, upstream_model, provider, model_host", SERVED_VENDORS)
    def test_a_successful_call(self, callback_submit, litellm_provider, upstream_model, provider, model_host):
        run_hook(callback.proxy_handler_instance.async_log_success_event(
            base_kwargs(model=upstream_model, custom_llm_provider=litellm_provider),
            make_success_response(Usage()), NOW, NOW,
        ))

        assert recorded_provider(callback_submit) == (provider, "LITELLM", model_host)

    @pytest.mark.parametrize("litellm_provider, upstream_model, provider, model_host", SERVED_VENDORS)
    def test_a_failed_call(self, callback_submit, litellm_provider, upstream_model, provider, model_host):
        run_hook(callback.proxy_handler_instance.async_log_failure_event(
            base_kwargs(model=upstream_model, custom_llm_provider=litellm_provider),
            Exception("upstream failed"), NOW, NOW,
        ))

        assert recorded_provider(callback_submit) == (provider, "LITELLM", model_host)

    @pytest.mark.parametrize("model", ["team-alias", "anthropic/claude-haiku-4-5"])
    def test_a_call_naming_no_vendor_records_no_model_host(self, callback_submit, model):
        run_hook(callback.proxy_handler_instance.async_log_success_event(
            base_kwargs(model=model), make_success_response(Usage()), NOW, NOW,
        ))

        assert recorded_provider(callback_submit) == ("LITELLM", "LITELLM", NO_MODEL_HOST)


class TestTheCapCheckNamesTheDeployedVendor:

    @pytest.mark.parametrize("model, provider", [
        pytest.param("claude", "ANTHROPIC", id="model-group"),
        pytest.param("gpt", "OPENAI", id="other-model-group"),
        pytest.param("gemini-chat", "Google", id="google-model-group"),
        pytest.param("azure-chat", "Azure", id="azure-model-group"),
        pytest.param("claude-foundry", "Foundry", id="claude-on-foundry-model-group"),
        pytest.param("fast", "LITELLM", id="vendor-without-a-label"),
        pytest.param("anthropic/claude-haiku-4-5", "ANTHROPIC", id="wildcard-route"),
        pytest.param("claude-anywhere", None, id="group-over-two-vendors-is-unknown"),
        pytest.param("groq/llama-3.1-8b-instant", "LITELLM", id="undeployed-route-prefix-without-a-label"),
        pytest.param("not-deployed", None, id="undeployed-bare-name-is-unknown"),
    ])
    def test_the_requested_model_group_decides(self, proxy_router, model, provider):
        proxy_router()

        assert routed_provider({"model": model}) == provider

    def test_a_route_prefix_decides_without_a_router(self, proxy_router):
        assert routed_provider({"model": "openai/gpt-4o-mini"}) == "OPENAI"
        assert routed_provider({"model": "team-alias"}) is None

    @pytest.mark.parametrize("deployment", [
        pytest.param({"model": "my-private-model"}, id="bare-name-litellm-cannot-resolve"),
        pytest.param({}, id="no-model"),
    ])
    def test_a_deployment_naming_no_provider_leaves_the_vendor_unknown(self, proxy_router, deployment):
        proxy_router(serving({"model_name": "private", "litellm_params": deployment}))

        assert routed_provider({"model": "private"}) is None

    @pytest.mark.asyncio
    async def test_a_breached_anthropic_cap_holds_a_deployment_naming_no_provider(
            self, guardrail, proxy_router, breached_cap):
        proxy_router(serving({"model_name": "private", "litellm_params": {"model": "my-private-model"}}))
        breached_cap("Anthropic")

        with pytest.raises(HTTPException) as refused:
            await pre_call(guardrail, "private")

        assert refused.value.status_code == 429

    @pytest.mark.asyncio
    @pytest.mark.parametrize("environment", [
        pytest.param({}, id="breaker-off"),
        pytest.param({"REVENIUM_CIRCUIT_BREAKER_ENABLED": "true", "REVENIUM_BYPASS": "true"}, id="bypassed"),
    ])
    async def test_no_cap_check_never_reads_the_router(self, guardrail, proxy_router, monkeypatch, environment):
        monkeypatch.delenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", raising=False)
        monkeypatch.delenv("REVENIUM_BYPASS", raising=False)
        for name, value in environment.items():
            monkeypatch.setenv(name, value)
        router = MagicMock()
        proxy_router(router)

        assert (await pre_call(guardrail, "claude"))["model"] == "claude"
        router.get_model_list.assert_not_called()

    @pytest.mark.parametrize("model, request_routing, provider", [
        pytest.param("gpt", {"custom_llm_provider": "anthropic"}, None, id="request-names-another-provider"),
        pytest.param("gpt", {"custom_llm_provider": "openai"}, "OPENAI", id="request-names-the-same-provider"),
        pytest.param("gpt", {"custom_llm_provider": None}, "OPENAI", id="request-clears-the-provider"),
        pytest.param("openai/gpt-4o-mini", {"custom_llm_provider": "anthropic"}, None,
                     id="undeployed-prefix-and-request-disagree"),
        pytest.param("not-deployed", {"custom_llm_provider": "anthropic"}, None, id="undeployed-bare-name"),
    ])
    def test_a_request_that_routes_itself_is_held_unless_it_agrees_with_the_deployment(
            self, proxy_router, model, request_routing, provider):
        """LiteLLM lays a request's own ``custom_llm_provider`` over the deployment's, so the deployment alone does
        not say which vendor serves it."""
        proxy_router()

        assert routed_provider({"model": model, **request_routing}) == provider

    @pytest.mark.asyncio
    async def test_a_breached_anthropic_cap_holds_an_openai_group_the_request_routes_to_anthropic(
            self, guardrail, proxy_router, breached_cap):
        proxy_router()
        breached_cap("Anthropic")
        data = guardrail_data(model="gpt")
        data["custom_llm_provider"] = "anthropic"

        with pytest.raises(HTTPException) as refused:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=make_key_dict(), cache=MagicMock(), data=data, call_type="completion")

        assert refused.value.status_code == 429

    @pytest.mark.parametrize("user_config", [
        pytest.param({"model_list": [{"model_name": "gpt", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}}]},
                     id="callers-router-sends-it-to-another-provider"),
        pytest.param({"model_list": [{"model_name": "gpt", "litellm_params": {"model": "openai/gpt-4o-mini"}}]},
                     id="callers-router-names-the-same-provider"),
        pytest.param({}, id="empty-user-config"),
    ])
    def test_a_request_carrying_its_own_router_config_leaves_the_vendor_unknown(self, proxy_router, user_config):
        """LiteLLM serves a request that carries ``user_config`` from a Router built from the caller's own
        ``model_list`` (``_route_user_config_request`` in litellm/proxy/route_llm_request.py), so the operator's
        deployments do not say where it goes."""
        proxy_router()

        assert routed_provider({"model": "gpt", "user_config": user_config}) is None

    def test_a_null_user_config_routes_as_if_it_were_absent(self, proxy_router):
        """LiteLLM drops a null ``user_config`` before it routes the request."""
        proxy_router()

        assert routed_provider({"model": "gpt", "user_config": None}) == "OPENAI"

    @pytest.mark.parametrize("model", [
        pytest.param("anthropic/claude-haiku-4-5,openai/gpt-4o-mini", id="route-prefixes"),
        pytest.param("claude,gpt", id="model-groups"),
        pytest.param("gpt,gpt", id="one-group-twice"),
    ])
    def test_a_request_naming_several_models_leaves_the_vendor_unknown(self, proxy_router, model):
        """LiteLLM's proxy sends a comma-separated ``model`` to each model it names (``abatch_completion``)."""
        proxy_router()

        assert routed_provider({"model": model}) is None

    @pytest.mark.parametrize("fallback_key", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
    @pytest.mark.parametrize("fallbacks", [
        pytest.param(["claude"], id="a-group-on-another-provider"),
        pytest.param(["gpt"], id="a-group-on-the-same-provider"),
        pytest.param([{"model": "anthropic/claude-haiku-4-5"}], id="a-deployment-of-the-callers-own"),
    ])
    def test_a_request_naming_its_own_fallbacks_leaves_the_vendor_unknown(self, proxy_router, fallback_key, fallbacks):
        """LiteLLM's router takes a request's own fallbacks ahead of the operator's and serves the call from them
        when the requested group fails (``Router.async_function_with_fallbacks``)."""
        proxy_router()

        assert routed_provider({"model": "gpt", fallback_key: fallbacks}) is None

    @pytest.mark.parametrize("fallback_key", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
    @pytest.mark.parametrize("no_fallbacks", [None, []])
    def test_a_request_naming_no_fallback_routes_as_if_the_field_were_absent(
            self, proxy_router, fallback_key, no_fallbacks):
        proxy_router()

        assert routed_provider({"model": "gpt", fallback_key: no_fallbacks}) == "OPENAI"

    @pytest.mark.parametrize("forcing_flag", [
        "mock_testing_fallbacks", "mock_testing_context_fallbacks", "mock_testing_content_policy_fallbacks"])
    def test_a_request_forcing_a_fallback_leaves_the_vendor_unknown(self, proxy_router, forcing_flag):
        """Each flag makes LiteLLM's router fail the requested group on purpose, so a fallback answers."""
        proxy_router()

        assert routed_provider({"model": "gpt", forcing_flag: True}) is None
        assert routed_provider({"model": "gpt", forcing_flag: False}) == "OPENAI"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("forced", [
        pytest.param({}, id="fallback-named"),
        pytest.param({"mock_testing_fallbacks": True}, id="fallback-named-and-forced"),
    ])
    async def test_a_breached_anthropic_cap_holds_an_openai_group_the_request_falls_back_from_to_claude(
            self, guardrail, proxy_router, breached_cap, forced):
        proxy_router()
        breached_cap("Anthropic")
        data = guardrail_data(model="gpt")
        data.update(fallbacks=["claude"], **forced)

        with pytest.raises(HTTPException) as refused:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=make_key_dict(), cache=MagicMock(), data=data, call_type="completion")

        assert refused.value.status_code == 429

    @pytest.mark.asyncio
    async def test_a_breached_anthropic_cap_holds_an_openai_group_the_callers_own_router_sends_to_anthropic(
            self, guardrail, proxy_router, breached_cap):
        proxy_router()
        breached_cap("Anthropic")
        data = guardrail_data(model="gpt")
        data["user_config"] = {
            "model_list": [{"model_name": "gpt", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}}]}

        with pytest.raises(HTTPException) as refused:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=make_key_dict(), cache=MagicMock(), data=data, call_type="completion")

        assert refused.value.status_code == 429

    @pytest.mark.asyncio
    async def test_a_breached_openai_cap_holds_a_request_naming_an_anthropic_and_an_openai_model(
            self, guardrail, proxy_router, breached_cap):
        proxy_router()
        breached_cap("OpenAI")

        with pytest.raises(HTTPException) as refused:
            await pre_call(guardrail, "anthropic/claude-haiku-4-5,openai/gpt-4o-mini")

        assert refused.value.status_code == 429

    def test_an_unreadable_router_leaves_the_vendor_unknown(self, proxy_router):
        proxy_router(SimpleNamespace(get_model_list=MagicMock(side_effect=RuntimeError("router changed"))))

        assert routed_provider({"model": "gpt"}) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["claude", "anthropic/claude-haiku-4-5", "claude-anywhere", "claude-foundry"])
    async def test_a_breached_anthropic_cap_stops_a_claude_call(self, guardrail, proxy_router, breached_cap, model):
        proxy_router()
        breached_cap("Anthropic")

        with pytest.raises(HTTPException) as refused:
            await pre_call(guardrail, model)

        assert refused.value.status_code == 429

    @pytest.mark.asyncio
    async def test_a_claude_call_on_bedrock_is_held_by_a_bedrock_cap_as_a_direct_bedrock_call_is(
            self, guardrail, proxy_router, breached_cap):
        """The server's ProviderVocabulary keeps Bedrock out of the Anthropic bucket, because Bedrock serves
        other vendors' models too."""
        proxy_router()
        breached_cap("Anthropic")
        assert (await pre_call(guardrail, "claude-bedrock"))["model"] == "claude-bedrock"

        breached_cap("Bedrock")
        with pytest.raises(HTTPException) as refused:
            await pre_call(guardrail, "claude-bedrock")
        assert refused.value.status_code == 429

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gpt", "fast"])
    async def test_a_breached_anthropic_cap_lets_another_vendors_call_through(
            self, guardrail, proxy_router, breached_cap, model):
        proxy_router()
        breached_cap("Anthropic")

        assert (await pre_call(guardrail, model))["model"] == model

    @pytest.mark.asyncio
    async def test_a_breached_litellm_cap_holds_a_call_to_a_vendor_the_sdk_has_no_label_for(
            self, guardrail, proxy_router, breached_cap):
        proxy_router()
        breached_cap("LiteLLM")

        with pytest.raises(HTTPException) as refused:
            await pre_call(guardrail, "fast")
        assert refused.value.status_code == 429
        assert (await pre_call(guardrail, "claude"))["model"] == "claude"


PERPLEXITY_HOSTED_OPENAI_ROUTE = {"model": "openai/sonar", "api_base": "https://api.perplexity.ai",
                                  "api_key": "pplx-fake"}
PERPLEXITY_HOSTED_OPENAI_GROUP = "pplx-openai-route"


@pytest.fixture
def client_wrapper_records():
    import threading

    from revenium_middleware.litellm.client import middleware as client_wrapper

    def run_in_own_thread(coro):
        thread = threading.Thread(target=__import__("asyncio").run, args=(coro,))
        thread.start()
        thread.join()
        return thread

    recorded = []
    with patch.object(client_wrapper, "run_async_in_thread", side_effect=run_in_own_thread), \
            patch.object(client_wrapper, "submit_ai_event", side_effect=lambda op, args, **_: recorded.append(args)):
        yield recorded


def proxied_chat(**route):
    import litellm
    litellm.completion(messages=[{"role": "user", "content": "hi"}], mock_response="hello",
                       proxy_server_request={"url": "/v1/chat/completions"}, **route)


def proxied_streamed_text_completion(**route):
    import litellm
    list(litellm.text_completion(prompt="hi", mock_response="hello", stream=True,
                                 proxy_server_request={"url": "/v1/completions"}, **route))


class TestAProxiedCallTheClientWrapperRecordsCarriesTheLabelTheGatewayChecks:
    """With a guardrail that only checks before the call, the client wrapper writes the gateway's row, so it
    labels an OpenAI-compatible deployment at Perplexity's host as the guardrail's check and record do."""

    @pytest.mark.parametrize("call", [proxied_chat, proxied_streamed_text_completion])
    def test_an_openai_route_at_perplexitys_host(self, proxy_router, client_wrapper_records, call):
        proxy_router(Router(model_list=[{"model_name": PERPLEXITY_HOSTED_OPENAI_GROUP,
                                         "litellm_params": PERPLEXITY_HOSTED_OPENAI_ROUTE}]))

        call(**PERPLEXITY_HOSTED_OPENAI_ROUTE)

        checked = routed_provider({"model": PERPLEXITY_HOSTED_OPENAI_GROUP})
        assert checked == "OPENAI"
        assert [(row["provider"], row["model_host"]) for row in client_wrapper_records] == [(checked, "openai")]
