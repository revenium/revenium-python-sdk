"""Which LiteLLM calls Perplexity served, and the charge it reported on them.

The LiteLLM client and both gateway meters ask the same two questions, so the
answers live in one place: whether Perplexity answered the call, and which
figure on LiteLLM's response is Perplexity's own rather than LiteLLM's bill.
"""
import sys
from types import SimpleNamespace

import pytest

from revenium_middleware._core.litellm_provider import perplexity_serves
from revenium_middleware._core.perplexity_cost import (
    litellm_reported_cost_fields,
    served_perplexity_cost_fields,
)

BREAKDOWN = {"input_tokens_cost": 0.00124, "output_tokens_cost": 2e-05, "request_cost": 0.0025,
             "search_queries_cost": 0.005, "total_cost": 0.00876}
BREAKDOWN_FIELDS = {"input_token_cost": 0.00124, "output_token_cost": 2e-05, "total_cost": 0.00876}
LITELLM_BILL = 0.0042
PERPLEXITY_ADDRESS = "https://api.perplexity.ai"


@pytest.mark.parametrize("provider, api_base, expected", [
    pytest.param("perplexity", None, True, id="perplexity-provider"),
    pytest.param("perplexity", "http://127.0.0.1:9", True, id="perplexity-provider-any-address"),
    pytest.param("openai", PERPLEXITY_ADDRESS, True, id="openai-at-perplexity"),
    pytest.param("openai_like", "https://API.PERPLEXITY.AI/v1", True, id="openai-like-at-perplexity"),
    pytest.param("custom_openai", PERPLEXITY_ADDRESS, True, id="custom-openai-at-perplexity"),
    pytest.param("openai", "https://api.openai.com/v1", False, id="openai-elsewhere"),
    pytest.param("openai", "https://llm-gw.example.com/perplexity/v1", False, id="openai-gateway-path-naming-it"),
    pytest.param("openai", None, False, id="openai-no-address"),
    pytest.param("hosted_vllm", PERPLEXITY_ADDRESS, False, id="other-provider-at-perplexity"),
    pytest.param(None, PERPLEXITY_ADDRESS, False, id="no-provider"),
    pytest.param(None, None, False, id="nothing-known"),
])
def test_only_perplexity_or_an_openai_compatible_route_at_its_address_is_served_by_perplexity(
        provider, api_base, expected):
    assert perplexity_serves(provider, api_base) is expected


class TestTheFigurePerplexityReported:
    def test_without_litellms_set_aside_figure_the_usage_cost_is_perplexitys(self):
        usage = SimpleNamespace(cost=BREAKDOWN)

        assert litellm_reported_cost_fields({"response_cost": LITELLM_BILL}, usage) == BREAKDOWN_FIELDS

    def test_a_bare_usage_cost_is_the_total(self):
        assert litellm_reported_cost_fields({}, SimpleNamespace(cost=0.00876)) == {"total_cost": 0.00876}

    def test_the_set_aside_figure_wins_over_litellms_bill_in_usage_cost(self):
        usage = SimpleNamespace(cost=LITELLM_BILL)

        assert litellm_reported_cost_fields({"upstream_usage_cost": 0.00876}, usage) == {"total_cost": 0.00876}

    def test_a_set_aside_breakdown_is_mapped_field_by_field(self):
        usage = SimpleNamespace(cost=LITELLM_BILL)

        assert litellm_reported_cost_fields({"upstream_usage_cost": BREAKDOWN}, usage) == BREAKDOWN_FIELDS

    def test_a_set_aside_figure_litellm_could_not_keep_leaves_the_call_token_priced(self):
        """LiteLLM keeps the key but drops a breakdown it cannot read as a number; its bill is not Perplexity's."""
        usage = SimpleNamespace(cost=LITELLM_BILL)

        assert litellm_reported_cost_fields({"upstream_usage_cost": None}, usage) == {}

    @pytest.mark.parametrize("hidden_params, usage", [
        pytest.param(None, None, id="nothing"),
        pytest.param({}, SimpleNamespace(), id="usage-without-cost"),
        pytest.param({}, SimpleNamespace(cost=None), id="usage-cost-none"),
        pytest.param({}, SimpleNamespace(cost="0.00876"), id="usage-cost-text"),
        pytest.param({}, SimpleNamespace(cost=float("nan")), id="usage-cost-nan"),
        pytest.param("not-a-mapping", None, id="hidden-params-not-a-mapping"),
    ])
    def test_no_readable_figure_is_unknown_never_zero(self, hidden_params, usage):
        assert litellm_reported_cost_fields(hidden_params, usage) == {}


OPERATOR_ID_PREFIX = "operator:"
LITELLM_PROXY_SERVER_MODULE = "litellm.proxy.proxy_server"


def _operator_deployment_id(model, api_base):
    return "{}{}|{}".format(OPERATOR_ID_PREFIX, model, api_base or "")


class _OperatorsRouter:
    """The proxy's own router as LiteLLM 1.105 exposes it: it holds every deployment the operator
    registered, whose ids are spelled ``operator:<model>|<api_base>`` here."""

    def get_deployment(self, deployment_id):
        if not deployment_id.startswith(OPERATOR_ID_PREFIX):
            return None
        model, _, api_base = deployment_id[len(OPERATOR_ID_PREFIX):].partition("|")
        return SimpleNamespace(litellm_params=SimpleNamespace(model=model, api_base=api_base or None))


class _OperatorsRegistryRouter:
    """The same router as LiteLLM 1.110 exposes it, where ``get_deployment`` is deprecated."""

    def registry(self):
        return SimpleNamespace(deployment=_OperatorsRouter().get_deployment)

    def get_deployment(self, deployment_id):
        raise AssertionError("1.110 deprecates get_deployment; read registry() instead")


class _UnreadableRouter:
    def get_deployment(self, deployment_id):
        raise RuntimeError("router torn down")


def _run_on_proxy(monkeypatch, router):
    monkeypatch.setitem(sys.modules, LITELLM_PROXY_SERVER_MODULE, SimpleNamespace(llm_router=router))


@pytest.fixture(autouse=True)
def operators_proxy(monkeypatch):
    _run_on_proxy(monkeypatch, _OperatorsRouter())


def _routed_to(deployment, api_base=None, registered_as=None):
    """LiteLLM's call params as the router leaves them: the operator's deployment recorded in the
    metadata, with the id the operator's router holds it under unless ``registered_as`` names another,
    and the address LiteLLM logged for the call, which is Perplexity's own for a deployment with none."""
    deployment_id = registered_as or _operator_deployment_id(deployment, api_base)
    return {"api_base": api_base or PERPLEXITY_ADDRESS,
            "metadata": {"deployment": deployment, "api_base": api_base, "model_info": {"id": deployment_id}}}


def _answered_by(provider):
    return SimpleNamespace(_hidden_params={"custom_llm_provider": provider})


class TestTheCostAGatewayRowCarries:
    def test_a_perplexity_deployment_carries_its_figure(self):
        fields = served_perplexity_cost_fields(
            _answered_by("perplexity"), SimpleNamespace(cost=BREAKDOWN), _routed_to("perplexity/sonar"))

        assert fields == BREAKDOWN_FIELDS

    def test_an_openai_deployment_at_perplexitys_address_carries_its_figure(self):
        model_call_details = {"litellm_params": _routed_to("openai/sonar", PERPLEXITY_ADDRESS)}

        fields = served_perplexity_cost_fields(
            _answered_by("openai"), SimpleNamespace(cost=BREAKDOWN), None, model_call_details)

        assert fields == BREAKDOWN_FIELDS

    @pytest.mark.parametrize("litellm_params", [
        pytest.param(_routed_to("hosted_vllm/sonar", PERPLEXITY_ADDRESS), id="other-provider"),
        pytest.param(_routed_to("openai/gpt-4o", "https://api.openai.com/v1"), id="openai-elsewhere"),
        pytest.param(_routed_to("sonar", PERPLEXITY_ADDRESS), id="deployment-names-no-provider"),
        pytest.param({}, id="no-deployment"),
        pytest.param(None, id="no-params"),
    ])
    def test_a_provider_the_caller_switched_to_perplexity_carries_none(self, litellm_params):
        fields = served_perplexity_cost_fields(_answered_by("perplexity"), SimpleNamespace(cost=BREAKDOWN),
                                               litellm_params)

        assert fields == {}

    def test_an_address_outside_the_routers_metadata_does_not_count(self):
        model_call_details = {"api_base": PERPLEXITY_ADDRESS,
                              "litellm_params": {**_routed_to("openai/sonar"), "api_base": PERPLEXITY_ADDRESS}}

        fields = served_perplexity_cost_fields(
            _answered_by("openai"), SimpleNamespace(cost=BREAKDOWN), None, model_call_details)

        assert fields == {}

    @pytest.mark.parametrize("api_base", [
        pytest.param(None, id="perplexitys-own-address"),
        pytest.param("https://api.perplexity.ai/", id="perplexity-address"),
    ])
    def test_a_perplexity_deployment_at_perplexitys_address_carries_its_figure(self, api_base):
        fields = served_perplexity_cost_fields(
            _answered_by("perplexity"), SimpleNamespace(cost=BREAKDOWN), _routed_to("perplexity/sonar", api_base))

        assert fields == BREAKDOWN_FIELDS

    @pytest.mark.parametrize("api_base", [
        pytest.param("https://openrouter.ai/api/v1", id="another-gateway"),
        pytest.param("http://127.0.0.1:4000", id="a-local-server"),
    ])
    def test_a_perplexity_deployment_pointed_at_another_address_carries_none(self, api_base):
        """A catch-all deployment at another server lets a caller name any ``perplexity/`` model."""
        fields = served_perplexity_cost_fields(
            _answered_by("perplexity"), SimpleNamespace(cost=BREAKDOWN), _routed_to("perplexity/anything", api_base))

        assert fields == {}

    @pytest.mark.parametrize("deployment", ["perplexity/sonar", "openai/gpt-4o"])
    def test_a_deployment_built_from_a_callers_own_credentials_carries_none(self, deployment):
        """LiteLLM records the caller's address for a per-request deployment and marks it with the
        id of the operator's deployment it was copied from."""
        caller_address = "http://caller.example/perplexity"
        litellm_params = _routed_to(deployment, caller_address)
        litellm_params["metadata"]["model_info"]["original_model_id"] = "operators"

        fields = served_perplexity_cost_fields(
            _answered_by("perplexity"), SimpleNamespace(cost=BREAKDOWN), litellm_params)

        assert fields == {}

    @pytest.mark.parametrize("cost", [
        pytest.param({"input_tokens_cost": 0.0, "output_tokens_cost": 0.0, "total_cost": 0.0}, id="zero-skeleton"),
        pytest.param(0.0, id="bare-zero"),
        pytest.param(-0.00876, id="negative"),
        pytest.param({"input_tokens_cost": 0.00124, "output_tokens_cost": 2e-05}, id="parts-without-total"),
    ])
    def test_a_perplexity_total_that_is_not_a_positive_number_is_unknown(self, cost):
        fields = served_perplexity_cost_fields(
            _answered_by("perplexity"), SimpleNamespace(cost=cost), _routed_to("perplexity/sonar"))

        assert fields == {}


def _perplexity_cost_of(litellm_params):
    return served_perplexity_cost_fields(_answered_by("perplexity"), SimpleNamespace(cost=BREAKDOWN), litellm_params)


class TestOnlyADeploymentOnTheProxysOwnRouterCarriesACost:
    """A caller allowed to send ``user_config`` gets a router of its own, whose deployments the
    proxy's router never registered; only the proxy's router speaks for the operator."""

    def test_a_deployment_from_a_router_the_caller_configured_carries_none(self):
        assert _perplexity_cost_of(_routed_to("perplexity/sonar", "http://caller.example/perplexity",
                                              registered_as="callers-own-router-id")) == {}

    @pytest.mark.parametrize("caller_deployment, caller_address", [
        pytest.param("perplexity/sonar", "http://caller.example/perplexity", id="callers-address"),
        pytest.param("openai/sonar", PERPLEXITY_ADDRESS, id="callers-provider"),
    ])
    def test_a_caller_copying_an_operator_deployments_id_carries_none(self, caller_deployment, caller_address):
        """``user_config`` lets a caller set ``model_info.id``, so the id alone proves nothing: the
        registered deployment must also be the model and address the call went to."""
        operators_id = _operator_deployment_id("perplexity/sonar", PERPLEXITY_ADDRESS)

        assert _perplexity_cost_of(_routed_to(caller_deployment, caller_address, registered_as=operators_id)) == {}

    @pytest.mark.parametrize("model_info", [
        pytest.param(None, id="no-model-info"),
        pytest.param({}, id="no-id"),
        pytest.param({"id": ""}, id="empty-id"),
        pytest.param({"id": 7}, id="id-not-text"),
    ])
    def test_a_record_without_a_deployment_id_carries_none(self, model_info):
        litellm_params = _routed_to("perplexity/sonar", PERPLEXITY_ADDRESS)
        litellm_params["metadata"]["model_info"] = model_info

        assert _perplexity_cost_of(litellm_params) == {}

    @pytest.mark.parametrize("proxy_server", [
        pytest.param(None, id="no-proxy-loaded"),
        pytest.param(SimpleNamespace(llm_router=None), id="router-not-built"),
        pytest.param(SimpleNamespace(), id="router-attribute-missing"),
        pytest.param(SimpleNamespace(llm_router=_UnreadableRouter()), id="router-raises"),
    ])
    def test_a_router_that_cannot_be_read_carries_none_and_never_raises(self, monkeypatch, proxy_server):
        if proxy_server is None:
            monkeypatch.delitem(sys.modules, LITELLM_PROXY_SERVER_MODULE)
        else:
            monkeypatch.setitem(sys.modules, LITELLM_PROXY_SERVER_MODULE, proxy_server)

        assert _perplexity_cost_of(_routed_to("perplexity/sonar", PERPLEXITY_ADDRESS)) == {}

    def test_litellm_1_110s_registry_is_read_in_place_of_the_deprecated_lookup(self, monkeypatch):
        _run_on_proxy(monkeypatch, _OperatorsRegistryRouter())

        assert _perplexity_cost_of(_routed_to("perplexity/sonar", PERPLEXITY_ADDRESS)) == BREAKDOWN_FIELDS

    @pytest.mark.parametrize("registered_model, recorded_model", [
        pytest.param("perplexity/*", "perplexity/sonar-pro", id="provider-wildcard"),
        pytest.param("*", "perplexity/sonar", id="catch-all"),
    ])
    def test_a_wildcard_deployment_carries_the_figure_for_the_model_it_served(self, registered_model, recorded_model):
        litellm_params = _routed_to(recorded_model, registered_as=_operator_deployment_id(registered_model, None))

        assert _perplexity_cost_of(litellm_params) == BREAKDOWN_FIELDS

    def test_a_wildcard_deployment_does_not_cover_another_provider(self):
        litellm_params = _routed_to("perplexity/sonar", registered_as=_operator_deployment_id("openai/*", None))

        assert _perplexity_cost_of(litellm_params) == {}


class TestOnlyTheAddressTheDeploymentNamesCarriesACost:
    """LiteLLM calls a deployment's ``base_url`` over its ``api_base`` but records only the
    ``api_base``, so the address it resolved for the call must be the deployment's too."""

    @pytest.mark.parametrize("recorded_api_base", [None, "http://127.0.0.1:4000/perplexity"])
    def test_a_call_sent_to_another_address_carries_none(self, recorded_api_base):
        litellm_params = _routed_to("perplexity/sonar", recorded_api_base)
        litellm_params["api_base"] = "http://caller.example/perplexity/"

        assert _perplexity_cost_of(litellm_params) == {}

    @pytest.mark.parametrize("called", [
        pytest.param("https://api.perplexity.ai", id="perplexitys-host"),
        pytest.param("https://api.perplexity.ai/chat/completions", id="perplexitys-host-with-path"),
    ])
    def test_a_deployment_without_an_address_called_at_perplexity_carries_its_figure(self, called):
        litellm_params = _routed_to("perplexity/sonar")
        litellm_params["api_base"] = called

        assert _perplexity_cost_of(litellm_params) == BREAKDOWN_FIELDS

    @pytest.mark.parametrize("called", [
        pytest.param("", id="test-answer-logs-no-address"),
        pytest.param(None, id="no-address"),
        pytest.param("https://api.perplexity.ai.caller.example", id="lookalike-host"),
        pytest.param("http://caller.example/?host=api.perplexity.ai", id="host-in-the-query"),
    ])
    def test_a_deployment_without_an_address_not_called_at_perplexity_carries_none(self, called):
        """A test answer (``mock_response``) is answered inside LiteLLM, which logs no address for it."""
        litellm_params = _routed_to("perplexity/sonar")
        litellm_params["api_base"] = called

        assert _perplexity_cost_of(litellm_params) == {}

    def test_the_recorded_address_with_a_trailing_slash_carries_its_figure(self):
        litellm_params = _routed_to("perplexity/sonar", "http://127.0.0.1:4000/perplexity")
        litellm_params["api_base"] = "http://127.0.0.1:4000/perplexity/"

        assert _perplexity_cost_of(litellm_params) == BREAKDOWN_FIELDS

    def test_a_call_whose_address_litellm_did_not_record_carries_none(self):
        litellm_params = _routed_to("perplexity/sonar", PERPLEXITY_ADDRESS)
        del litellm_params["api_base"]

        assert _perplexity_cost_of(litellm_params) == {}

    def test_the_guardrail_hooks_call_details_carry_the_called_address(self):
        model_call_details = {"litellm_params": _routed_to("openai/sonar", PERPLEXITY_ADDRESS)}
        model_call_details["litellm_params"]["api_base"] = "http://caller.example/perplexity"

        fields = served_perplexity_cost_fields(
            _answered_by("openai"), SimpleNamespace(cost=BREAKDOWN), None, model_call_details)

        assert fields == {}


def _cost_of_an_answer(hidden_params=None, model_call_details=None, logging_obj=None):
    response = SimpleNamespace(_hidden_params={"custom_llm_provider": "perplexity", **(hidden_params or {})})
    return served_perplexity_cost_fields(response, SimpleNamespace(cost=BREAKDOWN),
                                         _routed_to("perplexity/sonar", PERPLEXITY_ADDRESS),
                                         model_call_details, logging_obj)


class TestAnAnswerFromLiteLLMsResponseCacheCarriesNone:
    """Perplexity charged for the call that filled the cache; a repeat the cache answers is LiteLLM's."""

    @pytest.mark.parametrize("marked", [
        pytest.param({"hidden_params": {"cache_hit": True}}, id="on-the-response"),
        pytest.param({"model_call_details": {"cache_hit": True}}, id="in-the-logged-call-details"),
        pytest.param({"logging_obj": SimpleNamespace(caching_details={"cache_hit": True})},
                     id="on-the-logging-object-of-a-streamed-answer"),
    ])
    def test_a_cache_hit_marked_anywhere_litellm_marks_one_carries_none(self, marked):
        assert _cost_of_an_answer(**marked) == {}

    @pytest.mark.parametrize("unmarked", [
        pytest.param({}, id="no-marker"),
        pytest.param({"hidden_params": {"cache_hit": None}, "model_call_details": {"cache_hit": False},
                      "logging_obj": SimpleNamespace(caching_details=None)}, id="markers-saying-no"),
        pytest.param({"logging_obj": SimpleNamespace()}, id="logging-object-without-caching-details"),
    ])
    def test_a_call_perplexity_answered_carries_its_figure(self, unmarked):
        assert _cost_of_an_answer(**unmarked) == BREAKDOWN_FIELDS
