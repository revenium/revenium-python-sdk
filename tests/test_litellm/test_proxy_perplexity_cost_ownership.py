"""A gateway row carries Perplexity's cost only for the operator's own deployment, and only once.

With ``general_settings.allow_client_side_credentials`` on, a caller may send
``user_config``: a router configuration of its own, which LiteLLM builds into a
fresh router for that one call. Its deployments are ordinary ones, at the
caller's own server, so only the proxy's own router can say whether the
deployment that served a call is one the operator set up. Deployments the
operator adds while the proxy runs (its admin API stores them in the proxy's
database, and the proxy loads them onto its router) count like the config's.

A call whose answer carries billed passes is sent as one record per pass, and
Perplexity's figure is the whole call's, so only the main record carries it.

Every call is a real request to an in-process LiteLLM proxy against a local
Perplexity-shaped upstream, as in ``test_proxy_perplexity_reported_cost``.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
pytest.importorskip("yaml")

from . import fake_perplexity_upstream  # noqa: E402
from . import test_proxy_perplexity_reported_cost as perplexity_gateway  # noqa: E402
from .test_proxy_perplexity_reported_cost import (  # noqa: E402
    CALLBACK_PATH, CALLBACK_SOURCE, GUARDRAIL_SOURCE, MESSAGES, NO_COST, PERPLEXITY_ALIAS, REPORTED_TOTAL,
    _assert_stored_at_perplexitys_reported_cost, _deployment, _guardrail_config, _only_row, _post, _sent_cost,
    _serve,
)

proxy_server = perplexity_gateway.proxy_server
metered_rows = perplexity_gateway.metered_rows
guardrail_proxy = perplexity_gateway.guardrail_proxy
callback_proxy = perplexity_gateway.callback_proxy

OPERATOR_PERPLEXITY_ALIAS = "pplx-operator"
OPERATOR_PERPLEXITY_ID = "operator-pplx"
RUNTIME_PERPLEXITY_ALIAS = "pplx-added-at-runtime"
RUNTIME_PERPLEXITY_ID = "db-pplx-1"
DEFAULT_ADDRESS_ALIAS = "pplx-default-address"
DEFAULT_ADDRESS_ID = "operator-pplx-default-address"
CALLERS_ALIAS = "callers-own"
CALLER_CREDENTIALS = {"general_settings": {"allow_client_side_credentials": True}}

BILLED_PASSES = [
    {"type": "message", "input_tokens": 4, "output_tokens": 2},
    {"type": "advisor_message", "model": "claude-opus-4-1", "input_tokens": 2, "output_tokens": 1},
]


def _operators_address(upstream):
    return fake_perplexity_upstream.api_base(upstream, "/perplexity")


def _operators_deployments(upstream):
    operators = _deployment(OPERATOR_PERPLEXITY_ALIAS, "perplexity/sonar", _operators_address(upstream))
    operators["model_info"] = {"id": OPERATOR_PERPLEXITY_ID}
    # Registered only: a call to it would leave this machine for Perplexity itself.
    at_perplexitys_default_address = {
        "model_name": DEFAULT_ADDRESS_ALIAS, "model_info": {"id": DEFAULT_ADDRESS_ID},
        "litellm_params": {"model": "perplexity/sonar", "api_key": "pplx-fake", "num_retries": 0}}
    return [operators, at_perplexitys_default_address]


def _guardrail_open_to_caller_routers(upstream):
    return {**_guardrail_config(upstream), "model_list": _operators_deployments(upstream), **CALLER_CREDENTIALS}


def _callback_open_to_caller_routers(upstream):
    return {"model_list": _operators_deployments(upstream), "litellm_settings": {"callbacks": CALLBACK_PATH},
            **CALLER_CREDENTIALS}


@pytest.fixture(scope="class")
def guardrail_open_proxy(tmp_path_factory):
    yield from _serve(_guardrail_open_to_caller_routers, tmp_path_factory)


@pytest.fixture(scope="class")
def callback_open_proxy(tmp_path_factory):
    yield from _serve(_callback_open_to_caller_routers, tmp_path_factory)


def _callers_router(proxy, copied_id, address):
    """A caller's own ``user_config``: a ``perplexity/`` deployment that LiteLLM calls at the caller's
    server, under an operator deployment's id when ``copied_id`` names one."""
    callers_address = fake_perplexity_upstream.api_base(proxy.upstream, "/perplexity/callers")
    params = {"model": "perplexity/sonar", "api_key": "callers-key", **{
        "callers-api-base": {"api_base": callers_address},
        "callers-base-url-over-the-operators-api-base": {"api_base": _operators_address(proxy.upstream),
                                                         "base_url": callers_address},
        "callers-base-url-alone": {"base_url": callers_address},
    }[address]}
    deployment = {"model_name": CALLERS_ALIAS, "litellm_params": params}
    if copied_id is not None:
        deployment["model_info"] = {"id": copied_id}
    return {"model_list": [deployment]}


CALLER_ROUTERS = [
    pytest.param(None, "callers-api-base", id="callers-router"),
    pytest.param(OPERATOR_PERPLEXITY_ID, "callers-api-base", id="copying-the-operators-id"),
    pytest.param(OPERATOR_PERPLEXITY_ID, "callers-base-url-over-the-operators-api-base",
                 id="copying-the-operators-id-and-address-with-a-base-url"),
    pytest.param(DEFAULT_ADDRESS_ID, "callers-base-url-alone",
                 id="copying-a-default-address-deployments-id-with-a-base-url"),
]


def _add_operator_deployment_at_runtime(proxy):
    """What the proxy does with a deployment its admin API stored: loads the database row onto its router."""
    database_row = SimpleNamespace(
        model_name=RUNTIME_PERPLEXITY_ALIAS, model_id=RUNTIME_PERPLEXITY_ID, model_info={},
        litellm_params={"model": "perplexity/sonar", "api_key": "pplx-fake", "num_retries": 0,
                        "api_base": fake_perplexity_upstream.api_base(proxy.upstream, "/perplexity")})
    proxy_server.proxy_config._add_deployment(db_models=[database_row])


@pytest.fixture
def billed_passes(monkeypatch):
    monkeypatch.setattr(fake_perplexity_upstream, "USAGE", {**fake_perplexity_upstream.USAGE,
                                                            "iterations": BILLED_PASSES})


def _stored_cost_of_one_call_with_passes(proxy, metered_rows, source):
    _post(proxy, {"model": PERPLEXITY_ALIAS, "messages": MESSAGES})
    records = [row for row in metered_rows(source, 2) if row["middleware_source"] == source]
    assert [row.get("operation_subtype") for row in records][1:] == ["advisor_message"], records
    for pass_record in records[1:]:
        assert _sent_cost(pass_record) == NO_COST
    return sum(row["total_cost"] or 0 for row in records)


def _assert_a_router_of_the_callers_own_sends_no_cost(proxy, metered_rows, source, copied_id, address, stream):
    _post(proxy, {"model": CALLERS_ALIAS, "messages": MESSAGES, "stream": stream,
                  "user_config": _callers_router(proxy, copied_id, address)})

    assert _sent_cost(_only_row(metered_rows(source), source)) == NO_COST


def _assert_the_operators_deployment_still_carries_perplexitys_cost(proxy, metered_rows, source, alias, stream):
    body = {"model": alias, "messages": MESSAGES, "stream": stream}
    _post(proxy, body)

    _assert_stored_at_perplexitys_reported_cost(_only_row(metered_rows(source), source), body)


STREAMED = pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat-streamed"])


class TestTheGuardrailWithCallerRoutersAllowed:
    @STREAMED
    @pytest.mark.parametrize("copied_id, address", CALLER_ROUTERS)
    def test_a_call_routed_by_the_callers_own_router_sends_no_cost(
            self, guardrail_open_proxy, metered_rows, copied_id, address, stream):
        _assert_a_router_of_the_callers_own_sends_no_cost(
            guardrail_open_proxy, metered_rows, GUARDRAIL_SOURCE, copied_id, address, stream)

    @STREAMED
    def test_the_operators_config_deployment_still_carries_perplexitys_cost(
            self, guardrail_open_proxy, metered_rows, stream):
        _assert_the_operators_deployment_still_carries_perplexitys_cost(
            guardrail_open_proxy, metered_rows, GUARDRAIL_SOURCE, OPERATOR_PERPLEXITY_ALIAS, stream)

    @STREAMED
    def test_a_deployment_the_operator_added_at_runtime_carries_perplexitys_cost(
            self, guardrail_open_proxy, metered_rows, stream):
        _add_operator_deployment_at_runtime(guardrail_open_proxy)

        _assert_the_operators_deployment_still_carries_perplexitys_cost(
            guardrail_open_proxy, metered_rows, GUARDRAIL_SOURCE, RUNTIME_PERPLEXITY_ALIAS, stream)


class TestTheCallbackWithCallerRoutersAllowed:
    @STREAMED
    @pytest.mark.parametrize("copied_id, address", CALLER_ROUTERS)
    def test_a_call_routed_by_the_callers_own_router_sends_no_cost(
            self, callback_open_proxy, metered_rows, copied_id, address, stream):
        _assert_a_router_of_the_callers_own_sends_no_cost(
            callback_open_proxy, metered_rows, CALLBACK_SOURCE, copied_id, address, stream)

    @STREAMED
    def test_the_operators_config_deployment_still_carries_perplexitys_cost(
            self, callback_open_proxy, metered_rows, stream):
        _assert_the_operators_deployment_still_carries_perplexitys_cost(
            callback_open_proxy, metered_rows, CALLBACK_SOURCE, OPERATOR_PERPLEXITY_ALIAS, stream)

    @STREAMED
    def test_a_deployment_the_operator_added_at_runtime_carries_perplexitys_cost(
            self, callback_open_proxy, metered_rows, stream):
        _add_operator_deployment_at_runtime(callback_open_proxy)

        _assert_the_operators_deployment_still_carries_perplexitys_cost(
            callback_open_proxy, metered_rows, CALLBACK_SOURCE, RUNTIME_PERPLEXITY_ALIAS, stream)


@pytest.mark.usefixtures("billed_passes")
class TestTheGuardrailStoresPerplexitysCostOncePerCall:
    def test_a_call_with_billed_passes_stores_perplexitys_cost_once(self, guardrail_proxy, metered_rows):
        stored = _stored_cost_of_one_call_with_passes(guardrail_proxy, metered_rows, GUARDRAIL_SOURCE)

        assert stored == pytest.approx(REPORTED_TOTAL)


@pytest.mark.usefixtures("billed_passes")
class TestTheCallbackStoresPerplexitysCostOncePerCall:
    def test_a_call_with_billed_passes_stores_perplexitys_cost_once(self, callback_proxy, metered_rows):
        stored = _stored_cost_of_one_call_with_passes(callback_proxy, metered_rows, CALLBACK_SOURCE)

        assert stored == pytest.approx(REPORTED_TOTAL)
