"""Perplexity calls through the LiteLLM gateway carry the cost Perplexity reported.

Perplexity's ``total_cost`` includes a flat request fee and search fees that no
token count can rebuild, so a row priced from tokens alone is far too low. The
LiteLLM client already forwards Perplexity's own figure; these tests hold the
gateway's two meters, the guardrail and the deprecated callback, to the same.

Every call is a real request to an in-process LiteLLM proxy against a local
Perplexity-shaped upstream. The fixture's total is deliberately not the sum of
the token parts, nor any price LiteLLM would compute, so only forwarding
Perplexity's own figure passes.

The guardrail and the callback each configure the one process-wide proxy, so
each gets its own class with a class-scoped proxy that is torn down before the
next class starts.
"""

import asyncio
import socket

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
yaml = pytest.importorskip("yaml")

from fastapi.testclient import TestClient  # noqa: E402
from litellm.litellm_core_utils import core_helpers  # noqa: E402
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402
from revenium_middleware.litellm.proxy import middleware as proxy_middleware  # noqa: E402

from . import fake_perplexity_upstream  # noqa: E402
from . import test_proxy_client_wrapper_metering as guardrail_proxy_tests  # noqa: E402
from .test_proxy_client_wrapper_metering import _callback_lists  # noqa: E402

metered_rows = guardrail_proxy_tests.metered_rows

PERPLEXITY_ALIAS = "pplx-native"
OPENAI_ROUTE_ALIAS = "pplx-openai-route"
NOT_PERPLEXITY_ALIAS = "not-pplx"
OPENAI_ROUTE_ELSEWHERE_ALIAS = "openai-route-elsewhere"
UNREACHABLE_PERPLEXITY_ALIAS = "pplx-unreachable"
GPT_ELSEWHERE_ALIAS = "gpt-4o-elsewhere"
PERPLEXITY_ELSEWHERE_ALIAS = "pplx-elsewhere"
CLIENTSIDE_ADDRESS_ALIAS = "gpt-4o-caller-address"
CATCH_ALL_ALIAS = "*"

GUARDRAIL_SOURCE = "GUARDRAIL"
CALLBACK_SOURCE = "PROXY"
CALLBACK_PATH = "revenium_middleware.litellm.proxy.middleware.proxy_handler_instance"
EARLIER_LOGGING_TIMEOUT_SECONDS = 10.0

MESSAGES = [{"role": "user", "content": "Say ok"}]
REPORTED_TOTAL = fake_perplexity_upstream.COST["total_cost"]
COST_FIELDS = ("input_token_cost", "output_token_cost", "total_cost")
NO_COST = {field: None for field in COST_FIELDS}
HEADERS = {"x-revenium-subscriber-id": "sub-pplx-gateway"}

# LiteLLM 1.110.2 (measured; 1.105.7 does not) writes its own bill into a
# stream's usage.cost and sets the upstream's figure aside only when that was a
# bare number. Perplexity reports a breakdown, so the figure set aside is None,
# and a streamed row stays token-priced rather than carry LiteLLM's bill.
LITELLM_BILLS_STREAMS_ITSELF = hasattr(core_helpers, "UPSTREAM_USAGE_COST")


def _closed_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _deployment(alias, model, api_base):
    return {
        "model_name": alias,
        "litellm_params": {"model": model, "api_key": "pplx-fake", "api_base": api_base, "num_retries": 0},
    }


def _caller_address_deployment(upstream):
    """An operator lets callers supply their own ``api_base`` for this deployment."""
    deployment = _deployment(CLIENTSIDE_ADDRESS_ALIAS, "openai/gpt-4o", fake_perplexity_upstream.api_base(upstream, "/v1"))
    deployment["litellm_params"]["configurable_clientside_auth_params"] = ["api_base"]
    return deployment


def _model_list(upstream):
    return [
        _deployment(PERPLEXITY_ALIAS, "perplexity/sonar", fake_perplexity_upstream.api_base(upstream, "/perplexity")),
        _deployment(PERPLEXITY_ELSEWHERE_ALIAS, "perplexity/sonar", fake_perplexity_upstream.api_base(upstream)),
        _deployment(CATCH_ALL_ALIAS, "*", fake_perplexity_upstream.api_base(upstream, "/v1")),
        _caller_address_deployment(upstream),
        _deployment(OPENAI_ROUTE_ALIAS, "openai/sonar", fake_perplexity_upstream.api_base(upstream, "/perplexity")),
        # Served by the Perplexity-shaped upstream, so its answer does carry a
        # cost: only the provider and address decide, never the answer.
        _deployment(NOT_PERPLEXITY_ALIAS, "hosted_vllm/sonar", fake_perplexity_upstream.api_base(upstream)),
        _deployment(OPENAI_ROUTE_ELSEWHERE_ALIAS, "openai/sonar", fake_perplexity_upstream.api_base(upstream, "/v1")),
        _deployment(UNREACHABLE_PERPLEXITY_ALIAS, "perplexity/sonar", "http://127.0.0.1:{}".format(_closed_port())),
        _deployment(GPT_ELSEWHERE_ALIAS, "openai/gpt-4o", fake_perplexity_upstream.api_base(upstream, "/v1")),
    ]


def _guardrail_config(upstream):
    return {
        "model_list": _model_list(upstream),
        "guardrails": [
            {
                "guardrail_name": "revenium",
                "litellm_params": {
                    "guardrail": "revenium_middleware.litellm.proxy.guardrail.ReveniumGuardrail",
                    "mode": ["pre_call", "post_call"],
                    "default_on": True,
                },
            }
        ],
    }


def _callback_config(upstream):
    return {"model_list": _model_list(upstream), "litellm_settings": {"callbacks": CALLBACK_PATH}}


def _finish_logging_of_earlier_calls():
    """Run the success logging LiteLLM deferred for earlier calls, so they reach no callback listed here."""
    asyncio.run(asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), EARLIER_LOGGING_TIMEOUT_SECONDS))


def _serve(config, tmp_path_factory):
    upstream = fake_perplexity_upstream.start_upstream()
    config_path = tmp_path_factory.mktemp("pplx_gateway") / "config.yaml"
    config_path.write_text(yaml.safe_dump(config(upstream)))
    callback_lists = {name: list(value) for name, value in _callback_lists().items()}
    previous_router = proxy_server.llm_router
    previous_handler = proxy_middleware._proxy_handler_instance
    proxy_middleware._proxy_handler_instance = None
    _metering_owner.reset_metering_owner()
    _finish_logging_of_earlier_calls()
    asyncio.run(proxy_server.initialize(config=str(config_path)))
    try:
        client = TestClient(proxy_server.app)
        client.upstream = upstream
        yield client
    finally:
        for name, value in _callback_lists().items():
            value[:] = callback_lists.get(name, [])
        proxy_server.llm_router = previous_router
        proxy_middleware._proxy_handler_instance = previous_handler
        _metering_owner.reset_metering_owner()
        upstream.shutdown()
        upstream.server_close()


@pytest.fixture(scope="class")
def guardrail_proxy(tmp_path_factory):
    yield from _serve(_guardrail_config, tmp_path_factory)


@pytest.fixture(scope="class")
def callback_proxy(tmp_path_factory):
    yield from _serve(_callback_config, tmp_path_factory)


def _post(proxy, body):
    response = proxy.post("/v1/chat/completions", json=body, headers=HEADERS)
    assert response.status_code == 200, response.text
    return response


def _only_row(rows, source):
    assert [row["middleware_source"] for row in rows] == [source], rows
    return rows[0]


def _sent_cost(row):
    return {field: row.get(field) for field in COST_FIELDS}


def _assert_stored_at_perplexitys_reported_cost(row, body):
    assert row["provider"] == "LITELLM"
    if body.get("stream") and LITELLM_BILLS_STREAMS_ITSELF:
        assert _sent_cost(row) == NO_COST
        return
    assert row["total_cost"] == pytest.approx(REPORTED_TOTAL)


PERPLEXITY_CALLS = [
    pytest.param({"model": PERPLEXITY_ALIAS, "messages": MESSAGES}, id="chat"),
    pytest.param({"model": PERPLEXITY_ALIAS, "messages": MESSAGES, "stream": True}, id="chat-streamed"),
    pytest.param({"model": OPENAI_ROUTE_ALIAS, "messages": MESSAGES}, id="openai-route"),
    pytest.param({"model": OPENAI_ROUTE_ALIAS, "messages": MESSAGES, "stream": True}, id="openai-route-streamed"),
]

NOT_PERPLEXITY_CALLS = [
    pytest.param({"model": NOT_PERPLEXITY_ALIAS, "messages": MESSAGES}, id="chat"),
    pytest.param({"model": NOT_PERPLEXITY_ALIAS, "messages": MESSAGES, "stream": True}, id="chat-streamed"),
    pytest.param({"model": OPENAI_ROUTE_ELSEWHERE_ALIAS, "messages": MESSAGES}, id="openai-route-elsewhere"),
    pytest.param({"model": PERPLEXITY_ELSEWHERE_ALIAS, "messages": MESSAGES}, id="perplexity-elsewhere"),
    pytest.param({"model": PERPLEXITY_ELSEWHERE_ALIAS, "messages": MESSAGES, "stream": True},
                 id="perplexity-elsewhere-streamed"),
    # The catch-all deployment serves any model name a caller picks, a Perplexity one included.
    pytest.param({"model": "perplexity/sonar", "messages": MESSAGES}, id="catch-all-elsewhere"),
    pytest.param({"model": "perplexity/sonar", "messages": MESSAGES, "stream": True}, id="catch-all-elsewhere-streamed"),
]


def _at_the_callers_perplexity_named_address(proxy, stream):
    return {"model": CLIENTSIDE_ADDRESS_ALIAS, "messages": MESSAGES, "stream": stream,
            "api_base": fake_perplexity_upstream.api_base(proxy.upstream, "/perplexity")}


# A caller names Perplexity in its request metadata, including where the hooks
# read hidden params from. LiteLLM refuses an ``api_base`` at the top level of
# the body or of the metadata, so one nested deeper is the furthest it gets.
CALLER_PLANTED_PERPLEXITY = {
    "metadata": {
        "custom_llm_provider": "perplexity",
        "hidden_params": {"custom_llm_provider": "perplexity", "api_base": "https://api.perplexity.ai"},
    },
}


# LiteLLM honours a caller's top-level ``custom_llm_provider`` and calls the
# deployment through its Perplexity provider, so only the deployment the
# operator configured may decide. The planted ``deployment`` is the key the
# router records that deployment under, planted both where the router
# overwrites it and in a body ``litellm_params`` the router never touches.
PLANTED_DEPLOYMENT = {"deployment": "perplexity/sonar"}
CALLER_SWITCHED_PROVIDER = {
    "custom_llm_provider": "perplexity",
    "metadata": PLANTED_DEPLOYMENT,
    "litellm_params": {"metadata": PLANTED_DEPLOYMENT},
}

CALLER_SWITCHED_CALLS = [
    pytest.param({"model": alias, "messages": MESSAGES, "stream": stream, **CALLER_SWITCHED_PROVIDER},
                 id="{}{}".format(alias, "-streamed" if stream else ""))
    for alias in (NOT_PERPLEXITY_ALIAS, OPENAI_ROUTE_ELSEWHERE_ALIAS, GPT_ELSEWHERE_ALIAS)
    for stream in (False, True)
]


@pytest.fixture
def final_chunk_without_cost(monkeypatch):
    """Perplexity's last chunk arrives without its charge; the interim chunks still carry the zero skeleton."""
    monkeypatch.setattr(fake_perplexity_upstream, "USAGE", dict(fake_perplexity_upstream.TOKENS))


def _a_failed_perplexity_call(proxy, metered_rows, source):
    response = proxy.post(
        "/v1/chat/completions", json={"model": UNREACHABLE_PERPLEXITY_ALIAS, "messages": MESSAGES}, headers=HEADERS
    )
    assert response.status_code >= 400, response.text
    return _only_row(metered_rows(source), source)


class TestTheGuardrail:
    @pytest.mark.parametrize("body", PERPLEXITY_CALLS)
    def test_a_perplexity_call_through_the_guardrail_is_stored_at_perplexitys_reported_cost(
            self, guardrail_proxy, metered_rows, body):
        _post(guardrail_proxy, body)

        row = _only_row(metered_rows(GUARDRAIL_SOURCE), GUARDRAIL_SOURCE)

        _assert_stored_at_perplexitys_reported_cost(row, body)

    @pytest.mark.parametrize("body", NOT_PERPLEXITY_CALLS)
    def test_a_non_perplexity_proxied_call_still_sends_no_cost(self, guardrail_proxy, metered_rows, body):
        _post(guardrail_proxy, body)

        row = _only_row(metered_rows(GUARDRAIL_SOURCE), GUARDRAIL_SOURCE)

        assert _sent_cost(row) == NO_COST

    def test_a_failed_perplexity_call_keeps_token_pricing(self, guardrail_proxy, metered_rows):
        row = _a_failed_perplexity_call(guardrail_proxy, metered_rows, GUARDRAIL_SOURCE)

        assert row["stop_reason"] == "ERROR"
        assert _sent_cost(row) == NO_COST

    def test_a_caller_naming_perplexity_in_its_request_does_not_switch_pricing(
            self, guardrail_proxy, metered_rows):
        _post(guardrail_proxy, {"model": OPENAI_ROUTE_ELSEWHERE_ALIAS, "messages": MESSAGES, **CALLER_PLANTED_PERPLEXITY})

        row = _only_row(metered_rows(GUARDRAIL_SOURCE), GUARDRAIL_SOURCE)

        assert _sent_cost(row) == NO_COST

    @pytest.mark.parametrize("body", CALLER_SWITCHED_CALLS)
    def test_a_caller_switching_the_provider_does_not_switch_pricing(self, guardrail_proxy, metered_rows, body):
        _post(guardrail_proxy, body)

        row = _only_row(metered_rows(GUARDRAIL_SOURCE), GUARDRAIL_SOURCE)

        assert _sent_cost(row) == NO_COST

    @pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat-streamed"])
    def test_a_call_at_an_address_the_caller_supplied_sends_no_cost(self, guardrail_proxy, metered_rows, stream):
        _post(guardrail_proxy, _at_the_callers_perplexity_named_address(guardrail_proxy, stream))

        row = _only_row(metered_rows(GUARDRAIL_SOURCE), GUARDRAIL_SOURCE)

        assert _sent_cost(row) == NO_COST

    def test_a_stream_whose_last_chunk_lost_perplexitys_cost_is_not_stored_at_zero(
            self, guardrail_proxy, metered_rows, final_chunk_without_cost):
        _post(guardrail_proxy, {"model": PERPLEXITY_ALIAS, "messages": MESSAGES, "stream": True})

        row = _only_row(metered_rows(GUARDRAIL_SOURCE), GUARDRAIL_SOURCE)

        assert _sent_cost(row) == NO_COST


class TestTheDeprecatedCallback:
    @pytest.mark.parametrize("body", PERPLEXITY_CALLS)
    def test_a_perplexity_call_through_the_callback_is_stored_at_perplexitys_reported_cost(
            self, callback_proxy, metered_rows, body):
        _post(callback_proxy, body)

        row = _only_row(metered_rows(CALLBACK_SOURCE), CALLBACK_SOURCE)

        _assert_stored_at_perplexitys_reported_cost(row, body)

    @pytest.mark.parametrize("body", NOT_PERPLEXITY_CALLS)
    def test_a_non_perplexity_proxied_call_still_sends_no_cost(self, callback_proxy, metered_rows, body):
        _post(callback_proxy, body)

        row = _only_row(metered_rows(CALLBACK_SOURCE), CALLBACK_SOURCE)

        assert _sent_cost(row) == NO_COST

    def test_a_failed_perplexity_call_keeps_token_pricing(self, callback_proxy, metered_rows):
        row = _a_failed_perplexity_call(callback_proxy, metered_rows, CALLBACK_SOURCE)

        assert row["stop_reason"] == "ERROR"
        assert _sent_cost(row) == NO_COST

    def test_a_caller_naming_perplexity_in_its_request_does_not_switch_pricing(
            self, callback_proxy, metered_rows):
        _post(callback_proxy, {"model": OPENAI_ROUTE_ELSEWHERE_ALIAS, "messages": MESSAGES, **CALLER_PLANTED_PERPLEXITY})

        row = _only_row(metered_rows(CALLBACK_SOURCE), CALLBACK_SOURCE)

        assert _sent_cost(row) == NO_COST

    @pytest.mark.parametrize("body", CALLER_SWITCHED_CALLS)
    def test_a_caller_switching_the_provider_does_not_switch_pricing(self, callback_proxy, metered_rows, body):
        _post(callback_proxy, body)

        row = _only_row(metered_rows(CALLBACK_SOURCE), CALLBACK_SOURCE)

        assert _sent_cost(row) == NO_COST

    @pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat-streamed"])
    def test_a_call_at_an_address_the_caller_supplied_sends_no_cost(self, callback_proxy, metered_rows, stream):
        _post(callback_proxy, _at_the_callers_perplexity_named_address(callback_proxy, stream))

        row = _only_row(metered_rows(CALLBACK_SOURCE), CALLBACK_SOURCE)

        assert _sent_cost(row) == NO_COST

    def test_a_stream_whose_last_chunk_lost_perplexitys_cost_is_not_stored_at_zero(
            self, callback_proxy, metered_rows, final_chunk_without_cost):
        _post(callback_proxy, {"model": PERPLEXITY_ALIAS, "messages": MESSAGES, "stream": True})

        row = _only_row(metered_rows(CALLBACK_SOURCE), CALLBACK_SOURCE)

        assert _sent_cost(row) == NO_COST
