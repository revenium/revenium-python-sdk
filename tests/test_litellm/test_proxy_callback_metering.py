"""A proxy still on the deprecated callback records each proxied call once, with the caller's attribution (BACK-3990).

Resolving the callback string loads the client wrapper, which patches
``litellm.acompletion`` process-wide, and the proxy router calls that for every
request. Before BACK-3990 only the guardrail told the client wrapper to stand
aside, so a callback proxy sent two rows per call: the callback's (subscriber,
organization and product from the ``x-revenium-*`` headers) and the client
wrapper's (none of them). On ``/v1/messages`` streams the two did not even
share a transaction id.

The proxy here is a separate module from the guardrail's because both
configure the one process-wide LiteLLM proxy, and a module-scoped proxy fixture
stays configured until its module ends.
"""

import asyncio

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
yaml = pytest.importorskip("yaml")

import litellm  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

from revenium_middleware._core.fields import extract_agentic_job_fields, extract_common_metadata  # noqa: E402
from revenium_middleware.litellm.client import middleware as client_middleware  # noqa: E402
from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402
from revenium_middleware.litellm.proxy import middleware as proxy_middleware  # noqa: E402

from . import test_proxy_client_wrapper_metering as guardrail_proxy_tests  # noqa: E402
from .fake_openai_upstream import start_upstream  # noqa: E402
from .test_proxy_client_wrapper_metering import (  # noqa: E402
    CHAT_ALIAS,
    CHAT_TOKENS,
    CLIENT_WRAPPER_SOURCE,
    EMBEDDING_ALIAS,
    EMBEDDING_TOKENS,
    MESSAGES,
    STREAM_USAGE_SETTINGS,
    _callback_lists,
    _direct_completion,
    _readme_config,
)

metered_rows = guardrail_proxy_tests.metered_rows

CALLBACK_SOURCE = "PROXY"
CALLBACK_PATH = "revenium_middleware.litellm.proxy.middleware.proxy_handler_instance"
EARLIER_LOGGING_TIMEOUT_SECONDS = 10.0
SUBSCRIBER_EMAIL = "back-3990@example.com"
ORGANIZATION = "AcmeCorp"
PRODUCT = "Support"
ATTRIBUTION_HEADERS = {
    "x-revenium-subscriber-email": SUBSCRIBER_EMAIL,
    "x-revenium-organization-name": ORGANIZATION,
    "x-revenium-product-name": PRODUCT,
}
TRACE_ID = "trace-back-6255"
TASK_TYPE = "document-indexing"
AGENT = "indexer-agent"
SUBSCRIPTION_ID = "sub-back-6255"
AGENTIC_JOB = {
    "agenticJobId": "job-back-6255",
    "agenticJobName": "Nightly index",
    "agenticJobType": "batch",
    "agenticJobVersion": "3",
}
CALL_FIELD_HEADERS = {
    "x-revenium-trace-id": TRACE_ID,
    "x-revenium-task-type": TASK_TYPE,
    "x-revenium-agent": AGENT,
    "x-revenium-subscription-id": SUBSCRIPTION_ID,
    "x-revenium-agentic-job-id": AGENTIC_JOB["agenticJobId"],
    "x-revenium-agentic-job-name": AGENTIC_JOB["agenticJobName"],
    "x-revenium-agentic-job-type": AGENTIC_JOB["agenticJobType"],
    "x-revenium-agentic-job-version": AGENTIC_JOB["agenticJobVersion"],
}
ONE_CHAT_ROW_AND_ONE_EMBEDDING_ROW = sorted([CALLBACK_SOURCE, CLIENT_WRAPPER_SOURCE])


def _sources(rows):
    return sorted(row["middleware_source"] for row in rows)


CALL_FIELDS_WITHOUT_TRACE_HEADER = {
    header: value for header, value in CALL_FIELD_HEADERS.items() if header != "x-revenium-trace-id"
}
EXPECTED_CALL_FIELDS = {
    "trace_id": TRACE_ID,
    "task_type": TASK_TYPE,
    "agent": AGENT,
    "subscription_id": SUBSCRIPTION_ID,
    "extra_body": AGENTIC_JOB,
}


def _call_fields(row):
    return {field: row.get(field) for field in EXPECTED_CALL_FIELDS}


def _callback_config(upstream, extra_settings):
    config = _readme_config(upstream, extra_settings)
    del config["guardrails"]
    config["litellm_settings"] = {"callbacks": CALLBACK_PATH}
    return config


def _finish_logging_of_earlier_calls():
    """Run the success logging LiteLLM deferred for calls earlier tests made.

    LiteLLM queues each call's success logging and runs the queue on the next
    event loop, reading the callback lists only then. Left queued, the earlier
    calls would reach the callback this module lists and add rows to its tests.
    """
    asyncio.run(asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), EARLIER_LOGGING_TIMEOUT_SECONDS))


@pytest.fixture(scope="module", params=sorted(STREAM_USAGE_SETTINGS))
def callback_proxy(request, tmp_path_factory):
    """A LiteLLM proxy app loaded with the deprecated callback instead of the guardrail."""
    upstream = start_upstream()
    config_path = tmp_path_factory.mktemp("back_3990") / "config.yaml"
    config_path.write_text(yaml.safe_dump(_callback_config(upstream, STREAM_USAGE_SETTINGS[request.param])))
    callback_lists = {name: list(value) for name, value in _callback_lists().items()}
    previous_router = proxy_server.llm_router
    previous_handler = proxy_middleware._proxy_handler_instance
    proxy_middleware._proxy_handler_instance = None
    _metering_owner.reset_metering_owner()
    _finish_logging_of_earlier_calls()
    asyncio.run(proxy_server.initialize(config=str(config_path)))
    try:
        yield TestClient(proxy_server.app)
    finally:
        for name, value in _callback_lists().items():
            value[:] = callback_lists.get(name, [])
        proxy_server.llm_router = previous_router
        proxy_middleware._proxy_handler_instance = previous_handler
        upstream.shutdown()


def _post(proxy, path, body, headers=ATTRIBUTION_HEADERS):
    response = proxy.post(path, json=body, headers=headers)
    assert response.status_code == 200, response.text
    return response


CALLBACK_METERED_ROUTES = [
    pytest.param("/v1/chat/completions", {"model": CHAT_ALIAS, "messages": MESSAGES}, id="chat"),
    pytest.param(
        "/v1/chat/completions", {"model": CHAT_ALIAS, "messages": MESSAGES, "stream": True}, id="chat-streamed"
    ),
    pytest.param("/v1/completions", {"model": CHAT_ALIAS, "prompt": "hi", "stream": True}, id="completions-streamed"),
    pytest.param("/v1/messages", {"model": CHAT_ALIAS, "max_tokens": 16, "messages": MESSAGES}, id="messages"),
    pytest.param(
        "/v1/messages",
        {"model": CHAT_ALIAS, "max_tokens": 16, "messages": MESSAGES, "stream": True},
        id="messages-streamed",
    ),
]


class TestTheDeprecatedCallbackIsTheOnlyMeter:
    @pytest.mark.parametrize("path, body", CALLBACK_METERED_ROUTES)
    def test_one_row_and_it_carries_the_callers_attribution(self, callback_proxy, metered_rows, path, body):
        _post(callback_proxy, path, body)

        rows = metered_rows(CALLBACK_SOURCE)

        assert [row["middleware_source"] for row in rows] == [CALLBACK_SOURCE]
        row = rows[0]
        assert row["subscriber"]["email"] == SUBSCRIBER_EMAIL
        assert row["organization_name"] == ORGANIZATION
        assert row["product_name"] == PRODUCT
        assert (row["input_token_count"], row["output_token_count"]) == CHAT_TOKENS

    @pytest.mark.parametrize("path, body", CALLBACK_METERED_ROUTES)
    def test_the_row_says_whether_the_call_streamed(self, callback_proxy, metered_rows, path, body):
        _post(callback_proxy, path, body)

        rows = metered_rows(CALLBACK_SOURCE)

        assert rows[0]["is_streamed"] is body.get("stream", False)

    def test_an_embedding_is_recorded_once_with_the_callers_attribution(self, callback_proxy, metered_rows):
        """The callback has never metered embeddings, so the client wrapper keeps that row."""
        _post(callback_proxy, "/v1/embeddings", {"model": EMBEDDING_ALIAS, "input": ["hi"]})

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)

        assert len(rows) == 1
        row = rows[0]
        assert row["middleware_source"] == CLIENT_WRAPPER_SOURCE
        assert row["operation_type"] == "EMBED"
        assert row["subscriber"]["email"] == SUBSCRIBER_EMAIL
        assert row["organization_name"] == ORGANIZATION
        assert row["product_name"] == PRODUCT
        assert (row["input_token_count"], row["output_token_count"]) == EMBEDDING_TOKENS

    @pytest.mark.parametrize(
        "call_field_headers, expected_trace_id",
        [
            pytest.param(CALL_FIELD_HEADERS, TRACE_ID, id="trace-header"),
            pytest.param(
                {**CALL_FIELDS_WITHOUT_TRACE_HEADER, "x-claude-code-session-id": "session-1"}, "session-1",
                id="session-id-only",
            ),
        ],
    )
    def test_an_embedding_takes_the_call_fields_a_chat_row_takes_from_the_same_headers(
        self, callback_proxy, metered_rows, call_field_headers, expected_trace_id
    ):
        headers = {**ATTRIBUTION_HEADERS, **call_field_headers}
        _post(callback_proxy, "/v1/chat/completions", {"model": CHAT_ALIAS, "messages": MESSAGES}, headers)
        metered_rows(CALLBACK_SOURCE)
        _post(callback_proxy, "/v1/embeddings", {"model": EMBEDDING_ALIAS, "input": ["hi"]}, headers)

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)

        chat_rows = [row for row in rows if row["middleware_source"] == CALLBACK_SOURCE]
        embedding_rows = [row for row in rows if row["middleware_source"] == CLIENT_WRAPPER_SOURCE]
        assert (len(chat_rows), len(embedding_rows)) == (1, 1)
        assert embedding_rows[0]["operation_type"] == "EMBED"
        assert _call_fields(embedding_rows[0]) == {**EXPECTED_CALL_FIELDS, "trace_id": expected_trace_id}
        assert _call_fields(embedding_rows[0]) == _call_fields(chat_rows[0])

    def test_a_blank_trace_header_is_absent_on_the_embedding_row_and_kept_on_the_chat_row(
        self, callback_proxy, metered_rows
    ):
        headers = {**ATTRIBUTION_HEADERS, "x-revenium-trace-id": " ", "x-claude-code-session-id": "session-1"}
        _post(callback_proxy, "/v1/chat/completions", {"model": CHAT_ALIAS, "messages": MESSAGES}, headers)
        metered_rows(CALLBACK_SOURCE)
        _post(callback_proxy, "/v1/embeddings", {"model": EMBEDDING_ALIAS, "input": ["hi"]}, headers)

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)

        assert _sources(rows) == ONE_CHAT_ROW_AND_ONE_EMBEDDING_ROW
        trace_ids = {row["middleware_source"]: row["trace_id"] for row in rows}
        assert trace_ids == {CALLBACK_SOURCE: " ", CLIENT_WRAPPER_SOURCE: "session-1"}

    def test_an_embedding_keeps_the_callers_transaction_name_as_a_chat_row_does(
        self, callback_proxy, metered_rows
    ):
        headers = {**ATTRIBUTION_HEADERS, **CALL_FIELD_HEADERS, "x-revenium-transaction-name": "nightly-index"}
        _post(callback_proxy, "/v1/chat/completions", {"model": CHAT_ALIAS, "messages": MESSAGES}, headers)
        metered_rows(CALLBACK_SOURCE)
        _post(callback_proxy, "/v1/embeddings", {"model": EMBEDDING_ALIAS, "input": ["hi"]}, headers)

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)

        assert _sources(rows) == ONE_CHAT_ROW_AND_ONE_EMBEDDING_ROW
        transaction_names = {row["middleware_source"]: row["transaction_name"] for row in rows}
        assert transaction_names == {CALLBACK_SOURCE: "nightly-index", CLIENT_WRAPPER_SOURCE: "nightly-index"}

    def test_an_embedding_without_headers_is_still_recorded_once(self, callback_proxy, metered_rows):
        response = callback_proxy.post("/v1/embeddings", json={"model": EMBEDDING_ALIAS, "input": ["hi"]})
        assert response.status_code == 200, response.text

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)

        assert len(rows) == 1
        row = rows[0]
        assert row["middleware_source"] == CLIENT_WRAPPER_SOURCE
        assert row.get("subscriber") is None
        assert row.get("organization_name") is None
        assert row.get("product_name") is None
        assert _call_fields(row) == dict.fromkeys(EXPECTED_CALL_FIELDS)
        assert (row["input_token_count"], row["output_token_count"]) == EMBEDDING_TOKENS


class TestProxiedRequestAttribution:
    PROXIED_EMBEDDING = {"proxy_server_request": {"headers": ATTRIBUTION_HEADERS}, "metadata": {}}

    def test_a_gateway_without_the_callback_gets_no_attribution(self, monkeypatch):
        monkeypatch.setattr(_metering_owner, "callback_is_configured", lambda: False)

        assert client_middleware._proxied_request_attribution(dict(self.PROXIED_EMBEDDING)) is None

    def test_a_gateway_without_the_callback_gets_no_call_fields_either(self, monkeypatch):
        monkeypatch.setattr(_metering_owner, "callback_is_configured", lambda: False)
        embedding = {"proxy_server_request": {"headers": CALL_FIELD_HEADERS}, "metadata": {}}

        assert client_middleware._proxied_request_attribution(embedding) is None

    def test_a_gateway_with_the_callback_gets_the_callers_attribution(self, monkeypatch):
        monkeypatch.setattr(_metering_owner, "callback_is_configured", lambda: True)
        monkeypatch.setattr(_metering_owner, "a_guardrail_meters_request", lambda kwargs: False)

        attribution = client_middleware._proxied_request_attribution(dict(self.PROXIED_EMBEDDING))

        assert attribution["subscriber"]["email"] == SUBSCRIBER_EMAIL
        assert attribution["organization_name"] == ORGANIZATION
        assert attribution["product_name"] == PRODUCT

    def test_a_guardrail_that_meters_the_request_leaves_the_row_unattributed(self, monkeypatch):
        monkeypatch.setattr(_metering_owner, "callback_is_configured", lambda: True)
        monkeypatch.setattr(_metering_owner, "a_guardrail_meters_request", lambda kwargs: True)

        assert client_middleware._proxied_request_attribution(dict(self.PROXIED_EMBEDDING)) is None

    def test_a_direct_call_gets_no_attribution(self, monkeypatch):
        monkeypatch.setattr(_metering_owner, "callback_is_configured", lambda: True)

        assert client_middleware._proxied_request_attribution({"metadata": {}}) is None


PIN_ORGANIZATION_ENV ="REVENIUM_LITELLM_PIN_ORGANIZATION_TO_KEY_TEAM"


class TestRequestAttribution:
    def test_a_header_less_embedding_takes_the_key_team_as_its_organization(self):
        container = {
            "proxy_server_request": {"headers": {}},
            "metadata": {
                "user_api_key_team_alias": "Key Team",
                "user_api_key_user_email": "key-owner@example.com",
                "user_api_key_alias": "key-alias",
            },
        }

        attribution = proxy_middleware.request_attribution(container)

        assert attribution["organization_name"] == "Key Team"
        assert attribution["subscriber"]["email"] == "key-owner@example.com"
        assert attribution["subscriber"]["credential"] == {"name": "key-alias", "value": "key-alias"}
        assert "product_name" not in attribution

    @pytest.mark.parametrize("pinned, expected", [("1", "Key Team"), (None, "Header Org")])
    def test_a_pinned_key_team_beats_the_organization_header_on_an_embedding(
        self, monkeypatch, pinned, expected
    ):
        if pinned is None:
            monkeypatch.delenv(PIN_ORGANIZATION_ENV, raising=False)
        else:
            monkeypatch.setenv(PIN_ORGANIZATION_ENV, pinned)
        container = {
            "proxy_server_request": {"headers": {"x-revenium-organization-name": "Header Org"}},
            "metadata": {"user_api_key_team_alias": "Key Team"},
        }

        attribution = proxy_middleware.request_attribution(container)

        assert attribution["organization_name"] == expected

    def test_the_call_field_headers_become_the_usage_metadata_the_record_reads(self):
        container = {"proxy_server_request": {"headers": CALL_FIELD_HEADERS}, "metadata": {}}

        attribution = proxy_middleware.request_attribution(container)

        assert extract_common_metadata(attribution) == {
            "trace_id": TRACE_ID,
            "task_type": TASK_TYPE,
            "subscription_id": SUBSCRIPTION_ID,
            "agent": AGENT,
            "response_quality_score": None,
        }
        assert extract_agentic_job_fields(attribution) == AGENTIC_JOB

    @pytest.mark.parametrize(
        "headers, expected",
        [
            pytest.param({"x-claude-code-session-id": "session-1"}, "session-1", id="session-only"),
            pytest.param(
                {"x-claude-code-session-id": "session-1", "x-revenium-trace-id": TRACE_ID}, TRACE_ID,
                id="trace-header-wins",
            ),
            pytest.param(
                {"x-claude-code-session-id": "session-1", "x-revenium-trace-id": "  "}, "session-1",
                id="blank-trace-header-counts-as-absent",
            ),
        ],
    )
    def test_the_trace_id_falls_back_to_the_claude_code_session_id(self, headers, expected):
        container = {"proxy_server_request": {"headers": headers}, "metadata": {}}

        assert proxy_middleware.request_attribution(container)["trace_id"] == expected

    def test_blank_call_field_headers_count_as_absent(self):
        headers = {
            "x-revenium-trace-id": TRACE_ID,
            "x-revenium-task-type": " ", "x-revenium-subscription-id": " ", "x-revenium-agent": " ",
        }
        container = {"proxy_server_request": {"headers": headers}, "metadata": {}}

        assert proxy_middleware.request_attribution(container) == {"trace_id": TRACE_ID}

    def test_a_transaction_name_header_becomes_usage_metadata(self):
        headers = {"x-revenium-task-type": TASK_TYPE, "x-revenium-transaction-name": "nightly-index"}
        container = {"proxy_server_request": {"headers": headers}, "metadata": {}}

        assert proxy_middleware.request_attribution(container)["transaction_name"] == "nightly-index"

    def test_a_container_without_headers_or_metadata_gives_no_attribution(self):
        assert proxy_middleware.request_attribution({}) == {}
        assert proxy_middleware.request_attribution({"metadata": None}) == {}


class TestDirectCallsBesideTheCallbackProxy:
    """A background job in the callback proxy's process calls LiteLLM directly."""

    def test_the_client_wrapper_still_meters_it_once(self, callback_proxy, metered_rows):
        assert any(isinstance(callback, proxy_middleware.MiddlewareHandler) for callback in litellm.callbacks)

        _direct_completion()

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)
        assert [row["middleware_source"] for row in rows].count(CLIENT_WRAPPER_SOURCE) == 1
