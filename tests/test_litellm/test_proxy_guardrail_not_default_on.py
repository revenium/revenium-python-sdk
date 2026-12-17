"""A proxied call is recorded once whether or not the Revenium guardrail is ``default_on`` (BACK-6256, BACK-6314).

A guardrail configured without ``default_on`` runs only on a request that names
it, so it never registers as the process's metering owner. Before these tickets
the client wrapper, finding no owner, metered such a request itself while the
guardrail's post-call hooks recorded it too: one GUARDRAIL row and one PYTHON
row, carrying the same token counts, for every embedding, text completion, chat
call and failure. The client wrapper now stands aside for any configured
Revenium guardrail that records the request, so the row kept is the guardrail's,
which carries the caller's attribution. Where that guardrail records no failure
(no Revenium ``pre_call`` hook ran on the request), the client wrapper still
records it.

Each gateway below is a real LiteLLM proxy app in-process against a local
OpenAI-compatible upstream, and rows are counted at the metering client. The
proxy here is a separate module from the others because the proxy fixtures are
module-scoped and configure the one process-wide LiteLLM proxy.
"""

import asyncio

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
yaml = pytest.importorskip("yaml")

from fastapi.testclient import TestClient  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402

from .fake_openai_upstream import DROPPED_STREAM_MODEL, REFUSED_MODEL, start_upstream  # noqa: E402
from .test_proxy_callback_metering import (  # noqa: E402
    ATTRIBUTION_HEADERS,
    ORGANIZATION,
    PRODUCT,
    SUBSCRIBER_EMAIL,
    _finish_logging_of_earlier_calls,
)
from .test_proxy_client_wrapper_metering import (  # noqa: E402
    CHAT_ALIAS,
    CLIENT_WRAPPER_SOURCE,
    DROPPED_STREAM_ALIAS,
    EMBEDDING_ALIAS,
    GUARDRAIL_SOURCE,
    MESSAGES,
    PLAIN_ANSWER_ALIAS,
    REFUSED_TEXT_ALIAS,
    RESPONSES_BRIDGE_ALIAS,
    TEXT_OPENAI_ALIAS,
    _callback_lists,
    _deployment,
    _readme_config,
    metered_rows,
)

__all__ = ["metered_rows"]

REFUSED_EMBEDDING_ALIAS = "back-6256-refused-embedding"
REFUSED_OPENAI_ALIAS = "back-4338-refused-openai"
DROPPED_OPENAI_STREAM_ALIAS = "back-4338-dropped-openai-stream"

NOT_DEFAULT_ON = "not-default-on"
DEFAULT_ON = "default-on"
NO_GUARDRAIL = "no-guardrail"
POST_CALL_ONLY = "not-default-on-post-call-only"
PER_TAG_MODE = "not-default-on-per-tag-mode"
DEFAULT_ON_PER_TAG_MODE = "default-on-per-tag-mode"
DEFAULT_ON_PRE_CALL_ONLY = "default-on-pre-call-only"
BESIDE_A_DEFAULT_ON_ONE = "not-default-on-beside-a-default-on-one"

PRE_CALL_ONLY_TAG = "pre-call-only"
POST_CALL_ONLY_TAG = "post-call-only"
SECOND_GUARDRAIL = "revenium-opt-in"

BOTH_HOOKS = ["pre_call", "post_call"]
MODE_BY_TAG = {"tags": {PRE_CALL_ONLY_TAG: "pre_call", POST_CALL_ONLY_TAG: "post_call"}, "default": BOTH_HOOKS}


def _revenium_guardrail(name, mode, default_on):
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "revenium_middleware.litellm.proxy.guardrail.ReveniumGuardrail",
            "mode": mode,
            "default_on": default_on,
        },
    }


GUARDRAILS_BY_GATEWAY = {
    NOT_DEFAULT_ON: [_revenium_guardrail("revenium", BOTH_HOOKS, False)],
    DEFAULT_ON: [_revenium_guardrail("revenium", BOTH_HOOKS, True)],
    NO_GUARDRAIL: [],
    POST_CALL_ONLY: [_revenium_guardrail("revenium", ["post_call"], False)],
    PER_TAG_MODE: [_revenium_guardrail("revenium", MODE_BY_TAG, False)],
    DEFAULT_ON_PER_TAG_MODE: [_revenium_guardrail("revenium", MODE_BY_TAG, True)],
    DEFAULT_ON_PRE_CALL_ONLY: [_revenium_guardrail("revenium", ["pre_call"], True)],
    BESIDE_A_DEFAULT_ON_ONE: [
        _revenium_guardrail("revenium", BOTH_HOOKS, True),
        _revenium_guardrail(SECOND_GUARDRAIL, BOTH_HOOKS, False),
    ],
}


def _gateway_config(upstream, gateway):
    config = _readme_config(upstream, {})
    config["model_list"] += [
        _deployment(REFUSED_EMBEDDING_ALIAS, "hosted_vllm/" + REFUSED_MODEL, upstream),
        _deployment(REFUSED_OPENAI_ALIAS, "openai/" + REFUSED_MODEL, upstream),
        _deployment(DROPPED_OPENAI_STREAM_ALIAS, "openai/" + DROPPED_STREAM_MODEL, upstream),
    ]
    config["guardrails"] = GUARDRAILS_BY_GATEWAY[gateway]
    if not config["guardrails"]:
        del config["guardrails"]
    return config


@pytest.fixture(scope="module", params=list(GUARDRAILS_BY_GATEWAY))
def gateway(request, tmp_path_factory):
    """A LiteLLM proxy with the Revenium guardrails ``GUARDRAILS_BY_GATEWAY`` names.

    The proxy runs as a premium one, the only kind LiteLLM lets route a
    guardrail's hooks by request tag.
    """
    upstream = start_upstream()
    config_path = tmp_path_factory.mktemp("guardrail_not_default_on") / "config.yaml"
    config_path.write_text(yaml.safe_dump(_gateway_config(upstream, request.param)))
    callback_lists = {name: list(value) for name, value in _callback_lists().items()}
    previous_router = proxy_server.llm_router
    previous_premium_user = proxy_server.premium_user
    proxy_server.premium_user = True
    _metering_owner.reset_metering_owner()
    asyncio.run(proxy_server.initialize(config=str(config_path)))
    try:
        yield request.param, TestClient(proxy_server.app)
    finally:
        for name, value in _callback_lists().items():
            value[:] = callback_lists.get(name, [])
        proxy_server.llm_router = previous_router
        proxy_server.premium_user = previous_premium_user
        _metering_owner.reset_metering_owner()
        upstream.shutdown()


@pytest.fixture(autouse=True)
def no_rows_left_from_earlier_calls():
    _finish_logging_of_earlier_calls()


CALLS = {
    "embedding": ("/v1/embeddings", {"model": EMBEDDING_ALIAS, "input": ["hi"]}, 200),
    "embedding-failed": ("/v1/embeddings", {"model": REFUSED_EMBEDDING_ALIAS, "input": ["hi"]}, 400),
    "text": ("/v1/completions", {"model": TEXT_OPENAI_ALIAS, "prompt": "hi"}, 200),
    "text-failed": ("/v1/completions", {"model": REFUSED_TEXT_ALIAS, "prompt": "hi"}, 400),
    "text-failed-streamed": ("/v1/completions", {"model": REFUSED_TEXT_ALIAS, "prompt": "hi", "stream": True}, 400),
    "text-stream-asked-plain-answer": ("/v1/completions", {"model": PLAIN_ANSWER_ALIAS, "prompt": "hi", "stream": 1}, 200),
    "text-streamed": ("/v1/completions", {"model": TEXT_OPENAI_ALIAS, "prompt": "hi", "stream": True}, 200),
    "chat": ("/v1/chat/completions", {"model": CHAT_ALIAS, "messages": MESSAGES}, 200),
    "chat-streamed": ("/v1/chat/completions", {"model": CHAT_ALIAS, "messages": MESSAGES, "stream": True}, 200),
    "chat-failed": ("/v1/chat/completions", {"model": REFUSED_TEXT_ALIAS, "messages": MESSAGES}, 400),
    "messages": ("/v1/messages", {"model": CHAT_ALIAS, "max_tokens": 16, "messages": MESSAGES}, 200),
    "messages-streamed": (
        "/v1/messages", {"model": CHAT_ALIAS, "max_tokens": 16, "messages": MESSAGES, "stream": True}, 200
    ),
    "responses-streamed-bridge": ("/v1/responses", {"model": RESPONSES_BRIDGE_ALIAS, "input": "hi", "stream": True}, 200),
    "chat-dropped-stream": (
        "/v1/chat/completions", {"model": DROPPED_STREAM_ALIAS, "messages": MESSAGES, "stream": True}, 200
    ),
    "chat-failed-openai": ("/v1/chat/completions", {"model": REFUSED_OPENAI_ALIAS, "messages": MESSAGES}, 400),
    "chat-dropped-stream-openai": (
        "/v1/chat/completions", {"model": DROPPED_OPENAI_STREAM_ALIAS, "messages": MESSAGES, "stream": True}, 200
    ),
}

EMBEDDING_TOKENS = (2, 0)
CHAT_TOKENS = (7, 3)
PLAIN_ANSWER_TOKENS = (10, 20)
NO_TOKENS = (0, 0)


def _row(source, tokens, stop_reason="END", streamed=False):
    return (source, *tokens, stop_reason, streamed)


def _guardrail(*args, **kwargs):
    return _row(GUARDRAIL_SOURCE, *args, **kwargs)


def _client_wrapper(*args, **kwargs):
    return _row(CLIENT_WRAPPER_SOURCE, *args, **kwargs)


ONE_ROW_FROM_THE_NAMED_GUARDRAIL = {
    "embedding": _guardrail(EMBEDDING_TOKENS),
    "embedding-failed": _guardrail(NO_TOKENS, "ERROR"),
    "text": _guardrail(CHAT_TOKENS),
    "text-failed": _guardrail(NO_TOKENS, "ERROR"),
    "text-failed-streamed": _guardrail(NO_TOKENS, "ERROR", streamed=True),
    "text-stream-asked-plain-answer": _guardrail(PLAIN_ANSWER_TOKENS),
    "chat": _guardrail(CHAT_TOKENS),
    "chat-streamed": _guardrail(CHAT_TOKENS, streamed=True),
    "chat-failed": _guardrail(NO_TOKENS, "ERROR"),
    "messages": _guardrail(CHAT_TOKENS),
    "messages-streamed": _guardrail(CHAT_TOKENS, streamed=True),
}

STREAMS_ONLY_THE_CLIENT_WRAPPER_RECORDS = {
    "text-streamed": _client_wrapper(CHAT_TOKENS, streamed=True),
    "responses-streamed-bridge": _client_wrapper(CHAT_TOKENS, streamed=True),
}

ROWS_FOR_EMBEDDINGS_AND_TEXT_COMPLETIONS = {
    (NOT_DEFAULT_ON, "named"): {
        "embedding": _guardrail(EMBEDDING_TOKENS),
        "embedding-failed": _guardrail(NO_TOKENS, "ERROR"),
        "text": _guardrail(CHAT_TOKENS),
        "text-failed": _guardrail(NO_TOKENS, "ERROR"),
    },
    (NOT_DEFAULT_ON, "not-named"): {
        "embedding": _client_wrapper(EMBEDDING_TOKENS),
        "text": _client_wrapper(CHAT_TOKENS),
        "text-failed": _client_wrapper(NO_TOKENS, "ERROR"),
    },
    (DEFAULT_ON, "named"): {
        "embedding": _guardrail(EMBEDDING_TOKENS),
        "embedding-failed": _guardrail(NO_TOKENS, "ERROR"),
        "text": _guardrail(CHAT_TOKENS),
        "text-failed": _guardrail(NO_TOKENS, "ERROR"),
    },
    (DEFAULT_ON, "not-named"): {
        "embedding": _guardrail(EMBEDDING_TOKENS),
        "embedding-failed": _guardrail(NO_TOKENS, "ERROR"),
        "text": _guardrail(CHAT_TOKENS),
        "text-failed": _guardrail(NO_TOKENS, "ERROR"),
    },
    (NO_GUARDRAIL, "not-named"): {
        "embedding": _client_wrapper(EMBEDDING_TOKENS),
        "text": _client_wrapper(CHAT_TOKENS),
        "text-failed": _client_wrapper(NO_TOKENS, "ERROR"),
    },
}


def _send(proxy, call, names_the_guardrail, **request_fields):
    path, body, status = CALLS[call]
    if names_the_guardrail:
        body = {**body, "guardrails": ["revenium"]}
    response = proxy.post(path, json={**body, **request_fields}, headers=ATTRIBUTION_HEADERS)
    assert response.status_code == status, response.text


def _outcomes(rows):
    return [
        (row["middleware_source"], row["input_token_count"], row["output_token_count"], row["stop_reason"],
         row["is_streamed"])
        for row in rows
    ]


def _recorded(proxy, metered_rows, call, names_the_guardrail, expected_row):
    _send(proxy, call, names_the_guardrail)
    return _outcomes(metered_rows(expected_row[0]))


def _only_on(gateway, wanted):
    name, proxy = gateway
    if name != wanted:
        pytest.skip(f"pinned on the {wanted} gateway")
    return proxy


class TestEmbeddingsAndTextCompletionsAreRecordedOnce:
    @pytest.mark.parametrize("names_the_guardrail", [True, False], ids=["named", "not-named"])
    @pytest.mark.parametrize("call", ["embedding", "embedding-failed", "text", "text-failed"])
    def test_one_row_per_call(self, gateway, metered_rows, call, names_the_guardrail):
        name, proxy = gateway
        expected = ROWS_FOR_EMBEDDINGS_AND_TEXT_COMPLETIONS.get(
            (name, "named" if names_the_guardrail else "not-named"), {}
        ).get(call)
        if expected is None:
            pytest.skip("no row is pinned for this gateway and call")

        assert _recorded(proxy, metered_rows, call, names_the_guardrail, expected) == [expected]


class TestEveryCallTheNamedGuardrailRecordsIsRecordedOnce:
    @pytest.mark.parametrize("call", sorted(ONE_ROW_FROM_THE_NAMED_GUARDRAIL))
    def test_one_row_and_it_is_the_guardrails(self, gateway, metered_rows, call):
        proxy = _only_on(gateway, NOT_DEFAULT_ON)
        expected = ONE_ROW_FROM_THE_NAMED_GUARDRAIL[call]

        assert _recorded(proxy, metered_rows, call, True, expected) == [expected]

    @pytest.mark.parametrize("call", sorted(STREAMS_ONLY_THE_CLIENT_WRAPPER_RECORDS))
    def test_a_stream_the_guardrail_does_not_record_keeps_the_client_wrapper_row(self, gateway, metered_rows, call):
        proxy = _only_on(gateway, NOT_DEFAULT_ON)
        expected = STREAMS_ONLY_THE_CLIENT_WRAPPER_RECORDS[call]

        assert _recorded(proxy, metered_rows, call, True, expected) == [expected]

    @pytest.mark.parametrize("call", ["embedding", "text", "text-failed"])
    def test_the_row_kept_carries_the_callers_attribution(self, gateway, metered_rows, call):
        proxy = _only_on(gateway, NOT_DEFAULT_ON)
        _send(proxy, call, True)

        rows = metered_rows(GUARDRAIL_SOURCE)

        assert [
            (row["subscriber"]["email"], row["organization_name"], row["product_name"]) for row in rows
        ] == [(SUBSCRIBER_EMAIL, ORGANIZATION, PRODUCT)]


def _sources_and_stop_reasons(rows):
    return [(row["middleware_source"], row["stop_reason"], row["is_streamed"]) for row in rows]


class TestAGuardrailWithoutPreCallInItsMode:
    """Its failure hook records only a request a Revenium ``pre_call`` hook stamped.

    So the client wrapper keeps the failure of a completion, before the answer
    and mid-stream. It records no failed embedding on any gateway, so that one
    stays unrecorded whether or not the request names the guardrail.
    """

    @pytest.mark.parametrize("call", ["chat", "text"])
    def test_a_success_is_the_guardrails_row(self, gateway, metered_rows, call):
        proxy = _only_on(gateway, POST_CALL_ONLY)
        expected = _guardrail(CHAT_TOKENS)

        assert _recorded(proxy, metered_rows, call, True, expected) == [expected]

    @pytest.mark.parametrize("call", ["chat-streamed", "messages-streamed"])
    def test_a_stream_that_completes_is_the_guardrails_row(self, gateway, metered_rows, call):
        proxy = _only_on(gateway, POST_CALL_ONLY)
        expected = _guardrail(CHAT_TOKENS, streamed=True)

        assert _recorded(proxy, metered_rows, call, True, expected) == [expected]

    @pytest.mark.parametrize("call", ["chat-failed", "text-failed"])
    def test_a_failure_is_the_client_wrappers_row(self, gateway, metered_rows, call):
        proxy = _only_on(gateway, POST_CALL_ONLY)
        expected = _client_wrapper(NO_TOKENS, "ERROR")

        assert _recorded(proxy, metered_rows, call, True, expected) == [expected]

    def test_a_stream_the_provider_drops_is_the_client_wrappers_error_row(self, gateway, metered_rows):
        proxy = _only_on(gateway, POST_CALL_ONLY)
        _send(proxy, "chat-dropped-stream", True)

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)

        assert _sources_and_stop_reasons(rows) == [(CLIENT_WRAPPER_SOURCE, "ERROR", True)]

    @pytest.mark.parametrize("names_the_guardrail", [True, False], ids=["named", "not-named"])
    def test_a_failed_embedding_sends_no_row_named_or_not(self, gateway, metered_rows, names_the_guardrail):
        proxy = _only_on(gateway, POST_CALL_ONLY)
        _send(proxy, "embedding-failed", names_the_guardrail)

        assert metered_rows(CLIENT_WRAPPER_SOURCE) == []


class TestAGuardrailWhoseModeIsPerTag:
    """LiteLLM resolves a per-tag mode per request, and the client wrapper asks the same question of the same request."""

    @pytest.mark.parametrize(
        "tags, call, expected",
        [
            pytest.param([PRE_CALL_ONLY_TAG], "chat", _client_wrapper(CHAT_TOKENS), id="pre-call-only-tag-chat"),
            pytest.param([PRE_CALL_ONLY_TAG], "text", _client_wrapper(CHAT_TOKENS), id="pre-call-only-tag-text"),
            pytest.param([PRE_CALL_ONLY_TAG], "chat-failed", _guardrail(NO_TOKENS, "ERROR"),
                         id="pre-call-only-tag-chat-failed"),
            pytest.param([POST_CALL_ONLY_TAG], "chat", _guardrail(CHAT_TOKENS), id="post-call-only-tag-chat"),
            pytest.param([POST_CALL_ONLY_TAG], "chat-streamed", _guardrail(CHAT_TOKENS, streamed=True),
                         id="post-call-only-tag-chat-streamed"),
            pytest.param([POST_CALL_ONLY_TAG], "chat-failed", _client_wrapper(NO_TOKENS, "ERROR"),
                         id="post-call-only-tag-chat-failed"),
            pytest.param([], "chat", _guardrail(CHAT_TOKENS), id="untagged-chat"),
            pytest.param([], "chat-failed", _guardrail(NO_TOKENS, "ERROR"), id="untagged-chat-failed"),
        ],
    )
    def test_one_row_per_named_request(self, gateway, metered_rows, tags, call, expected):
        proxy = _only_on(gateway, PER_TAG_MODE)
        _send(proxy, call, True, tags=tags)

        assert _outcomes(metered_rows(expected[0])) == [expected]

    @pytest.mark.parametrize(
        "tags, call, expected",
        [
            pytest.param([PRE_CALL_ONLY_TAG], "chat", _client_wrapper(CHAT_TOKENS), id="pre-call-only-tag-chat"),
            pytest.param([POST_CALL_ONLY_TAG], "chat", _guardrail(CHAT_TOKENS), id="post-call-only-tag-chat"),
            pytest.param([POST_CALL_ONLY_TAG], "chat-failed", _client_wrapper(NO_TOKENS, "ERROR"),
                         id="post-call-only-tag-chat-failed"),
            pytest.param([], "chat", _guardrail(CHAT_TOKENS), id="untagged-chat"),
            pytest.param([], "chat-failed", _guardrail(NO_TOKENS, "ERROR"), id="untagged-chat-failed"),
        ],
    )
    def test_one_row_per_request_a_default_on_guardrail_runs_on_unnamed(self, gateway, metered_rows, tags, call,
                                                                        expected):
        proxy = _only_on(gateway, DEFAULT_ON_PER_TAG_MODE)
        _send(proxy, call, False, tags=tags)

        assert _outcomes(metered_rows(expected[0])) == [expected]


class TestADefaultOnGuardrailWithoutPostCallInItsMode:
    """It never owns metering, so the client wrapper records each success and the guardrail each failure."""

    @pytest.mark.parametrize(
        "call, expected",
        [
            pytest.param("chat", _client_wrapper(CHAT_TOKENS), id="chat"),
            pytest.param("chat-failed", _guardrail(NO_TOKENS, "ERROR"), id="chat-failed"),
            pytest.param("text-failed", _guardrail(NO_TOKENS, "ERROR"), id="text-failed"),
        ],
    )
    def test_one_row_per_request(self, gateway, metered_rows, call, expected):
        proxy = _only_on(gateway, DEFAULT_ON_PRE_CALL_ONLY)
        _send(proxy, call, False)

        assert _outcomes(metered_rows(expected[0])) == [expected]


class TestASecondGuardrailBesideADefaultOnOne:
    """Each Revenium guardrail records the requests it runs on, so two of them record a request twice.

    The README says to run one. The client wrapper is not involved: the
    ``default_on`` guardrail owns metering, and both rows are GUARDRAIL rows.
    """

    def test_a_request_naming_the_second_guardrail_is_recorded_by_both(self, gateway, metered_rows):
        proxy = _only_on(gateway, BESIDE_A_DEFAULT_ON_ONE)
        _send(proxy, "chat", False, guardrails=[SECOND_GUARDRAIL])

        rows = metered_rows(GUARDRAIL_SOURCE, expected_count=2)

        assert _outcomes(rows) == [_guardrail(CHAT_TOKENS)] * 2

    def test_a_request_not_naming_it_is_recorded_once(self, gateway, metered_rows):
        proxy = _only_on(gateway, BESIDE_A_DEFAULT_ON_ONE)
        _send(proxy, "chat", False)

        assert _outcomes(metered_rows(GUARDRAIL_SOURCE)) == [_guardrail(CHAT_TOKENS)]

    def test_any_failure_is_recorded_by_both_because_the_second_trusts_the_first_ones_pre_call_stamp(
        self, gateway, metered_rows
    ):
        proxy = _only_on(gateway, BESIDE_A_DEFAULT_ON_ONE)
        _send(proxy, "chat-failed", False)

        rows = metered_rows(GUARDRAIL_SOURCE, expected_count=2)

        assert _outcomes(rows) == [_guardrail(NO_TOKENS, "ERROR")] * 2


def _attributions(rows):
    return [(row["middleware_source"], row["stop_reason"], row["provider"], row.get("model_host")) for row in rows]


class TestEveryRowNamesTheProviderThatServedIt:
    """BACK-4338: the guardrail's rows and the client wrapper's rows on a gateway name the provider LiteLLM
    routed the call to, the client wrapper's error rows for a guardrail without ``pre_call`` included, and a
    provider without a label keeps ``LITELLM`` with LiteLLM's name for it as the host."""

    @pytest.mark.parametrize("call, source, stop_reason", [
        pytest.param("chat-failed-openai", CLIENT_WRAPPER_SOURCE, "ERROR", id="client-wrapper-failure"),
        pytest.param("chat-dropped-stream-openai", CLIENT_WRAPPER_SOURCE, "ERROR", id="client-wrapper-dropped-stream"),
        pytest.param("text", GUARDRAIL_SOURCE, "END", id="guardrail-success"),
    ])
    def test_a_row_for_an_openai_deployment_is_openais(self, gateway, metered_rows, call, source, stop_reason):
        proxy = _only_on(gateway, POST_CALL_ONLY)
        _send(proxy, call, True)

        assert _attributions(metered_rows(source)) == [(source, stop_reason, "OPENAI", "openai")]

    @pytest.mark.parametrize("call, names_the_guardrail, provider, model_host", [
        pytest.param("text", False, "OPENAI", "openai", id="text-completion"),
        pytest.param("embedding", False, "LITELLM", "hosted_vllm", id="embedding-on-a-provider-without-a-label"),
        pytest.param("responses-streamed-bridge", True, "LITELLM", "ovhcloud", id="bridged-responses-stream"),
    ])
    def test_a_row_the_client_wrapper_records_on_a_gateway(self, gateway, metered_rows, call, names_the_guardrail,
                                                           provider, model_host):
        proxy = _only_on(gateway, NOT_DEFAULT_ON)
        _send(proxy, call, names_the_guardrail)

        assert _attributions(metered_rows(CLIENT_WRAPPER_SOURCE)) == [
            (CLIENT_WRAPPER_SOURCE, "END", provider, model_host)]
