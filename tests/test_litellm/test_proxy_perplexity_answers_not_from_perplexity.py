"""A gateway row carries Perplexity's cost only when Perplexity itself answered the call.

LiteLLM can answer a call without asking anyone: with a test answer
(``mock_response``) that a caller may send when the operator allows it, either in
a router setup of the caller's own (``user_config``) or, with the key's
permission, in the request itself; and with a repeat the operator's response
cache answers. Neither answer is Perplexity's, so neither carries a cost,
whatever figure it holds. A deployment with no address of its own is the usual
way to set Perplexity up, so it is the case that matters.

Every call is a real request to an in-process LiteLLM proxy. No call leaves this
machine: the network guard below refuses every host but loopback, so a call
that would otherwise reach Perplexity's own address is refused before it goes.
"""

import socket
import uuid

import pytest

litellm = pytest.importorskip("litellm")
pytest.importorskip("fastapi")
pytest.importorskip("yaml")

from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import litellm_pre_call_utils, proxy_server  # noqa: E402

from . import fake_perplexity_upstream  # noqa: E402
from . import test_proxy_perplexity_cost_ownership as ownership  # noqa: E402
from . import test_proxy_perplexity_reported_cost as perplexity_gateway  # noqa: E402
from .test_proxy_perplexity_cost_ownership import (  # noqa: E402
    CALLERS_ALIAS, DEFAULT_ADDRESS_ALIAS, DEFAULT_ADDRESS_ID, OPERATOR_PERPLEXITY_ALIAS, OPERATOR_PERPLEXITY_ID,
)
from .test_proxy_perplexity_reported_cost import (  # noqa: E402
    CALLBACK_PATH, CALLBACK_SOURCE, GUARDRAIL_SOURCE, HEADERS, MESSAGES, NO_COST, PERPLEXITY_ALIAS,
    _assert_stored_at_perplexitys_reported_cost, _guardrail_config, _model_list, _only_row, _post, _sent_cost,
    _serve,
)

metered_rows = perplexity_gateway.metered_rows
guardrail_open_proxy = ownership.guardrail_open_proxy
callback_open_proxy = ownership.callback_open_proxy

PERPLEXITY_ADDRESS = "https://api.perplexity.ai"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
CALLERS_FIGURE = 0.555
CALLERS_USAGE = {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9}


def _callers_answer(cost):
    return {"id": "mock-1", "object": "chat.completion", "created": 1, "model": "sonar",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {**CALLERS_USAGE, "cost": cost}}


TEST_ANSWERS = [
    pytest.param({"mock_response": _callers_answer(
        {"input_tokens_cost": 0.1, "output_tokens_cost": 0.1, "total_cost": CALLERS_FIGURE})},
        id="answer-with-a-cost-breakdown"),
    pytest.param({"mock_response": _callers_answer(CALLERS_FIGURE)}, id="answer-with-a-bare-cost"),
    pytest.param({"mock_response": "ok"}, id="text-answer"),
    pytest.param({"mock_response": "ok", "mock_tool_calls": [
        {"id": "call-1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        id="text-answer-with-tool-calls"),
]
STREAMED = pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat-streamed"])


@pytest.fixture(scope="module", autouse=True)
def refused_hosts():
    """Every host but loopback is refused at name lookup and at connect; the attempts are kept."""
    refused = []
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name not in LOOPBACK_HOSTS:
            refused.append(name)
            raise socket.gaierror(socket.EAI_NONAME, "refused by the test's network guard")
        return real_getaddrinfo(host, *args, **kwargs)

    def connect(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if sock.family in (socket.AF_INET, socket.AF_INET6) and host not in LOOPBACK_HOSTS:
            refused.append(host)
            raise ConnectionRefusedError("refused by the test's network guard")
        return real_connect(sock, address)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket, "getaddrinfo", getaddrinfo)
        patch.setattr(socket.socket, "connect", connect)
        yield refused


class _AddressLiteLLMLogged(CustomLogger):
    def __init__(self):
        super().__init__()
        self.addresses = []

    def log_pre_api_call(self, model, messages, kwargs):
        self.addresses.append((kwargs.get("litellm_params") or {}).get("api_base", "<missing>"))


@pytest.fixture
def logged_addresses(monkeypatch):
    seen = _AddressLiteLLMLogged()
    monkeypatch.setattr(litellm, "input_callback", [seen])
    return seen.addresses


class TestTheAddressLiteLLMLogsForADeploymentWithoutOne:
    """The decision reads the address LiteLLM logged for the call, so these pin LiteLLM's side of it."""

    def test_a_real_call_logs_perplexitys_own_host(self, logged_addresses, refused_hosts):
        with pytest.raises(Exception):
            litellm.completion(model="perplexity/sonar", api_key="pplx-fake", messages=MESSAGES,
                               num_retries=0, max_retries=0)

        assert logged_addresses[-1] == PERPLEXITY_ADDRESS
        assert "api.perplexity.ai" in refused_hosts

    @pytest.mark.parametrize("answer", TEST_ANSWERS)
    def test_a_test_answer_logs_no_address(self, logged_addresses, answer):
        litellm.completion(model="perplexity/sonar", api_key="pplx-fake", messages=MESSAGES, **answer)

        assert logged_addresses[-1] == ""


def _callers_router_answering_itself(copied_id, answer):
    return {"model_list": [{"model_name": CALLERS_ALIAS, "model_info": {"id": copied_id},
                            "litellm_params": {"model": "perplexity/sonar", "api_key": "callers-key", **answer}}]}


COPIED_DEPLOYMENTS = pytest.mark.parametrize("copied_id", [
    pytest.param(DEFAULT_ADDRESS_ID, id="copying-a-deployment-without-an-address"),
    pytest.param(OPERATOR_PERPLEXITY_ID, id="copying-a-deployment-with-an-address"),
])


def _assert_no_row_carries_a_cost(proxy, metered_rows, source, body):
    response = proxy.post("/v1/chat/completions", json=body, headers=HEADERS)
    if response.status_code != 200:
        assert all(_sent_cost(row) == NO_COST for row in metered_rows(source, 0)), response.text
        return
    assert _sent_cost(_only_row(metered_rows(source), source)) == NO_COST


@pytest.fixture
def key_allows_test_answers(monkeypatch):
    """What an operator grants with ``allow_client_mock_response`` in a key's or team's metadata."""
    monkeypatch.setattr(litellm_pre_call_utils, "_key_or_team_allows_client_mock_response", lambda *_, **__: True)


TOP_LEVEL_TARGETS = pytest.mark.parametrize("alias", [
    pytest.param(DEFAULT_ADDRESS_ALIAS, id="deployment-without-an-address"),
    pytest.param(OPERATOR_PERPLEXITY_ALIAS, id="deployment-with-an-address"),
])


class TestTheGuardrailSendsNoCostForATestAnswer:
    @STREAMED
    @COPIED_DEPLOYMENTS
    @pytest.mark.parametrize("answer", TEST_ANSWERS)
    def test_in_the_callers_own_router(self, guardrail_open_proxy, metered_rows, copied_id, answer, stream):
        _assert_no_row_carries_a_cost(guardrail_open_proxy, metered_rows, GUARDRAIL_SOURCE, {
            "model": CALLERS_ALIAS, "messages": MESSAGES, "stream": stream,
            "user_config": _callers_router_answering_itself(copied_id, answer)})

    @STREAMED
    @TOP_LEVEL_TARGETS
    @pytest.mark.parametrize("answer", TEST_ANSWERS)
    @pytest.mark.usefixtures("key_allows_test_answers")
    def test_in_the_request_on_a_key_allowed_to_send_one(
            self, guardrail_open_proxy, metered_rows, alias, answer, stream):
        _assert_no_row_carries_a_cost(guardrail_open_proxy, metered_rows, GUARDRAIL_SOURCE,
                                      {"model": alias, "messages": MESSAGES, "stream": stream, **answer})


class TestTheCallbackSendsNoCostForATestAnswer:
    @STREAMED
    @COPIED_DEPLOYMENTS
    @pytest.mark.parametrize("answer", TEST_ANSWERS)
    def test_in_the_callers_own_router(self, callback_open_proxy, metered_rows, copied_id, answer, stream):
        _assert_no_row_carries_a_cost(callback_open_proxy, metered_rows, CALLBACK_SOURCE, {
            "model": CALLERS_ALIAS, "messages": MESSAGES, "stream": stream,
            "user_config": _callers_router_answering_itself(copied_id, answer)})

    @STREAMED
    @TOP_LEVEL_TARGETS
    @pytest.mark.parametrize("answer", TEST_ANSWERS)
    @pytest.mark.usefixtures("key_allows_test_answers")
    def test_in_the_request_on_a_key_allowed_to_send_one(
            self, callback_open_proxy, metered_rows, alias, answer, stream):
        _assert_no_row_carries_a_cost(callback_open_proxy, metered_rows, CALLBACK_SOURCE,
                                      {"model": alias, "messages": MESSAGES, "stream": stream, **answer})


RESPONSE_CACHE = {"cache": True, "cache_params": {"type": "local"}}
# From LiteLLM 1.113.6 the proxy partitions its response cache by caller and
# answers nobody from it when the caller has no key, so the cached proxy has one.
CACHE_MASTER_KEY = "sk-pplx-cache-master"
KEYED_PROXY = {"general_settings": {"master_key": CACHE_MASTER_KEY}}


def _guardrail_with_response_cache(upstream):
    return {**_guardrail_config(upstream), **KEYED_PROXY, "litellm_settings": dict(RESPONSE_CACHE)}


def _callback_with_response_cache(upstream):
    return {"model_list": _model_list(upstream), **KEYED_PROXY,
            "litellm_settings": {"callbacks": CALLBACK_PATH, **RESPONSE_CACHE}}


def _serve_with_response_cache(config, tmp_path_factory):
    previous_cache, previous_master_key = litellm.cache, proxy_server.master_key
    try:
        for client in _serve(config, tmp_path_factory):
            client.headers["Authorization"] = "Bearer " + CACHE_MASTER_KEY
            yield client
    finally:
        litellm.cache = previous_cache
        proxy_server.master_key = previous_master_key


@pytest.fixture(scope="class")
def guardrail_cached_proxy(tmp_path_factory):
    yield from _serve_with_response_cache(_guardrail_with_response_cache, tmp_path_factory)


@pytest.fixture(scope="class")
def callback_cached_proxy(tmp_path_factory):
    yield from _serve_with_response_cache(_callback_with_response_cache, tmp_path_factory)


@pytest.fixture
def upstream_calls(monkeypatch):
    calls = []
    answer = fake_perplexity_upstream._Handler.do_POST

    def counted(handler):
        calls.append(handler.path)
        return answer(handler)

    monkeypatch.setattr(fake_perplexity_upstream._Handler, "do_POST", counted)
    return calls


def _assert_only_the_call_perplexity_served_carries_its_cost(proxy, metered_rows, upstream_calls, source, stream):
    body = {"model": PERPLEXITY_ALIAS, "stream": stream,
            "messages": [{"role": "user", "content": "Say ok, {}".format(uuid.uuid4().hex)}]}

    _post(proxy, body)
    first = _only_row(metered_rows(source), source)
    _post(proxy, body)
    rows = [row for row in metered_rows(source, 2) if row["middleware_source"] == source]

    assert len(upstream_calls) == 1, "the repeat was not answered from the cache"
    assert len(rows) == 2, rows
    _assert_stored_at_perplexitys_reported_cost(first, body)
    repeat = rows[1]
    assert _sent_cost(repeat) == NO_COST
    assert (repeat["input_token_count"], repeat["output_token_count"]) == \
        (first["input_token_count"], first["output_token_count"])


class TestTheGuardrailSendsNoCostForAnAnswerFromTheResponseCache:
    @STREAMED
    def test_only_the_call_perplexity_served_carries_its_cost(
            self, guardrail_cached_proxy, metered_rows, upstream_calls, stream):
        _assert_only_the_call_perplexity_served_carries_its_cost(
            guardrail_cached_proxy, metered_rows, upstream_calls, GUARDRAIL_SOURCE, stream)


class TestTheCallbackSendsNoCostForAnAnswerFromTheResponseCache:
    @STREAMED
    def test_only_the_call_perplexity_served_carries_its_cost(
            self, callback_cached_proxy, metered_rows, upstream_calls, stream):
        _assert_only_the_call_perplexity_served_carries_its_cost(
            callback_cached_proxy, metered_rows, upstream_calls, CALLBACK_SOURCE, stream)
