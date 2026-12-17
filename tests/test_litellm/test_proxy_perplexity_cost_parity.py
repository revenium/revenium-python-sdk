"""The client wrapper's row for a call the LiteLLM proxy serves carries Perplexity's reported cost exactly when
the guardrail would send it for the same deployment (BACK-4338).

Behind a guardrail that only checks before the call, the client wrapper writes the gateway's row, so which
meter writes it must not change what the call is billed. Each case is a real call through LiteLLM's Router to
a local Perplexity-shaped upstream, carrying the logging object the proxy hands every call, where LiteLLM
logs the address it resolved and the guardrail reads it. A call to Perplexity's own host is answered by the
local upstream after LiteLLM has logged that host, so nothing leaves the machine. Each case also runs as a
repeat LiteLLM's response cache answers, which Perplexity does not charge for. The proxy extras are not
needed, so every LiteLLM version CI installs runs it.
"""
import datetime
import sys
import threading
import uuid
from types import MappingProxyType, SimpleNamespace
from typing import Callable, Mapping, NamedTuple
from unittest.mock import patch

import pytest

litellm = pytest.importorskip("litellm")

from litellm import Router  # noqa: E402
from litellm.litellm_core_utils import core_helpers  # noqa: E402

from revenium_middleware._core.litellm_proxy_router import LITELLM_PROXY_SERVER_MODULE  # noqa: E402
from revenium_middleware._core.perplexity_cost import (  # noqa: E402
    LITELLM_UPSTREAM_USAGE_COST,
    served_perplexity_cost_fields,
)
from revenium_middleware.litellm.client import middleware as client_wrapper  # noqa: E402

from . import fake_perplexity_upstream  # noqa: E402

REQUESTED_ALIAS = "routed"
CATCH_ALL = "*"
PERPLEXITY_MODEL = "perplexity/sonar"
MESSAGES = [{"role": "user", "content": "Say ok"}]
REPORTED_TOTAL = fake_perplexity_upstream.COST["total_cost"]
PROXY_REQUEST = {"url": "/v1/chat/completions"}
# Measured in test_proxy_perplexity_reported_cost: such a LiteLLM writes its own bill over a stream's
# usage.cost and keeps no Perplexity breakdown, so neither meter sends Perplexity's cost for a stream.
LITELLM_BILLS_STREAMS_ITSELF = hasattr(core_helpers, "UPSTREAM_USAGE_COST")


def _relay_naming_perplexity(upstream):
    return fake_perplexity_upstream.api_base(upstream, "/perplexity")


def _unrelated_address(upstream):
    return fake_perplexity_upstream.api_base(upstream, "/v1")


def _no_address(upstream):
    return None


def _perplexitys_host(upstream):
    return "https://api.perplexity.ai"


class Case(NamedTuple):
    """One deployment and the call made to it; ``sends_cost`` is what the guardrail decides for an unstreamed call."""
    id: str
    model: str
    address: Callable
    sends_cost: bool
    group: str = REQUESTED_ALIAS
    requested: str = REQUESTED_ALIAS
    request: Mapping = MappingProxyType({})


CASES = [
    Case(id="perplexity-at-no-address", model=PERPLEXITY_MODEL, address=_no_address, sends_cost=True),
    Case(id="perplexity-at-a-relay-naming-it", model=PERPLEXITY_MODEL, address=_relay_naming_perplexity,
         sends_cost=True),
    Case(id="perplexity-at-an-unrelated-address", model=PERPLEXITY_MODEL, address=_unrelated_address,
         sends_cost=False),
    Case(id="openai-at-perplexitys-host", model="openai/sonar", address=_perplexitys_host, sends_cost=True),
    Case(id="openai-at-a-relay-naming-perplexity", model="openai/sonar", address=_relay_naming_perplexity,
         sends_cost=True),
    Case(id="openai-at-an-unrelated-address", model="openai/sonar", address=_unrelated_address, sends_cost=False),
    Case(id="catch-all-at-no-address", model=CATCH_ALL, address=_no_address, sends_cost=True,
         group=CATCH_ALL, requested=PERPLEXITY_MODEL),
    Case(id="catch-all-at-an-unrelated-address", model=CATCH_ALL, address=_unrelated_address, sends_cost=False,
         group=CATCH_ALL, requested=PERPLEXITY_MODEL),
    Case(id="caller-switched-provider", model="openai/gpt-4o", address=_unrelated_address, sends_cost=False,
         request={"custom_llm_provider": "perplexity", "metadata": {"deployment": PERPLEXITY_MODEL}}),
]


@pytest.fixture
def upstream():
    server = fake_perplexity_upstream.start_upstream()
    with fake_perplexity_upstream.answering_perplexitys_host(server):
        yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def client_wrapper_rows():
    def run_in_own_thread(coro):
        thread = threading.Thread(target=__import__("asyncio").run, args=(coro,))
        thread.start()
        thread.join()
        return thread

    rows = []
    with patch.object(client_wrapper, "run_async_in_thread", side_effect=run_in_own_thread), \
            patch.object(client_wrapper, "submit_ai_event", side_effect=lambda op, args, **_: rows.append(args)):
        yield rows


@pytest.fixture
def proxy_serving(monkeypatch, upstream):
    """Install ``case``'s deployment as the running proxy's only one and return its Router."""
    def install(case):
        params = {"model": case.model, "api_key": "pplx-fake", "num_retries": 0}
        address = case.address(upstream)
        if address is not None:
            params["api_base"] = address
        router = Router(model_list=[{"model_name": case.group, "litellm_params": params}])
        monkeypatch.setitem(sys.modules, LITELLM_PROXY_SERVER_MODULE, SimpleNamespace(llm_router=router))
        return router
    return install


def _proxys_logging_object(request):
    """The logging object the proxy builds for a request and hands down with it."""
    logging_obj, _ = litellm.utils.function_setup("acompletion", litellm.utils.Rules(), datetime.datetime.now(),
                                                  litellm_call_id=str(uuid.uuid4()), **request)
    return logging_obj


@pytest.fixture
def response_cache(monkeypatch):
    pytest.importorskip("fastapi", reason="LiteLLM's response cache imports its proxy, installed in CI's litellm job")
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))


def _call_through_the_proxys_router(router, case, stream, **options):
    request = {"model": case.requested, "messages": MESSAGES, "stream": stream,
               "proxy_server_request": PROXY_REQUEST, **case.request, **options}
    logging_obj = _proxys_logging_object(request)
    answer = router.completion(**request, litellm_logging_obj=logging_obj)
    if stream:
        list(answer)
    return logging_obj


def _repeat_the_cache_answers(router, case, stream, rows):
    _call_through_the_proxys_router(router, case, stream, caching=True)
    rows.clear()
    logging_obj = _call_through_the_proxys_router(router, case, stream, caching=True)
    assert logging_obj.caching_details and logging_obj.caching_details.get("cache_hit") is True
    return logging_obj


def _the_guardrails_decision(logging_obj, stream):
    """What the guardrail decides for a call Perplexity charged, from the call details and the logging object
    the request carries, and for a stream, from the figure a LiteLLM that bills the stream sets aside."""
    charged = SimpleNamespace(cost=fake_perplexity_upstream.COST)
    answer = None
    if stream and LITELLM_BILLS_STREAMS_ITSELF:
        answer = SimpleNamespace(_hidden_params={LITELLM_UPSTREAM_USAGE_COST: None})
    return bool(served_perplexity_cost_fields(answer, charged, None, logging_obj.model_call_details, logging_obj))


def _sends_cost(rows):
    assert len(rows) == 1, rows
    total = rows[0].get("total_cost")
    assert total is None or total == pytest.approx(REPORTED_TOTAL), rows[0]
    return total is not None


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat-streamed"])
@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_the_client_wrappers_row_sends_perplexitys_cost_as_the_guardrail_decides(
        proxy_serving, client_wrapper_rows, case, stream):
    logging_obj = _call_through_the_proxys_router(proxy_serving(case), case, stream)

    expected = case.sends_cost and not (stream and LITELLM_BILLS_STREAMS_ITSELF)
    assert (_the_guardrails_decision(logging_obj, stream), _sends_cost(client_wrapper_rows)) == (expected,) * 2


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat-streamed"])
@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_a_repeat_the_response_cache_answers_sends_no_cost_from_either_meter(
        proxy_serving, client_wrapper_rows, response_cache, case, stream):
    logging_obj = _repeat_the_cache_answers(proxy_serving(case), case, stream, client_wrapper_rows)

    assert (_the_guardrails_decision(logging_obj, stream), _sends_cost(client_wrapper_rows)) == (False, False)
