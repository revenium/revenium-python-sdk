"""A streamed chat call that works without the SDK keeps working with it: ``stream_options`` is added only
where the server takes it, a caller's own ``stream_options`` is sent as written where usage is not asked for,
and a call sent without the field is still recorded, with zero tokens.

Driven through the real ``openai`` client over ``httpx.MockTransport``. The server refuses the field the way an
Azure api-version without it does, so a request that carries it where it should not fails the test.
"""
import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest
from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI

from revenium_middleware.openai import middleware as mw

MODEL = "gpt-4o-mini"
REQUEST = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": True}
USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
REFUSAL = "Unrecognized request argument supplied: stream_options"
OPT_OUT = "REVENIUM_OPENAI_OMIT_STREAM_OPTIONS"
AZURE_ENDPOINT = "https://revenium-test.openai.azure.com"
OLD_AZURE_VERSIONS = ["2024-02-01", "2024-06-01", "2024-08-01-preview"]
CURRENT_AZURE_VERSIONS = ["2024-09-01-preview", "2024-10-21", "2025-04-01-preview"]


def _sse(chunks):
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks).encode() + b"data: [DONE]\n\n"


class Server:
    """Answers streamed chat calls, with a usage chunk when asked for one, and records every request body and
    the api-version its URL carries. A request carrying the field gets the 400 an old Azure api-version sends
    with ``refuses_stream_options``, or when its URL names one of ``refuses_stream_options_on``."""

    def __init__(self, refuses_stream_options=False, always_sends_usage=False, refuses_stream_options_on=()):
        self.bodies = []
        self.api_versions = []
        self._refuses_stream_options = refuses_stream_options
        self._always_sends_usage = always_sends_usage
        self._refuses_stream_options_on = frozenset(refuses_stream_options_on)

    def __call__(self, request):
        body = json.loads(request.content)
        api_version = request.url.params.get("api-version")
        self.bodies.append(body)
        self.api_versions.append(api_version)
        refuses = self._refuses_stream_options or api_version in self._refuses_stream_options_on
        if refuses and "stream_options" in body:
            return httpx.Response(400, json={"error": {
                "message": REFUSAL, "type": "invalid_request_error", "param": None, "code": None}})
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=_sse(self._chunks(include_usage or self._always_sends_usage)))

    @staticmethod
    def _chunks(include_usage):
        base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": MODEL}
        chunks = [
            {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"},
                                  "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        if include_usage:
            chunks.append({**base, "choices": [], "usage": USAGE})
        return chunks

    async def handle_async(self, request):
        await request.aread()
        return self(request)


def openai_client(server):
    return OpenAI(api_key="sk-test", base_url="https://api.openai.com/v1", max_retries=0,
                  http_client=httpx.Client(transport=httpx.MockTransport(server)))


def async_openai_client(server):
    return AsyncOpenAI(api_key="sk-test", base_url="https://api.openai.com/v1", max_retries=0,
                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(server.handle_async)))


def azure_client(server, api_version):
    return AzureOpenAI(api_key="az-test", azure_endpoint=AZURE_ENDPOINT, api_version=api_version, max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(server)))


def async_azure_client(server, api_version):
    return AsyncAzureOpenAI(api_key="az-test", azure_endpoint=AZURE_ENDPOINT, api_version=api_version,
                            max_retries=0,
                            http_client=httpx.AsyncClient(transport=httpx.MockTransport(server.handle_async)))


def stream_sync(client, **request):
    return [chunk.model_dump() for chunk in client.chat.completions.create(**{**REQUEST, **request})]


def stream_async(client, **request):
    async def go():
        stream = await client.chat.completions.create(**{**REQUEST, **request})
        return [chunk.model_dump() async for chunk in stream]
    return asyncio.run(go())


SYNC_AND_ASYNC = pytest.mark.parametrize("calling", [
    pytest.param((stream_sync, openai_client, azure_client), id="sync"),
    pytest.param((stream_async, async_openai_client, async_azure_client), id="async"),
])


def _run_to_completion(coroutine):
    thread = threading.Thread(target=lambda: asyncio.run(coroutine))
    thread.start()
    thread.join()
    return thread


@pytest.fixture
def payloads(monkeypatch):
    monkeypatch.delenv(OPT_OUT, raising=False)
    recorded = []

    def record(kind, args, idempotency_key=None):
        recorded.append(args)
        return SimpleNamespace(id="evt-test")

    with patch.object(mw, "current_client", lambda: object()), \
         patch.object(mw, "submit_ai_event", side_effect=record), \
         patch.object(mw, "run_async_in_thread", side_effect=_run_to_completion):
        yield recorded


def unmetered_baseline(monkeypatch, call):
    """What the same call yields with the wrappers passing it through untouched."""
    with monkeypatch.context() as unmetered:
        unmetered.setenv("REVENIUM_SELECTIVE_METERING", "true")
        return call()


def tokens(payload):
    return payload["input_token_count"], payload["output_token_count"], payload["total_token_count"]


@SYNC_AND_ASYNC
@pytest.mark.parametrize("api_version", OLD_AZURE_VERSIONS)
def test_an_old_azure_api_version_gets_no_stream_options_and_the_call_is_recorded_with_zero_tokens(
        calling, api_version, payloads, monkeypatch):
    stream, _, azure = calling
    server = Server(refuses_stream_options=True)

    seen = stream(azure(server, api_version))

    assert all("stream_options" not in body for body in server.bodies)
    assert seen == unmetered_baseline(monkeypatch, lambda: stream(azure(Server(refuses_stream_options=True),
                                                                        api_version)))
    assert len(payloads) == 1
    assert payloads[0]["provider"] == "Azure"
    assert payloads[0]["transaction_id"] == "chatcmpl-1"
    assert payloads[0]["is_streamed"] is True
    assert payloads[0]["stop_reason"] == "END"
    assert tokens(payloads[0]) == (0, 0, 0)


@SYNC_AND_ASYNC
@pytest.mark.parametrize("api_version", CURRENT_AZURE_VERSIONS)
def test_a_current_azure_api_version_still_asks_for_usage(calling, api_version, payloads, monkeypatch):
    stream, _, azure = calling
    server = Server()

    seen = stream(azure(server, api_version))

    assert server.bodies[0]["stream_options"] == {"include_usage": True}
    assert seen == unmetered_baseline(monkeypatch, lambda: stream(azure(Server(), api_version)))
    assert [tokens(payload) for payload in payloads] == [(11, 7, 18)]


@SYNC_AND_ASYNC
def test_api_openai_com_still_asks_for_usage(calling, payloads, monkeypatch):
    stream, plain, _ = calling
    server = Server()

    seen = stream(plain(server))

    assert server.bodies[0]["stream_options"] == {"include_usage": True}
    assert seen == unmetered_baseline(monkeypatch, lambda: stream(plain(Server())))
    assert [tokens(payload) for payload in payloads] == [(11, 7, 18)]


@SYNC_AND_ASYNC
@pytest.mark.parametrize("setting", ["true", "1", " YES "])
def test_the_opt_out_sends_no_stream_options_to_a_server_that_refuses_them(calling, setting, payloads,
                                                                            monkeypatch):
    stream, plain, _ = calling
    monkeypatch.setenv(OPT_OUT, setting)
    server = Server(refuses_stream_options=True)

    seen = stream(plain(server))

    assert "stream_options" not in server.bodies[0]
    assert seen == unmetered_baseline(monkeypatch, lambda: stream(plain(Server(refuses_stream_options=True))))
    assert len(payloads) == 1
    assert payloads[0]["is_streamed"] is True
    assert tokens(payloads[0]) == (0, 0, 0)


@SYNC_AND_ASYNC
def test_without_the_opt_out_a_server_that_refuses_stream_options_fails_the_call(calling, payloads,
                                                                                  monkeypatch):
    stream, plain, _ = calling
    monkeypatch.setenv(OPT_OUT, "false")

    with pytest.raises(openai.BadRequestError, match=REFUSAL):
        stream(plain(Server(refuses_stream_options=True)))

    assert len(payloads) == 1
    assert payloads[0]["stop_reason"] == "ERROR"


@SYNC_AND_ASYNC
def test_usage_a_server_sends_unasked_reaches_the_caller_and_the_record(calling, payloads, monkeypatch):
    stream, plain, _ = calling
    monkeypatch.setenv(OPT_OUT, "true")

    seen = stream(plain(Server(always_sends_usage=True)))

    assert seen == unmetered_baseline(monkeypatch, lambda: stream(plain(Server(always_sends_usage=True))))
    assert seen[-1]["usage"]["total_tokens"] == 18
    assert [tokens(payload) for payload in payloads] == [(11, 7, 18)]


@SYNC_AND_ASYNC
def test_a_callers_stream_options_none_is_sent_as_written(calling, payloads, monkeypatch):
    stream, plain, _ = calling
    server = Server()

    seen = stream(plain(server), stream_options=None)

    assert server.bodies[0]["stream_options"] is None
    assert seen == unmetered_baseline(monkeypatch, lambda: stream(plain(Server()), stream_options=None))
    assert [tokens(payload) for payload in payloads] == [(0, 0, 0)]


@SYNC_AND_ASYNC
@pytest.mark.parametrize("setting", ["", "true"])
def test_a_callers_own_stream_options_reach_an_old_azure_api_version_as_written(calling, setting, payloads,
                                                                                 monkeypatch):
    stream, _, azure = calling
    monkeypatch.setenv(OPT_OUT, setting)
    server = Server(refuses_stream_options=True)

    with pytest.raises(openai.BadRequestError, match=REFUSAL):
        stream(azure(server, "2024-06-01"), stream_options={"include_usage": False})

    assert server.bodies[0]["stream_options"] == {"include_usage": False}


@SYNC_AND_ASYNC
def test_a_current_azure_api_version_turns_include_usage_on_in_a_callers_own_stream_options(
        calling, payloads, monkeypatch):
    stream, _, azure = calling
    server = Server()

    stream(azure(server, "2024-10-21"), stream_options={"include_usage": False})

    assert server.bodies[0]["stream_options"] == {"include_usage": True}
    assert [tokens(payload) for payload in payloads] == [(11, 7, 18)]


@SYNC_AND_ASYNC
def test_an_old_api_version_in_a_requests_extra_query_gets_no_stream_options(calling, payloads, monkeypatch):
    stream, _, azure = calling
    server = Server(refuses_stream_options_on=OLD_AZURE_VERSIONS)

    stream(azure(server, "2024-10-21"), extra_query={"api-version": "2024-06-01"})

    assert server.api_versions == ["2024-06-01"]
    assert "stream_options" not in server.bodies[0]
    assert [tokens(payload) for payload in payloads] == [(0, 0, 0)]


@SYNC_AND_ASYNC
def test_a_current_api_version_in_a_requests_extra_query_still_asks_for_usage(calling, payloads, monkeypatch):
    stream, _, azure = calling
    server = Server(refuses_stream_options_on=OLD_AZURE_VERSIONS)

    stream(azure(server, "2024-06-01"), extra_query={"api-version": "2024-10-21"})

    assert server.api_versions == ["2024-10-21"]
    assert server.bodies[0]["stream_options"] == {"include_usage": True}
    assert [tokens(payload) for payload in payloads] == [(11, 7, 18)]


@SYNC_AND_ASYNC
def test_a_callers_own_stream_options_reach_an_old_api_version_in_a_requests_extra_query_as_written(
        calling, payloads, monkeypatch):
    stream, _, azure = calling
    server = Server(refuses_stream_options_on=OLD_AZURE_VERSIONS)

    with pytest.raises(openai.BadRequestError, match=REFUSAL):
        stream(azure(server, "2024-10-21"), extra_query={"api-version": "2024-06-01"},
               stream_options={"include_usage": False})

    assert server.api_versions == ["2024-06-01"]
    assert server.bodies[0]["stream_options"] == {"include_usage": False}


@SYNC_AND_ASYNC
def test_a_caller_who_asks_for_usage_sees_the_usage_chunk(calling, payloads, monkeypatch):
    stream, plain, _ = calling
    server = Server()

    seen = stream(plain(server), stream_options={"include_usage": True})

    assert server.bodies[0]["stream_options"] == {"include_usage": True}
    assert seen == unmetered_baseline(monkeypatch, lambda: stream(plain(Server()),
                                                                 stream_options={"include_usage": True}))
    assert [tokens(payload) for payload in payloads] == [(11, 7, 18)]
