"""A LangChain stream metered by the Anthropic middleware alone is recorded under
the job it was created in, though it is first read after the job's block closed (BACK-6236).

Run in a fresh interpreter: the rest of the suite imports the OpenAI and LangChain
integrations, and this customer imports neither.
"""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("anthropic")
pytest.importorskip("httpx2")
pytest.importorskip("langchain_anthropic")

ANTHROPIC_ONLY_CUSTOMER = r"""
import asyncio
import contextvars
import json
import sys
import threading
from unittest.mock import MagicMock, patch

import anthropic
import httpx2

import revenium_middleware.anthropic
from revenium_middleware import JobContext

import langchain_anthropic

HOST = "anthropic.stub.invalid"
USAGE = {"input_tokens": 13, "output_tokens": 5, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def respond(request):
    events = [
        ("message_start", {"type": "message_start", "message": {
            "id": "msg_stub", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
            "content": [], "stop_reason": None, "stop_sequence": None, "usage": {**USAGE, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "hi"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": USAGE}),
        ("message_stop", {"type": "message_stop"}),
    ]
    body = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream", "request-id": "req_stub"},
                           content=body.encode())


def chat_anthropic():
    model = langchain_anthropic.ChatAnthropic(model="claude-sonnet-4-5", max_tokens=16, max_retries=0,
                                              api_key="sk-ant-test", base_url=f"http://{HOST}")
    client_kwargs = dict(api_key="sk-ant-test", base_url=f"http://{HOST}", max_retries=0)
    model.__dict__["_client"] = anthropic.Anthropic(
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)), **client_kwargs)
    model.__dict__["_async_client"] = anthropic.AsyncAnthropic(
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)), **client_kwargs)
    return model


def returned_unread_from_a_job(read):
    with JobContext("job-A"):
        return read(chat_anthropic())


async def read_to_the_end(stream):
    async for _chunk in stream:
        pass


READERS = {
    "stream": (lambda model: model.stream("hi"), list),
    "astream": (lambda model: model.astream("hi"), lambda stream: asyncio.run(read_to_the_end(stream))),
}

jobs = []


def run_on_a_thread(coro_func, *args, **kwargs):
    caller = contextvars.copy_context()
    sender = threading.Thread(target=lambda: caller.run(asyncio.run, coro_func(*args, **kwargs)))
    sender.start()
    sender.join(10)


def record(operation, payload, *args, **kwargs):
    jobs.append((payload.get("extra_body") or {}).get("agenticJobId"))
    return MagicMock(id="recorded", status_code=201)


with patch("revenium_middleware.anthropic.middleware._get_thread_safe_client", return_value=MagicMock()), \
        patch("revenium_middleware.anthropic.middleware.submit_ai_event", side_effect=record), \
        patch("revenium_middleware.anthropic.middleware._safe_run_async_in_thread", side_effect=run_on_a_thread):
    stream = contextvars.copy_context().run(returned_unread_from_a_job, READERS[sys.argv[1]][0])
    READERS[sys.argv[1]][1](stream)

print(json.dumps({"jobs": jobs, "openai integration imported": "revenium_middleware.openai" in sys.modules}))
"""


@pytest.mark.parametrize("read", ["stream", "astream"])
def test_a_langchain_stream_metered_by_the_anthropic_middleware_alone_keeps_the_job_it_was_created_in(read):
    env = {**os.environ, "REVENIUM_METERING_API_KEY": "hak_stub_langchain_stream_job",
           "REVENIUM_METERING_BASE_URL": "http://127.0.0.1:9", "LITELLM_MODE": "PRODUCTION"}
    completed = subprocess.run([sys.executable, "-c", ANTHROPIC_ONLY_CUSTOMER, read], capture_output=True,
                               text=True, env=env, timeout=120)

    assert completed.returncode == 0, completed.stderr[-4000:]
    outcome = json.loads(completed.stdout.strip().splitlines()[-1])
    assert outcome == {"jobs": ["job-A"], "openai integration imported": False}
