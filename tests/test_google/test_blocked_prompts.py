"""A Gemini prompt Google refuses before any answer is recorded as ERROR (BACK-6248).

The real google-genai client, on the Gemini API and on Vertex AI, runs here
against a local HTTP stub. A blocked prompt comes back with no candidates and
a block reason in ``promptFeedback``, the shape Google documents for both APIs.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

genai = pytest.importorskip("google.genai")
types = pytest.importorskip("google.genai.types")

import revenium_middleware.google.google_ai.middleware  # noqa: E402,F401  installs the google-genai patches
from entry_points import calls  # noqa: E402

MODEL = "gemini-2.5-flash"
PROMPT_TOKENS = 9
USAGE = {"promptTokenCount": PROMPT_TOKENS, "totalTokenCount": PROMPT_TOKENS}
BLOCK_REASONS = ["SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY", "MODEL_ARMOR", "JAILBREAK"]


def blocked_answer(block_reason):
    return {"promptFeedback": {"blockReason": block_reason, "blockReasonMessage": "refused"},
            "usageMetadata": USAGE, "modelVersion": MODEL}


EMPTY_ANSWER = {"usageMetadata": USAGE, "modelVersion": MODEL}


class _Answers(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    body = EMPTY_ANSWER

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        if "streamGenerateContent" in self.path:
            data, content_type = f"data: {json.dumps(_Answers.body)}\n\n".encode(), "text/event-stream"
        else:
            data, content_type = json.dumps(_Answers.body).encode(), "application/json"
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def server_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Answers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture(params=["gemini_api", "vertex_ai"])
def client(request, server_url):
    options = types.HttpOptions(base_url=server_url, retry_options=types.HttpRetryOptions(attempts=1))
    return genai.Client(vertexai=request.param == "vertex_ai", api_key="stub", http_options=options)


def _sync(client):
    client.models.generate_content(model=MODEL, contents="hi")


def _sync_stream(client):
    list(client.models.generate_content_stream(model=MODEL, contents="hi"))


def _async(client):
    asyncio.run(client.aio.models.generate_content(model=MODEL, contents="hi"))


def _async_stream(client):
    async def run():
        return [chunk async for chunk in await client.aio.models.generate_content_stream(model=MODEL, contents="hi")]
    asyncio.run(run())


PATHS = [
    pytest.param(_sync, id="sync"),
    pytest.param(_async, id="async"),
    pytest.param(_sync_stream, id="sync_stream"),
    pytest.param(_async_stream, id="async_stream"),
]


def the_record(recorder, client, call, body):
    _Answers.body = body
    call(client)
    calls.wait_for_metering()
    records = [recorded.kwargs for recorded in recorder.ai.create_completion.call_args_list]
    assert len(records) == 1, records
    return records[0]


def token_counts(record):
    return record["input_token_count"], record["output_token_count"], record["total_token_count"]


@pytest.mark.parametrize("call", PATHS)
@pytest.mark.parametrize("block_reason", BLOCK_REASONS)
def test_a_blocked_prompt_is_recorded_as_error(mock_revenium_client, client, call, block_reason):
    assert the_record(mock_revenium_client, client, call, blocked_answer(block_reason))["stop_reason"] == "ERROR"


@pytest.mark.parametrize("call", PATHS)
def test_an_empty_answer_without_a_block_reason_is_still_recorded_as_end(mock_revenium_client, client, call):
    assert the_record(mock_revenium_client, client, call, EMPTY_ANSWER)["stop_reason"] == "END"


@pytest.mark.parametrize("call", PATHS)
def test_an_unspecified_block_reason_is_still_recorded_as_end(mock_revenium_client, client, call):
    body = blocked_answer("BLOCKED_REASON_UNSPECIFIED")
    assert the_record(mock_revenium_client, client, call, body)["stop_reason"] == "END"


@pytest.mark.parametrize("call", PATHS)
def test_a_blocked_prompt_keeps_its_token_counts(mock_revenium_client, client, call):
    record = the_record(mock_revenium_client, client, call, blocked_answer("PROHIBITED_CONTENT"))

    assert token_counts(record) == (PROMPT_TOKENS, 0, PROMPT_TOKENS)
    assert record["model"] == MODEL
    assert not record.get("error_reason")
