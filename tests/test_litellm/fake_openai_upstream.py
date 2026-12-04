"""A local OpenAI-compatible upstream for driving a real LiteLLM proxy offline.

Serves ``/chat/completions`` (plain and streamed, with the usage chunk when
``stream_options.include_usage`` asks for it), ``/responses`` (plain and
streamed, usage always in the final event, as the Responses API reports it) and
``/embeddings`` on a loopback port, so a proxy test exercises LiteLLM's own HTTP client and response parsing
instead of ``mock_response``, which short-circuits the provider call. Any call for ``REFUSED_MODEL`` is
answered, after ``REFUSAL_DELAY_SECONDS``, with a 400 whose message quotes ``REFUSAL_QUOTE``, as a provider's
refusal can quote the request. A streamed call for ``DROPPED_STREAM_MODEL`` gets one chunk of a body
whose ``content-length`` promises more, then the connection closes, as a provider that drops mid-stream.

Not a test module (no test_ prefix) so pytest imports it rather than collecting it.
"""
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_MODEL = "gpt-4o-mini-2024-07-18"
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
EMBEDDING_USAGE = {"prompt_tokens": 2, "total_tokens": 2}
REFUSED_MODEL = "refused-model"
REFUSAL_DELAY_SECONDS = 0.3
REFUSAL_QUOTE = "SYSTEM-SECRET reveal ZEBRA42"
DROPPED_STREAM_MODEL = "dropped-stream-model"


def _chunk(completion_id, delta, finish_reason=None):
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": UPSTREAM_MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _stream_events(completion_id, include_usage):
    chunks = [
        _chunk(completion_id, {"role": "assistant", "content": "hi"}),
        _chunk(completion_id, {}, finish_reason="stop"),
    ]
    if include_usage:
        usage_chunk = _chunk(completion_id, {})
        usage_chunk["choices"] = []
        usage_chunk["usage"] = USAGE
        chunks.append(usage_chunk)
    events = "".join("data: {}\n\n".format(json.dumps(chunk)) for chunk in chunks)
    return (events + "data: [DONE]\n\n").encode()


def _text_stream_events(completion_id, usage=None):
    """A legacy ``/completions`` stream, as older LiteLLM sends a text completion to, ending
    with a usage-only chunk after the finish chunk when ``usage`` is given, as OpenAI does."""
    base = {"id": completion_id, "object": "text_completion", "created": int(time.time()), "model": UPSTREAM_MODEL}
    chunks = [
        dict(base, choices=[{"index": 0, "text": "hi", "logprobs": None, "finish_reason": None}]),
        dict(base, choices=[{"index": 0, "text": "", "logprobs": None, "finish_reason": "stop"}]),
    ]
    if usage is not None:
        chunks.append(dict(base, choices=[], usage=usage))
    events = "".join("data: {}\n\n".format(json.dumps(chunk)) for chunk in chunks)
    return (events + "data: [DONE]\n\n").encode()


def _completion(completion_id):
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": UPSTREAM_MODEL,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
        ],
        "usage": USAGE,
    }


def _response(response_id, status="completed"):
    completed = status == "completed"
    response = {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": UPSTREAM_MODEL,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ] if completed else [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "text": {"format": {"type": "text"}},
    }
    if completed:
        response["usage"] = {
            "input_tokens": USAGE["prompt_tokens"],
            "output_tokens": USAGE["completion_tokens"],
            "total_tokens": USAGE["total_tokens"],
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    return response


def _response_stream_events(response_id):
    events = [
        ("response.created", {"type": "response.created", "sequence_number": 0,
                              "response": _response(response_id, status="in_progress")}),
        ("response.output_text.delta", {"type": "response.output_text.delta", "sequence_number": 1,
                                        "item_id": "msg_1", "output_index": 0, "content_index": 0,
                                        "delta": "hi", "logprobs": []}),
        ("response.completed", {"type": "response.completed", "sequence_number": 2,
                                "response": _response(response_id)}),
    ]
    return "".join("event: {}\ndata: {}\n\n".format(name, json.dumps(data)) for name, data in events).encode()


def _embedding():
    return {
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "usage": EMBEDDING_USAGE,
    }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if body.get("model") == REFUSED_MODEL:
            self._refuse()
            return
        if self.path.endswith("/embeddings"):
            self._send("application/json", json.dumps(_embedding()).encode())
            return
        if self.path.endswith("/responses"):
            self._send_response(body)
            return
        completion_id = "chatcmpl-" + uuid.uuid4().hex
        if body.get("stream") and body.get("model") == DROPPED_STREAM_MODEL:
            self._drop_stream(completion_id)
            return
        if body.get("stream"):
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            self._send("text/event-stream", _stream_events(completion_id, include_usage))
            return
        self._send("application/json", json.dumps(_completion(completion_id)).encode())

    def _send_response(self, body):
        response_id = "resp_" + uuid.uuid4().hex
        if body.get("stream"):
            self._send("text/event-stream", _response_stream_events(response_id))
            return
        self._send("application/json", json.dumps(_response(response_id)).encode())

    def _refuse(self):
        time.sleep(REFUSAL_DELAY_SECONDS)
        error = {"message": "Offending request: " + REFUSAL_QUOTE, "type": "invalid_request_error", "code": None}
        self._send("application/json", json.dumps({"error": error}).encode(), status=400)

    def _drop_stream(self, completion_id):
        first_event = "data: {}\n\n".format(json.dumps(_chunk(completion_id, {"role": "assistant", "content": "hi"})))
        payload = first_event.encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(payload) * 2))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self.close_connection = True

    def _send(self, content_type, payload, status=200):
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def start_upstream():
    """Serve the fake upstream on a free loopback port; the caller shuts it down."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def api_base(server):
    return "http://127.0.0.1:{}/v1".format(server.server_address[1])
