"""A local Gemini upstream for driving real LiteLLM ``gemini/...`` calls offline.

Answers ``models/<model>:generateContent`` and ``models/<model>:streamGenerateContent``
the way Google AI Studio does. The model name picks the answer:

- ``IMAGE_MODEL``: one generated image and one text part; ``candidatesTokensDetails``
  gives the image share of the output tokens.
- ``TEXT_MODEL``: a text answer only.
- ``THOUGHT_IMAGE_MODEL``: an interim thought image (``thought: true``) and one final image.
  LiteLLM 1.112 and later drop the thought image from the answer; earlier releases
  return both, unmarked.
- ``TWO_IMAGES_MODEL``: two final images and one text part.
- ``UNDETAILED_IMAGE_MODEL``: one image, but no ``candidatesTokensDetails``, the shape
  LiteLLM releases before 1.80.5 turn into usage with no image token share.
- ``FAILING_MODEL``: an HTTP 500.
- ``BROKEN_STREAM_MODEL``: a stream that sends its image event, then drops the connection.

A stream sends the image in its first event and the text, the finish reason and
the final usage in its second, so a caller that stops after the first event has
seen the image and no usage.

An OpenAI-compatible ``/chat/completions`` route answers with an ``images`` list
on the message, for a non-Gemini call that carries images.

Not a test module (no test_ prefix) so pytest imports it rather than collecting it.
"""
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

IMAGE_MODEL = "gemini-3.1-flash-lite-image"
TEXT_MODEL = "gemini-3.1-flash-lite"
THOUGHT_IMAGE_MODEL = "gemini-3.1-pro-image"
TWO_IMAGES_MODEL = "gemini-3.1-flash-image"
UNDETAILED_IMAGE_MODEL = "gemini-2.5-flash-image"
FAILING_MODEL = "gemini-failing-image"
BROKEN_STREAM_MODEL = "gemini-broken-image"

PROMPT_TOKENS = 10
TEXT_TOKENS = 293
IMAGE_TOKENS = 1120
CANDIDATES_TOKENS = TEXT_TOKENS + IMAGE_TOKENS
TEXT_ONLY_CANDIDATES_TOKENS = 7

PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

_IMAGE_PART = {"inlineData": {"mimeType": "image/png", "data": PNG_BASE64}}
_THOUGHT_IMAGE_PART = {**_IMAGE_PART, "thought": True}
_TEXT_PART = {"text": "Here is your picture."}


def _usage(candidates_tokens, details):
    usage = {
        "promptTokenCount": PROMPT_TOKENS,
        "candidatesTokenCount": candidates_tokens,
        "totalTokenCount": PROMPT_TOKENS + candidates_tokens,
    }
    if details is not None:
        usage["candidatesTokensDetails"] = details
    return usage


_IMAGE_DETAILS = [{"modality": "TEXT", "tokenCount": TEXT_TOKENS}, {"modality": "IMAGE", "tokenCount": IMAGE_TOKENS}]

ANSWERS = {
    IMAGE_MODEL: ([_IMAGE_PART], [_TEXT_PART], _usage(CANDIDATES_TOKENS, _IMAGE_DETAILS)),
    TEXT_MODEL: (
        [], [_TEXT_PART],
        _usage(TEXT_ONLY_CANDIDATES_TOKENS, [{"modality": "TEXT", "tokenCount": TEXT_ONLY_CANDIDATES_TOKENS}]),
    ),
    THOUGHT_IMAGE_MODEL: (
        [_THOUGHT_IMAGE_PART, _IMAGE_PART], [_TEXT_PART], _usage(CANDIDATES_TOKENS, _IMAGE_DETAILS),
    ),
    TWO_IMAGES_MODEL: ([_IMAGE_PART, _IMAGE_PART], [_TEXT_PART], _usage(CANDIDATES_TOKENS, _IMAGE_DETAILS)),
    UNDETAILED_IMAGE_MODEL: ([_IMAGE_PART], [_TEXT_PART], _usage(CANDIDATES_TOKENS, None)),
}


def _candidate(parts, finish_reason=None):
    candidate = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish_reason:
        candidate["finishReason"] = finish_reason
    return candidate


def _answer(model, response_id):
    first_parts, last_parts, usage = ANSWERS[model]
    return {
        "candidates": [_candidate(first_parts + last_parts, "STOP")],
        "usageMetadata": usage,
        "modelVersion": model,
        "responseId": response_id,
    }


def _stream_events(model, response_id):
    first_parts, last_parts, usage = ANSWERS[model]
    events = []
    if first_parts:
        events.append({"candidates": [_candidate(first_parts)], "modelVersion": model, "responseId": response_id})
    events.append({
        "candidates": [_candidate(last_parts, "STOP")],
        "usageMetadata": usage,
        "modelVersion": model,
        "responseId": response_id,
    })
    return "".join("data: {}\r\n\r\n".format(json.dumps(event)) for event in events).encode()


def _openai_answer_with_images():
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "gpt-image-chat",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "ok",
                "images": [{"type": "image_url", "index": 0,
                            "image_url": {"url": "data:image/png;base64," + PNG_BASE64}}],
            },
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": CANDIDATES_TOKENS,
                  "total_tokens": PROMPT_TOKENS + CANDIDATES_TOKENS,
                  "completion_tokens_details": {"image_tokens": IMAGE_TOKENS}},
    }


def _model_and_method(path):
    resource = path.split("?", 1)[0].rsplit("/models/", 1)[-1]
    model, _, method = resource.partition(":")
    return model, method


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        self.rfile.read(length)
        if self.path.split("?", 1)[0].endswith("/chat/completions"):
            self._send("application/json", json.dumps(_openai_answer_with_images()).encode())
            return
        model, method = _model_and_method(self.path)
        response_id = "gemini-" + uuid.uuid4().hex
        if model == FAILING_MODEL:
            self._send_status(500, json.dumps({"error": {"code": 500, "message": "upstream failure"}}).encode())
            return
        if model == BROKEN_STREAM_MODEL:
            self._send_cut_off(_stream_events(IMAGE_MODEL, response_id).split(b"\r\n\r\n")[0] + b"\r\n\r\n")
            return
        if method == "streamGenerateContent":
            self._send("text/event-stream", _stream_events(model, response_id))
            return
        self._send("application/json", json.dumps(_answer(model, response_id)).encode())

    def _send_status(self, status, payload):
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_cut_off(self, first_event):
        self.close_connection = True
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(first_event) * 4))
        self.end_headers()
        self.wfile.write(first_event)
        self.wfile.flush()

    def _send(self, content_type, payload):
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def start_upstream():
    """Serve the fake upstream on a free loopback port; the caller shuts it down."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def api_base(server, path=""):
    return "http://127.0.0.1:{}{}".format(server.server_address[1], path)
