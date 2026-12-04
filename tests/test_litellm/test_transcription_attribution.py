"""A LiteLLM transcription recorded by the OpenAI integration carries the caller's attribution.

LiteLLM sends an OpenAI-model transcription through the OpenAI SDK, so its
audio record is built by the OpenAI integration's audio wrapper. That wrapper
reads attribution from the injected metadata in force, never from a keyword
LiteLLM would forward to the provider, so the LiteLLM wrapper carries the
caller's ``usage_metadata`` there for the length of the call. The real calls
here reach a loopback stub; the rest drive the registered LiteLLM wrapper
around a stub that records what it saw.
"""
import asyncio
import sys
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import MagicMock

import pytest

pytest.importorskip("litellm")

import litellm  # noqa: E402
import wrapt  # noqa: E402

import revenium_middleware  # noqa: E402
import revenium_middleware.litellm.client.middleware  # noqa: E402,F401
from revenium_middleware import _core  # noqa: E402
from revenium_middleware._core import metering, metering_pool, metering_submission  # noqa: E402
from revenium_middleware._core.context import get_injected_metadata  # noqa: E402
from revenium_middleware.litellm.client.hooks import register_metadata_hook, unregister_metadata_hook  # noqa: E402

from . import fake_openai_upstream  # noqa: E402

OPENAI_INTEGRATION = "revenium_middleware.openai"
CANARY_EMAIL = "canary.person@example.test"
USAGE_METADATA = {
    "subscriber": {"email": CANARY_EMAIL},
    "organization_name": "ORGCANARY",
    "trace_id": "trace-canary",
}
OUTSIDE_METADATA = {"organization_name": "ORG-OUTSIDE"}
TRANSCRIPTION_REPLY = b'{"text": "hi", "usage": {"type": "duration", "seconds": 1.5}}'


class _TranscriptionHandler(fake_openai_upstream._Handler):
    requests = []

    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        type(self).requests.append((self.path, self.rfile.read(length)))
        self._send("application/json", TRANSCRIPTION_REPLY)


@pytest.fixture
def provider():
    _TranscriptionHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TranscriptionHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield fake_openai_upstream.api_base(server), _TranscriptionHandler.requests
    server.shutdown()
    server.server_close()


@pytest.fixture
def openai_integration():
    import revenium_middleware.openai  # noqa: F401  (registers the audio wraps)


@pytest.fixture
def revenium(monkeypatch):
    recorder = MagicMock(name="revenium")
    for module in (metering, metering_submission, _core, revenium_middleware):
        monkeypatch.setattr(module, "client", recorder, raising=False)
    return recorder


@pytest.fixture
def hook_spy():
    seen = []

    def spy(metadata):
        seen.append(dict(metadata))
        return metadata

    register_metadata_hook(spy)
    yield seen
    unregister_metadata_hook(spy)


def audio_records(recorder):
    assert metering_pool.drain(5) == 0
    return [call.kwargs for call in recorder.ai.create_audio.call_args_list]


def transcribe(kind, api_base):
    arguments = dict(model="openai/whisper-1", file=("a.wav", b"RIFF0000WAVE"), api_base=api_base,
                     api_key="sk-test", usage_metadata=USAGE_METADATA)
    if kind == "sync":
        return litellm.transcription(**arguments)
    return asyncio.run(litellm.atranscription(**arguments))


@pytest.mark.parametrize("kind", ["sync", "async"])
def test_a_litellm_transcription_with_the_openai_integration_records_the_callers_attribution(
        kind, openai_integration, provider, revenium):
    api_base, requests = provider

    transcribe(kind, api_base)

    records = audio_records(revenium)
    assert len(records) == 1, records
    record = records[0]
    assert (record.get("subscriber") or {}).get("email") == CANARY_EMAIL
    assert record.get("organization_name") == "ORGCANARY"
    assert record.get("trace_id") == "trace-canary"
    assert len(requests) == 1
    _path, body = requests[0]
    assert b"usage_metadata" not in body
    assert CANARY_EMAIL.encode() not in body


class _RecordingStub:
    """Stands in for LiteLLM's transcription, recording what the call saw."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append({"kwargs": dict(kwargs), "injected": get_injected_metadata()})
        return "transcript"


def wrapped_like_litellm_transcription(stub):
    return wrapt.FunctionWrapper(stub, litellm.transcription._self_wrapper)


@pytest.fixture
def outside_scope():
    from revenium_middleware._core.context import replaced_injected_metadata_scope

    with replaced_injected_metadata_scope(OUTSIDE_METADATA):
        yield OUTSIDE_METADATA


def assert_unchanged_call(stub, hook_spy, outside):
    assert hook_spy == []
    assert len(stub.calls) == 1
    assert stub.calls[0]["injected"] == outside
    assert "usage_metadata" not in stub.calls[0]["kwargs"]


def test_a_litellm_transcription_without_the_openai_integration_changes_nothing(
        monkeypatch, hook_spy, outside_scope):
    monkeypatch.delitem(sys.modules, OPENAI_INTEGRATION, raising=False)
    stub = _RecordingStub()

    wrapped_like_litellm_transcription(stub)(model="openai/whisper-1", usage_metadata=USAGE_METADATA)

    assert_unchanged_call(stub, hook_spy, outside_scope)


def test_a_gateway_transcription_changes_nothing(openai_integration, hook_spy, outside_scope):
    stub = _RecordingStub()

    wrapped_like_litellm_transcription(stub)(model="openai/whisper-1", usage_metadata=USAGE_METADATA,
                                             proxy_server_request={"url": "http://gateway/v1/audio/transcriptions"})

    assert_unchanged_call(stub, hook_spy, outside_scope)


def test_a_litellm_transcription_given_no_metadata_runs_no_hook(openai_integration, hook_spy, outside_scope):
    stub = _RecordingStub()

    wrapped_like_litellm_transcription(stub)(model="openai/whisper-1")

    assert_unchanged_call(stub, hook_spy, outside_scope)
