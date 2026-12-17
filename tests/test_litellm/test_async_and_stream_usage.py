"""LiteLLM client metering: async calls, streams that did not request usage, and exactly-once."""
import asyncio
import contextvars
import gc
import importlib.metadata
import json
import logging
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("litellm")

import httpx  # noqa: E402
import litellm  # noqa: E402
import openai  # noqa: E402
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper  # noqa: E402
from litellm.utils import TextCompletionStreamWrapper  # noqa: E402
from litellm.types.utils import TextCompletionResponse  # noqa: E402

import revenium_middleware.openai  # noqa: E402,F401
import revenium_middleware.perplexity  # noqa: E402,F401
from revenium_middleware._core import metering_pool  # noqa: E402
from revenium_middleware._core.patch_registry import is_patched  # noqa: E402
from revenium_middleware.litellm.client import middleware as mw  # noqa: E402

from . import fake_openai_upstream  # noqa: E402

MODEL = "gpt-4o-mini"
PROVIDER_WITHOUT_STREAM_OPTIONS = "anthropic/claude-sonnet-4-5"
EMBEDDING_MODEL = "text-embedding-3-small"
MESSAGES = [{"role": "user", "content": "hi there"}]


def completion_kwargs(**extra):
    return {"model": MODEL, "messages": MESSAGES, "mock_response": "hello world", **extra}


def embedding_kwargs():
    return {"model": EMBEDDING_MODEL, "input": ["hi there"], "mock_response": [0.1, 0.2]}


def run_in_own_thread(coro):
    thread = threading.Thread(target=asyncio.run, args=(coro,))
    thread.start()
    thread.join()
    return thread


@pytest.fixture
def payloads():
    recorded = []
    with patch.object(mw, "run_async_in_thread", side_effect=run_in_own_thread), \
            patch.object(mw, "submit_ai_event", side_effect=lambda op, args, **kwargs: recorded.append(args)):
        yield recorded


@pytest.fixture
def warned_once_reset(monkeypatch):
    monkeypatch.setattr(mw, "_stream_without_usage_warned", False)


def assert_one_metered_call(payloads, operation_type="CHAT", streamed=False):
    assert len(payloads) == 1, payloads
    payload = payloads[0]
    assert payload["operation_type"] == operation_type
    assert payload["is_streamed"] is streamed
    assert payload["input_token_count"] > 0
    if operation_type == "CHAT":
        assert payload["output_token_count"] > 0
    return payload


def error_records(caplog):
    return [r for r in caplog.records if r.levelno >= logging.ERROR]


def warnings_about_missing_usage(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING and "without reporting usage" in r.message]


async def drain(stream):
    return [chunk async for chunk in stream]


OPENAI_SDK_MODEL = "openai/gpt-4.1-nano"
ORGANIZATION = "AcmeCorp"
# Long enough for the metering pool on a loaded CI runner; a passing run
# returns as soon as the expected rows land.
ROW_TIMEOUT_SECONDS = 15.0
# A second row from another wrapper can trail the one the test waits for.
TRAILING_ROW_GRACE_SECONDS = 0.5


@pytest.fixture
def openai_compatible_upstream():
    server = fake_openai_upstream.start_upstream()
    yield fake_openai_upstream.api_base(server)
    server.shutdown()
    server.server_close()


def openai_sdk_completion_kwargs(api_base, model=OPENAI_SDK_MODEL, **extra):
    """A LiteLLM call that LiteLLM serves through the OpenAI SDK, which the OpenAI integration patches."""
    return {
        "model": model,
        "messages": MESSAGES,
        "api_base": api_base,
        "api_key": "sk-fake",
        "usage_metadata": {"organization_name": ORGANIZATION},
        **extra,
    }


def sync_openai_sdk_completion(api_base, **extra):
    return litellm.completion(**openai_sdk_completion_kwargs(api_base, **extra))


def async_openai_sdk_completion(api_base, **extra):
    return asyncio.run(litellm.acompletion(**openai_sdk_completion_kwargs(api_base, **extra)))


def rows_once_settled(mock_revenium_client, expected_count=1):
    def rows():
        return [call.kwargs for call in mock_revenium_client.ai.create_completion.call_args_list]

    deadline = time.monotonic() + ROW_TIMEOUT_SECONDS
    while time.monotonic() < deadline and len(rows()) < expected_count:
        metering_pool.wait_until_idle(0.5)
        time.sleep(0.05)
    time.sleep(TRAILING_ROW_GRACE_SECONDS)
    metering_pool.wait_until_idle(ROW_TIMEOUT_SECONDS)
    return rows()


class TestAsyncCompletion:
    def test_non_streamed_acompletion_meters_once(self, payloads):
        asyncio.run(litellm.acompletion(**completion_kwargs()))

        assert_one_metered_call(payloads)

    def test_streamed_acompletion_with_usage_meters_once_and_keeps_the_usage_chunk(self, payloads):
        async def call():
            stream = await litellm.acompletion(**completion_kwargs(stream=True, stream_options={"include_usage": True}))
            return await drain(stream)

        chunks = asyncio.run(call())

        assert_one_metered_call(payloads, streamed=True)
        assert getattr(chunks[-1], "usage", None) is not None

    def test_streamed_acompletion_without_usage_meters_once_and_hides_the_usage_chunk(self, payloads, caplog):
        async def call():
            stream = await litellm.acompletion(**completion_kwargs(stream=True))
            return await drain(stream)

        with caplog.at_level(logging.DEBUG):
            chunks = asyncio.run(call())

        assert_one_metered_call(payloads, streamed=True)
        assert all(getattr(chunk, "usage", None) is None for chunk in chunks)
        assert error_records(caplog) == []

    def test_async_stream_is_still_a_litellm_stream(self, payloads):
        async def call():
            stream = await litellm.acompletion(**completion_kwargs(stream=True))
            is_litellm_stream = isinstance(stream, CustomStreamWrapper)
            await drain(stream)
            return is_litellm_stream

        assert asyncio.run(call()) is True

    def test_async_stream_closed_early_meters_once(self, payloads):
        async def call():
            stream = await litellm.acompletion(**completion_kwargs(stream=True))
            await stream.__anext__()
            await stream.aclose()

        asyncio.run(call())
        gc.collect()

        assert len(payloads) == 1
        assert payloads[0]["is_streamed"] is True

    def test_atext_completion_and_acompletion_with_retries_meter_once_each(self, payloads):
        asyncio.run(litellm.atext_completion(model=MODEL, prompt="hi there", mock_response="hello world"))
        assert_one_metered_call(payloads)
        payloads.clear()

        asyncio.run(litellm.acompletion_with_retries(**completion_kwargs()))
        assert_one_metered_call(payloads)


class TestStreamWithoutRequestedUsage:
    def test_sync_stream_meters_once_from_the_requested_usage_without_error_logs(self, payloads, caplog):
        with caplog.at_level(logging.DEBUG):
            chunks = list(litellm.completion(**completion_kwargs(stream=True)))

        assert_one_metered_call(payloads, streamed=True)
        assert all(getattr(chunk, "usage", None) is None for chunk in chunks)
        assert error_records(caplog) == []

    def test_caller_sees_the_same_chunks_as_without_the_middleware(self, payloads):
        chunks = list(litellm.completion(**completion_kwargs(stream=True)))

        texts = [chunk.choices[0].delta.content for chunk in chunks]
        assert texts == ["hel", "lo ", "wor", "ld", None]
        assert chunks[-1].choices[0].finish_reason == "stop"

    def test_usage_is_requested_and_the_callers_own_stream_options_are_kept(self, payloads):
        wrapped = MagicMock(return_value=iter([]))

        mw.completion_wrapper(wrapped, None, (), {"model": MODEL, "stream": True, "stream_options": {"x": 1}})

        assert wrapped.call_args.kwargs["stream_options"] == {"x": 1, "include_usage": True}

    def test_non_streamed_call_is_sent_unchanged(self, payloads):
        wrapped = MagicMock(return_value=SimpleNamespace(id="x", usage=None))

        mw.completion_wrapper(wrapped, None, (), {"model": MODEL})

        assert "stream_options" not in wrapped.call_args.kwargs

    def test_stream_that_ends_without_usage_emits_nothing_and_warns_once(self, payloads, caplog, warned_once_reset):
        chunk = SimpleNamespace(id="x", choices=[])

        with caplog.at_level(logging.DEBUG):
            for _ in range(2):
                wrapped = MagicMock(return_value=iter([chunk, chunk]))
                list(mw.completion_wrapper(wrapped, None, (), {"model": MODEL, "stream": True}))

        assert payloads == []
        assert error_records(caplog) == []
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "without reporting usage" in r.message]
        assert len(warnings) == 1

    def test_metering_a_response_without_usage_never_raises(self, payloads):
        mw.handle_response(SimpleNamespace(id="x", model=MODEL), mw.datetime.datetime.now(mw.datetime.timezone.utc),
                           {}, True)

        assert payloads[0]["input_token_count"] == 0


class TestExactlyOnce:
    def test_completion_meters_once(self, payloads):
        litellm.completion(**completion_kwargs())

        assert_one_metered_call(payloads)

    def test_sync_stream_with_usage_meters_once(self, payloads):
        list(litellm.completion(**completion_kwargs(stream=True, stream_options={"include_usage": True})))

        assert_one_metered_call(payloads, streamed=True)

    def test_batch_completion_meters_once(self, payloads):
        litellm.batch_completion(model=MODEL, messages=[MESSAGES], mock_response="hello world")

        assert_one_metered_call(payloads)

    def test_text_completion_meters_once(self, payloads):
        litellm.text_completion(model=MODEL, prompt="hi there", mock_response="hello world")

        assert_one_metered_call(payloads)

    def test_completion_with_retries_meters_once(self, payloads):
        litellm.completion_with_retries(**completion_kwargs())

        assert_one_metered_call(payloads)

    def test_completion_with_retries_over_the_wrapped_completion_meters_once(self, payloads):
        litellm.completion_with_retries(**completion_kwargs(), original_function=litellm.completion)

        assert_one_metered_call(payloads)

    def test_responses_is_not_metered(self, payloads):
        litellm.responses(model=MODEL, input="hi there", mock_response="hello world")

        assert payloads == []

    @pytest.mark.parametrize("call", [sync_openai_sdk_completion, async_openai_sdk_completion], ids=["sync", "async"])
    def test_a_call_served_through_the_openai_sdk_is_recorded_once_with_the_callers_metadata(
        self, call, openai_compatible_upstream, mock_revenium_client
    ):
        call(api_base=openai_compatible_upstream)

        rows = rows_once_settled(mock_revenium_client)
        assert [(row["provider"], row.get("organization_name")) for row in rows] == [("OPENAI", ORGANIZATION)]

    def test_a_stream_served_through_the_openai_sdk_reaches_the_caller_and_is_recorded_once(
        self, openai_compatible_upstream, mock_revenium_client
    ):
        stream = sync_openai_sdk_completion(api_base=openai_compatible_upstream, stream=True)

        assert "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices) == "hi"
        rows = rows_once_settled(mock_revenium_client)
        assert [(row["provider"], row.get("organization_name")) for row in rows] == [("OPENAI", ORGANIZATION)]

    def test_a_perplexity_call_served_through_the_openai_sdk_is_recorded_once_with_the_callers_metadata(
        self, openai_compatible_upstream, mock_revenium_client
    ):
        sync_openai_sdk_completion(model="perplexity/sonar", api_base=openai_compatible_upstream + "/perplexity")

        rows = rows_once_settled(mock_revenium_client)
        assert [(row["provider"], row.get("organization_name")) for row in rows] == [("PERPLEXITY", ORGANIZATION)]

    @pytest.mark.parametrize("model, upstream_path, patch_path", [
        pytest.param(OPENAI_SDK_MODEL, "", "openai.resources.chat.completions.Completions.create", id="openai"),
        pytest.param("perplexity/sonar", "/perplexity",
                     "perplexity:openai.resources.chat.completions.Completions.create", id="perplexity"),
    ])
    @pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
    @pytest.mark.parametrize("entry_point", ["completion", "acompletion"])
    def test_a_proxied_call_served_through_the_openai_sdk_leaves_no_openai_row(
        self, entry_point, stream, model, upstream_path, patch_path, openai_compatible_upstream,
        mock_revenium_client, monkeypatch
    ):
        """The gateway meters a proxied call itself, so the OpenAI and Perplexity
        integrations patched under LiteLLM's OpenAI SDK call stand aside (BACK-4249)."""
        monkeypatch.setattr(mw, "proxy_meters_request", lambda kwargs: True)
        served = []
        serve = fake_openai_upstream._Handler.do_POST

        def counted(handler):
            served.append(handler.path)
            serve(handler)

        monkeypatch.setattr(fake_openai_upstream._Handler, "do_POST", counted)
        kwargs = openai_sdk_completion_kwargs(
            openai_compatible_upstream + upstream_path, model=model, stream=stream,
            proxy_server_request={"url": "http://proxy/v1/chat/completions", "body": {}}, metadata={})

        if entry_point == "completion":
            response = litellm.completion(**kwargs)
            if stream:
                list(response)
        else:
            async def call():
                response = await litellm.acompletion(**kwargs)
                if stream:
                    await drain(response)
            asyncio.run(call())

        assert is_patched(patch_path)
        assert len(served) == 1
        assert rows_once_settled(mock_revenium_client, expected_count=0) == []

    def test_an_openai_call_from_a_context_copied_during_a_litellm_call_is_metered_after_it_returns(
        self, openai_compatible_upstream, mock_revenium_client
    ):
        """An async LiteLLM success callback runs in a task that copies the
        call's context, so a call it makes after the LiteLLM call returned is
        its own and must be metered."""
        copied_contexts = []

        def copying_entry_point(*args, **kwargs):
            copied_contexts.append(contextvars.copy_context())
            return litellm.completion.__wrapped__(*args, **kwargs)

        mw.completion_wrapper(copying_entry_point, None, (), completion_kwargs())
        openai_client = openai.OpenAI(base_url=openai_compatible_upstream, api_key="sk-fake")
        copied_contexts[0].run(openai_client.chat.completions.create, model="gpt-4.1-nano", messages=MESSAGES)

        rows = rows_once_settled(mock_revenium_client, expected_count=2)
        assert sorted(row["model_source"] for row in rows) == ["LITELLM", "OPENAI"]


class TestEmbedding:
    def test_embedding_meters_once_as_embed(self, payloads):
        litellm.embedding(**embedding_kwargs())

        payload = assert_one_metered_call(payloads, operation_type="EMBED")
        assert payload["model"] == EMBEDDING_MODEL
        assert payload["output_token_count"] == 0

    def test_aembedding_meters_once_as_embed(self, payloads):
        asyncio.run(litellm.aembedding(**embedding_kwargs()))

        assert_one_metered_call(payloads, operation_type="EMBED")


class TestStreamUsageIsRequestedForEveryProvider:
    def test_an_anthropic_stream_gets_the_option(self, payloads):
        wrapped = MagicMock(return_value=iter([]))

        mw.completion_wrapper(wrapped, None, (), {"model": PROVIDER_WITHOUT_STREAM_OPTIONS, "stream": True})

        assert wrapped.call_args.kwargs["stream_options"] == {"include_usage": True}

    def test_an_anthropic_stream_meters_from_the_appended_usage_chunk(self, payloads, caplog):
        with caplog.at_level(logging.DEBUG):
            chunks = list(litellm.completion(
                model=PROVIDER_WITHOUT_STREAM_OPTIONS, messages=MESSAGES, mock_response="hello world", stream=True))

        assert [chunk.choices[0].delta.content for chunk in chunks][:4] == ["hel", "lo ", "wor", "ld"]
        assert all(getattr(chunk, "usage", None) is None for chunk in chunks)
        assert_one_metered_call(payloads, streamed=True)
        assert error_records(caplog) == []

    def test_a_stream_without_a_usage_chunk_is_metered_from_the_usage_litellm_attaches(self, payloads):
        final = SimpleNamespace(id="msg_1", model="claude-sonnet-4-5", choices=[],
                                _hidden_params={"usage": SimpleNamespace(prompt_tokens=11, completion_tokens=7)})
        wrapped = MagicMock(return_value=iter([SimpleNamespace(id="msg_1", choices=[], _hidden_params={}), final]))

        list(mw.completion_wrapper(wrapped, None, (), {"model": PROVIDER_WITHOUT_STREAM_OPTIONS, "stream": True}))

        assert len(payloads) == 1
        assert (payloads[0]["input_token_count"], payloads[0]["output_token_count"]) == (11, 7)

    def test_all_zero_attached_usage_counts_as_none(self, payloads, caplog, warned_once_reset):
        final = SimpleNamespace(id="msg_1", choices=[],
                                _hidden_params={"usage": SimpleNamespace(prompt_tokens=0, completion_tokens=0)})
        wrapped = MagicMock(return_value=iter([final]))

        with caplog.at_level(logging.DEBUG):
            list(mw.completion_wrapper(wrapped, None, (), {"model": MODEL, "stream": True}))

        assert payloads == []
        assert len(warnings_about_missing_usage(caplog)) == 1


LITELLM_VERSION = tuple(int(part) for part in re.findall(r"\d+", importlib.metadata.version("litellm"))[:3])
TEXT_COMPLETION_DROPS_OPTIONS_FROM = (1, 55, 4)
REFUSAL_MESSAGE = "stream_options is not supported"
DROP_STREAM_OPTIONS = {"additional_drop_params": ["stream_options"]}
TOKEN_COUNTER_MODEL = OPENAI_SDK_MODEL.partition("/")[2]
ENTRY_POINTS = ["completion", "acompletion", "text_completion"]
ENTRY_POINTS_THAT_HONOUR_DROP_PARAMS = [
    "completion",
    "acompletion",
    pytest.param("text_completion", marks=pytest.mark.skipif(
        LITELLM_VERSION < TEXT_COMPLETION_DROPS_OPTIONS_FROM,
        reason="text_completion honours additional_drop_params from litellm 1.55.4")),
]


def streamed_text(chunks):
    return "".join(
        getattr(chunk.choices[0], "text", None) or getattr(getattr(chunk.choices[0], "delta", None), "content", None)
        or "" for chunk in chunks if getattr(chunk, "choices", None))


def stream_through_litellm(entry_point, api_base, **extra):
    kwargs = {"model": OPENAI_SDK_MODEL, "api_base": api_base, "api_key": "sk-fake", "stream": True, **extra}
    if entry_point == "completion":
        return streamed_text(litellm.completion(messages=MESSAGES, **kwargs))
    if entry_point == "text_completion":
        return streamed_text(litellm.text_completion(prompt="hi there", **kwargs))

    async def consume():
        return streamed_text(await drain(await litellm.acompletion(messages=MESSAGES, **kwargs)))

    return asyncio.run(consume())


class TestAServerThatRefusesStreamOptions:
    """An OpenAI-compatible server that answers HTTP 400 to any request carrying stream_options."""

    @pytest.fixture
    def refusing_upstream(self, openai_compatible_upstream, monkeypatch):
        requests = []

        def refuse_stream_options(handler):
            body = json.loads(handler.rfile.read(int(handler.headers.get("content-length", 0))) or b"{}")
            requests.append(body)
            if "stream_options" in body:
                error = {"error": {"message": REFUSAL_MESSAGE, "type": "invalid_request_error", "code": None}}
                handler._send("application/json", json.dumps(error).encode(), status=400)
            elif handler.path.endswith("/chat/completions"):
                handler._send("text/event-stream", fake_openai_upstream._stream_events("chatcmpl-refusing", False))
            else:
                handler._send("text/event-stream", fake_openai_upstream._text_stream_events("cmpl-refusing"))

        monkeypatch.setattr(fake_openai_upstream._Handler, "do_POST", refuse_stream_options)
        return openai_compatible_upstream, requests

    @pytest.mark.parametrize("entry_point", ENTRY_POINTS_THAT_HONOUR_DROP_PARAMS)
    def test_additional_drop_params_keeps_the_option_off_the_wire_and_the_call_is_recorded_once(
        self, entry_point, refusing_upstream, payloads
    ):
        api_base, requests = refusing_upstream

        reply = stream_through_litellm(entry_point, api_base, **DROP_STREAM_OPTIONS)

        assert reply == "hi"
        assert requests
        assert all("stream_options" not in request for request in requests)
        assert len(payloads) == 1, payloads
        record = payloads[0]
        assert record["is_streamed"] is True
        assert record["stop_reason"] != "ERROR"
        assert (record["input_token_count"], record["output_token_count"]) == (
            litellm.token_counter(model=TOKEN_COUNTER_MODEL, messages=MESSAGES),
            litellm.token_counter(model=TOKEN_COUNTER_MODEL, text="hi"),
        )

    @pytest.mark.parametrize("entry_point", ENTRY_POINTS)
    def test_without_it_the_call_fails_and_is_recorded_once_as_an_error_with_no_tokens(
        self, entry_point, refusing_upstream, payloads
    ):
        api_base, requests = refusing_upstream

        with pytest.raises(litellm.BadRequestError, match=REFUSAL_MESSAGE):
            stream_through_litellm(entry_point, api_base)

        assert requests
        assert all(request["stream_options"] == {"include_usage": True} for request in requests)
        assert len(payloads) == 1, payloads
        record = payloads[0]
        assert record["stop_reason"] == "ERROR"
        assert (record["input_token_count"], record["output_token_count"], record["total_token_count"]) == (0, 0, 0)


LEGACY_TEXT_COMPLETION_MODEL = "openai/gpt-3.5-turbo-instruct"
LEGACY_TEXT_COMPLETION_PROMPT = "hi there"


class TestALegacyTextCompletionStream:
    """A streamed ``text_completion`` LiteLLM sends to the legacy ``/completions`` route.

    The provider sends its usage in a chunk of its own after the finish chunk.
    LiteLLM below 1.63.12 (measured on 1.53.1) stops reading the stream at that
    chunk and fills its usage chunk with its own estimate instead.
    """

    @pytest.fixture
    def legacy_upstream(self, openai_compatible_upstream, monkeypatch):
        served = {"usage": fake_openai_upstream.USAGE, "requests": []}

        def serve_text_stream(handler):
            body = json.loads(handler.rfile.read(int(handler.headers.get("content-length", 0))) or b"{}")
            served["requests"].append((handler.path, body.get("stream_options")))
            usage = served["usage"] if (body.get("stream_options") or {}).get("include_usage") else None
            handler._send("text/event-stream", fake_openai_upstream._text_stream_events("cmpl-legacy", usage))

        monkeypatch.setattr(fake_openai_upstream._Handler, "do_POST", serve_text_stream)
        return openai_compatible_upstream, served

    @staticmethod
    def streamed_text_completion(api_base):
        return streamed_text(litellm.text_completion(
            model=LEGACY_TEXT_COMPLETION_MODEL, prompt=LEGACY_TEXT_COMPLETION_PROMPT, api_base=api_base,
            api_key="sk-fake", stream=True))

    @staticmethod
    def recorded_counts(payloads):
        assert len(payloads) == 1, payloads
        record = payloads[0]
        assert record["is_streamed"] is True
        return record["input_token_count"], record["output_token_count"], record["total_token_count"]

    def test_the_providers_counts_are_recorded(self, legacy_upstream, payloads):
        api_base, served = legacy_upstream

        reply = self.streamed_text_completion(api_base)

        assert reply == "hi"
        assert [path for path, _ in served["requests"]] == ["/v1/completions"]
        usage = fake_openai_upstream.USAGE
        assert self.recorded_counts(payloads) == (
            usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"])

    def test_without_the_providers_counts_litellms_estimate_is_recorded(self, legacy_upstream, payloads):
        api_base, served = legacy_upstream
        served["usage"] = None
        token_counter_model = LEGACY_TEXT_COMPLETION_MODEL.partition("/")[2]
        estimated_input = litellm.token_counter(
            model=token_counter_model, messages=[{"role": "user", "content": LEGACY_TEXT_COMPLETION_PROMPT}])
        estimated_output = litellm.token_counter(model=token_counter_model, text="hi", count_response_tokens=True)

        reply = self.streamed_text_completion(api_base)

        assert reply == "hi"
        assert self.recorded_counts(payloads) == (
            estimated_input, estimated_output, estimated_input + estimated_output)


PARSER_PATCH_KEY = "litellm.CustomStreamWrapper.handle_openai_text_completion_chunk"
SERVER_COUNTS = SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10)
LITELLM_ESTIMATE = SimpleNamespace(prompt_tokens=9, completion_tokens=1, total_tokens=10)


class TestTheServersCountsOverLiteLLMsEstimate:
    """The stream a LiteLLM below 1.63.12 hands back, on any LiteLLM: the server's usage chunk
    goes through LiteLLM's legacy text-completion parser, and the usage chunk LiteLLM then
    yields holds its own estimate."""

    @staticmethod
    def parser():
        return CustomStreamWrapper(completion_stream=iter([]), model=MODEL, logging_obj=MagicMock(),
                                   custom_llm_provider="text-completion-openai")

    @staticmethod
    def text_chunk(text, finish_reason=None):
        return SimpleNamespace(id="cmpl-1", model=MODEL, usage=None,
                               choices=[SimpleNamespace(text=text, finish_reason=finish_reason, index=0)])

    @classmethod
    def chunks_after_parsing(cls, parser):
        yield cls.text_chunk("hi")
        parser.handle_openai_text_completion_chunk(SimpleNamespace(choices=[], usage=SERVER_COUNTS))
        yield cls.text_chunk("", finish_reason="stop")
        yield SimpleNamespace(id="cmpl-1", model=MODEL, choices=[], usage=LITELLM_ESTIMATE)

    @classmethod
    async def async_chunks_after_parsing(cls, parser):
        for chunk in cls.chunks_after_parsing(parser):
            yield chunk

    @staticmethod
    def request():
        return {"model": MODEL, "prompt": "hi there", "stream": True}

    @staticmethod
    def recorded_counts(payloads):
        assert len(payloads) == 1, payloads
        return payloads[0]["input_token_count"], payloads[0]["output_token_count"]

    def test_the_parser_litellm_uses_is_watched(self):
        assert hasattr(CustomStreamWrapper, "handle_openai_text_completion_chunk")
        assert is_patched(PARSER_PATCH_KEY)

    def test_a_sync_stream_records_the_servers_counts(self, payloads):
        parser = self.parser()

        def text_completion(**_kwargs):
            return self.chunks_after_parsing(parser)

        list(mw.completion_wrapper(text_completion, None, (), self.request()))

        assert self.recorded_counts(payloads) == (SERVER_COUNTS.prompt_tokens, SERVER_COUNTS.completion_tokens)

    def test_an_async_stream_records_the_servers_counts(self, payloads):
        parser = self.parser()

        async def atext_completion(**_kwargs):
            return self.async_chunks_after_parsing(parser)

        async def consume():
            return await drain(await mw.acompletion_wrapper(atext_completion, None, (), self.request()))

        asyncio.run(consume())

        assert self.recorded_counts(payloads) == (SERVER_COUNTS.prompt_tokens, SERVER_COUNTS.completion_tokens)

    def test_a_parse_between_two_reads_of_the_stream_is_not_kept(self, payloads):
        parser = self.parser()

        def text_completion(**_kwargs):
            yield self.text_chunk("hi")
            yield self.text_chunk("", finish_reason="stop")
            yield SimpleNamespace(id="cmpl-1", model=MODEL, choices=[], usage=LITELLM_ESTIMATE)

        stream = mw.completion_wrapper(text_completion, None, (), self.request())
        next(stream)
        parser.handle_openai_text_completion_chunk(SimpleNamespace(choices=[], usage=SERVER_COUNTS))
        list(stream)

        assert self.recorded_counts(payloads) == (LITELLM_ESTIMATE.prompt_tokens, LITELLM_ESTIMATE.completion_tokens)


class TestInjectedUsageChunkHiding:
    NOW = mw.datetime.datetime.now(mw.datetime.timezone.utc)
    USAGE = SimpleNamespace(prompt_tokens=11, completion_tokens=7)

    def stream(self, chunks):
        return list(mw.handle_streaming_response(iter(chunks), self.NOW, {}, caller_requested_usage=False))

    def test_a_usage_only_chunk_is_hidden(self, payloads):
        usage_only = SimpleNamespace(id="c1", choices=[SimpleNamespace(delta=SimpleNamespace(content=None),
                                                                       finish_reason=None)], usage=self.USAGE)

        assert self.stream([usage_only]) == []
        assert len(payloads) == 1

    def test_a_chunk_with_usage_and_content_reaches_the_caller_with_its_usage(self, payloads):
        both = SimpleNamespace(id="c1", choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"),
                                                                 finish_reason=None)], usage=self.USAGE)

        received = self.stream([both])

        assert received == [both]
        assert received[0].usage is self.USAGE
        assert (payloads[0]["input_token_count"], payloads[0]["output_token_count"]) == (11, 7)

    def test_a_chunk_with_usage_and_a_finish_reason_reaches_the_caller(self, payloads):
        final = SimpleNamespace(id="c1", choices=[{"delta": {}, "finish_reason": "stop"}], usage=self.USAGE)

        assert self.stream([final]) == [final]


class TestAStreamWhoseUsageTheProxyStrips:
    """A default LiteLLM proxy asks the provider for usage on a streamed call
    the caller sent without stream_options, and marks the call so the usage
    chunk never reaches the caller (litellm.proxy.common_request_processing)."""

    PROXY_STRIPPED_USAGE = {"stream_options": {"include_usage": True}, "_litellm_strip_stream_usage": True}

    def streamed_text_completion(self, api_base):
        async def consume():
            stream = await litellm.atext_completion(
                model="hosted_vllm/back-5577-model", prompt="hi", api_base=api_base, api_key="sk-fake", stream=True,
                proxy_server_request={"url": "http://proxy/v1/completions", "body": {}},
                **self.PROXY_STRIPPED_USAGE)
            return await drain(stream)

        return asyncio.run(consume())

    def test_a_streamed_text_completion_is_metered_from_the_usage_the_proxy_asked_for(
            self, openai_compatible_upstream, payloads):
        self.streamed_text_completion(openai_compatible_upstream)

        payload = assert_one_metered_call(payloads, streamed=True)
        assert (payload["input_token_count"], payload["output_token_count"]) == (
            fake_openai_upstream.USAGE["prompt_tokens"], fake_openai_upstream.USAGE["completion_tokens"])

    def test_the_caller_still_receives_no_usage_chunk(self, openai_compatible_upstream, payloads):
        chunks = self.streamed_text_completion(openai_compatible_upstream)

        assert chunks
        assert [chunk for chunk in chunks if getattr(chunk, "usage", None)] == []


class TestFailingUnderlyingClose:
    NOW = mw.datetime.datetime.now(mw.datetime.timezone.utc)

    class SyncStream:
        def __init__(self):
            self.chunks = iter([SimpleNamespace(id="c1", choices=[])])

        def __next__(self):
            return next(self.chunks)

        def close(self):
            raise RuntimeError("transport already gone")

    class AsyncStream:
        def __init__(self):
            self.chunks = iter([SimpleNamespace(id="c1", choices=[])])

        async def __anext__(self):
            try:
                return next(self.chunks)
            except StopIteration:
                raise StopAsyncIteration

        async def aclose(self):
            raise RuntimeError("transport already gone")

    def test_close_does_not_raise_and_still_meters_once(self, payloads):
        stream = mw.handle_streaming_response(self.SyncStream(), self.NOW, {})
        next(stream)

        stream.close()

        assert len(payloads) == 1

    def test_aclose_does_not_raise_and_still_meters_once(self, payloads):
        async def call():
            stream = mw.handle_streaming_response(self.AsyncStream(), self.NOW, {})
            await stream.__anext__()
            await stream.aclose()

        asyncio.run(call())

        assert len(payloads) == 1


class TestSelectivePassThrough:
    """Selective metering on, outside @revenium_meter (BACK-3991)."""

    WRAPPERS = {
        "completion": (mw.completion_wrapper, False),
        "acompletion": (mw.acompletion_wrapper, True),
        "embedding": (mw.embedding_wrapper, False),
        "aembedding": (mw.aembedding_wrapper, True),
    }

    METADATA = {"organizationName": "AcmeCorp", "subscriber": {"email": "dev@acme.example"}}

    @pytest.mark.parametrize("usage_metadata", [METADATA, None], ids=["metadata", "none"])
    @pytest.mark.parametrize("entry_point", list(WRAPPERS))
    def test_selective_pass_through_drops_usage_metadata(self, entry_point, usage_metadata, monkeypatch, payloads):
        monkeypatch.setenv("REVENIUM_SELECTIVE_METERING", "true")
        wrapper, is_async = self.WRAPPERS[entry_point]
        seen = []

        def wrapped(*_args, **kwargs):
            seen.append(kwargs)
            return "provider response"

        async def awrapped(*args, **kwargs):
            return wrapped(*args, **kwargs)

        result = wrapper(awrapped if is_async else wrapped, None, (), {"model": MODEL, "usage_metadata": usage_metadata})
        if is_async:
            result = asyncio.run(result)

        assert result == "provider response"
        assert seen == [{"model": MODEL}]
        assert payloads == []


class TestRefusedCompletion:
    """BACK-4239: a failed LiteLLM client call sends one ERROR record."""

    @staticmethod
    def assert_one_error_record(payloads, *, streamed):
        assert len(payloads) == 1, payloads
        record = payloads[0]
        assert record["stop_reason"] == "ERROR"
        assert (record["input_token_count"], record["output_token_count"], record["total_token_count"]) == (0, 0, 0)
        assert record["model"] == MODEL
        assert record["is_streamed"] is streamed
        return record

    @pytest.mark.parametrize("call", [
        pytest.param(lambda: litellm.completion(**completion_kwargs(mock_response="litellm.RateLimitError")),
                     id="completion"),
        pytest.param(lambda: asyncio.run(litellm.acompletion(**completion_kwargs(mock_response="litellm.RateLimitError"))),
                     id="acompletion"),
    ])
    def test_refused_completion_sends_one_error_record(self, payloads, call):
        with pytest.raises(litellm.RateLimitError):
            call()

        record = self.assert_one_error_record(payloads, streamed=False)
        assert "RateLimitError" in record["error_reason"]
        assert "HTTP 429" in record["error_reason"]
        assert record.get("error_code") == 429

    @pytest.fixture(params=[
        pytest.param(lambda: litellm.APIConnectionError(message="upstream unreachable", llm_provider="openai", model=MODEL),
                     id="connection_error"),
        pytest.param(lambda: litellm.Timeout(message="upstream timed out", model=MODEL, llm_provider="openai"),
                     id="timeout"),
    ])
    def error(self, request):
        return request.param()

    def assert_no_invented_status(self, payloads, error, *, streamed):
        record = self.assert_one_error_record(payloads, streamed=streamed)
        assert type(error).__name__ in record["error_reason"]
        assert "(HTTP" not in record["error_reason"]
        assert "error_code" not in record

    def test_a_connection_error_sends_no_error_code(self, payloads, error):
        """BACK-4406: LiteLLM gives a connection error a status of 500 that no server answered."""

        def unreachable(*_args, **_kwargs):
            raise error

        with pytest.raises(type(error)):
            mw.completion_wrapper(unreachable, None, (), {"model": MODEL, "messages": MESSAGES})

        self.assert_no_invented_status(payloads, error, streamed=False)

    def test_a_stream_cut_off_by_a_connection_error_sends_no_error_code(self, payloads, error):
        def stream_cut_off_after_one_chunk(*_args, **_kwargs):
            yield litellm.ModelResponseStream(model=MODEL, choices=[
                litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content="hi"))])
            raise error

        stream = mw.completion_wrapper(stream_cut_off_after_one_chunk, None, (),
                                       {"model": MODEL, "messages": MESSAGES, "stream": True})
        with pytest.raises(type(error)):
            list(stream)

        self.assert_no_invented_status(payloads, error, streamed=True)

    def test_stream_failing_before_first_chunk_sends_one_error_record(self, payloads):
        def stream_refused_at_its_first_read(*_args, **_kwargs):
            raise ConnectionError("upstream refused the stream")
            yield  # pragma: no cover

        stream = mw.completion_wrapper(stream_refused_at_its_first_read, None, (),
                                       {"model": MODEL, "messages": MESSAGES, "stream": True})
        with pytest.raises(ConnectionError):
            list(stream)

        record = self.assert_one_error_record(payloads, streamed=True)
        assert "ConnectionError" in record["error_reason"]

    def test_stream_failing_part_way_is_recorded_as_error(self, payloads):
        def stream_cut_off_after_one_chunk(*_args, **_kwargs):
            yield litellm.ModelResponseStream(model=MODEL, choices=[
                litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content="hi"))])
            raise ConnectionError("connection reset mid-stream")

        stream = mw.completion_wrapper(stream_cut_off_after_one_chunk, None, (),
                                       {"model": MODEL, "messages": MESSAGES, "stream": True})
        with pytest.raises(ConnectionError):
            list(stream)

        assert len(payloads) == 1, payloads
        assert payloads[0]["stop_reason"] == "ERROR"
        assert "ConnectionError" in payloads[0]["error_reason"]

    def test_stream_failing_after_hidden_usage_records_those_tokens(self, payloads):
        chunk = litellm.ModelResponseStream(model=MODEL, choices=[
            litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content="hi"))])
        chunk._hidden_params["usage"] = litellm.Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18)

        def stream_cut_off_after_a_chunk_carrying_hidden_usage(*_args, **_kwargs):
            yield chunk
            raise ConnectionError("connection reset mid-stream")

        stream = mw.completion_wrapper(stream_cut_off_after_a_chunk_carrying_hidden_usage, None, (),
                                       {"model": MODEL, "messages": MESSAGES, "stream": True})
        with pytest.raises(ConnectionError):
            list(stream)

        assert len(payloads) == 1, payloads
        record = payloads[0]
        assert record["stop_reason"] == "ERROR"
        assert (record["input_token_count"], record["output_token_count"]) == (11, 7)

    def test_a_failing_proxied_stream_raises_the_providers_error(self, payloads, monkeypatch):
        monkeypatch.setattr(mw, "proxy_meters_request", lambda _kwargs: True)

        def stream_cut_off_after_one_chunk(*_args, **_kwargs):
            yield litellm.ModelResponseStream(model=MODEL, choices=[
                litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content="hi"))])
            raise ConnectionError("connection reset mid-stream")

        stream = mw.completion_wrapper(stream_cut_off_after_one_chunk, None, (),
                                       {"model": MODEL, "messages": MESSAGES, "stream": True})
        with pytest.raises(ConnectionError, match="connection reset mid-stream"):
            list(stream)

        assert payloads == []

    def test_a_failing_proxied_async_stream_raises_the_providers_error(self, payloads, monkeypatch):
        monkeypatch.setattr(mw, "proxy_meters_request", lambda _kwargs: True)

        async def stream_cut_off_after_one_chunk():
            yield litellm.ModelResponseStream(model=MODEL, choices=[
                litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content="hi"))])
            raise ConnectionError("connection reset mid-stream")

        async def open_stream(*_args, **_kwargs):
            return stream_cut_off_after_one_chunk()

        async def consume():
            stream = await mw.acompletion_wrapper(open_stream, None, (),
                                                  {"model": MODEL, "messages": MESSAGES, "stream": True})
            return [chunk async for chunk in stream]

        with pytest.raises(ConnectionError, match="connection reset mid-stream"):
            asyncio.run(consume())

        assert payloads == []

    @staticmethod
    def raise_over_an_earlier_attempt(error):
        try:
            raise litellm.InternalServerError(message="first attempt failed", llm_provider="openai", model=MODEL)
        except litellm.InternalServerError:
            raise error

    @staticmethod
    def a_chunk():
        return litellm.ModelResponseStream(model=MODEL, choices=[
            litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content="hi"))])

    @classmethod
    def completion_call(cls, error):
        def fails(*_args, **_kwargs):
            cls.raise_over_an_earlier_attempt(error)

        mw.completion_wrapper(fails, None, (), {"model": MODEL, "messages": MESSAGES})

    @classmethod
    def acompletion_call(cls, error):
        async def fails(*_args, **_kwargs):
            cls.raise_over_an_earlier_attempt(error)

        asyncio.run(mw.acompletion_wrapper(fails, None, (), {"model": MODEL, "messages": MESSAGES}))

    @classmethod
    def stream_call(cls, error):
        def stream_cut_off_after_one_chunk(*_args, **_kwargs):
            yield cls.a_chunk()
            cls.raise_over_an_earlier_attempt(error)

        stream = mw.completion_wrapper(stream_cut_off_after_one_chunk, None, (),
                                       {"model": MODEL, "messages": MESSAGES, "stream": True})
        list(stream)

    @classmethod
    def astream_call(cls, error):
        async def stream_cut_off_after_one_chunk():
            yield cls.a_chunk()
            cls.raise_over_an_earlier_attempt(error)

        async def open_stream(*_args, **_kwargs):
            return stream_cut_off_after_one_chunk()

        async def consume():
            stream = await mw.acompletion_wrapper(open_stream, None, (),
                                                  {"model": MODEL, "messages": MESSAGES, "stream": True})
            return [chunk async for chunk in stream]

        asyncio.run(consume())

    @pytest.mark.parametrize("call, streamed", [
        pytest.param("completion_call", False, id="completion"),
        pytest.param("acompletion_call", False, id="acompletion"),
        pytest.param("stream_call", True, id="stream"),
        pytest.param("astream_call", True, id="astream"),
    ])
    def test_a_non_number_status_over_an_earlier_attempt_raises_the_callers_own_error(self, payloads, call, streamed):
        error = litellm.InternalServerError(message="last attempt failed", llm_provider="openai", model=MODEL)
        error.status_code = {"code": 500}

        with pytest.raises(litellm.InternalServerError) as raised:
            getattr(self, call)(error)

        assert raised.value is error
        record = self.assert_one_error_record(payloads, streamed=streamed)
        assert "error_code" not in record

    def test_an_abandoned_stream_is_not_recorded_as_error(self, payloads):
        stream = litellm.completion(**completion_kwargs(stream=True))
        next(iter(stream))
        stream.close()

        assert len(payloads) == 1, payloads
        assert payloads[0]["stop_reason"] != "ERROR"


class _AlwaysFails(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        self.send_response(500)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"type": "error", "error": {"type": "api_error", "message": "upstream broke"}}')

    def log_message(self, *_args):
        pass


def _answering_with(statuses):
    """A handler that answers its nth request with ``statuses[n]``, the last one
    for every later request; None closes the connection with no answer."""
    served = []

    class AnswersWith(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            status = statuses[min(len(served), len(statuses) - 1)]
            served.append(status)
            if status is None:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            body = b'{"type": "error", "error": {"type": "api_error", "message": "upstream said no"}}'
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    return AnswersWith


@pytest.fixture
def server_answering():
    servers = []

    def start(*statuses):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _answering_with(list(statuses)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def closed_port_base():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def failing_server_base():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AlwaysFails)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def real_litellm_call(model, api_base, *, stream):
    response = litellm.completion(model=model, messages=MESSAGES, api_base=api_base, api_key="sk-fake",
                                  stream=stream, num_retries=0, max_retries=0)
    if stream:
        list(response)


def retried_litellm_call(model, api_base, *, stream):
    response = litellm.completion(model=model, messages=MESSAGES, api_base=api_base, api_key="sk-fake",
                                  stream=stream, num_retries=1)
    if stream:
        list(response)


def the_one_failure_record(payloads):
    assert len(payloads) == 1, payloads
    record = payloads[0]
    assert record["stop_reason"] == "ERROR"
    return record


def assert_recorded_status(payloads, status):
    record = the_one_failure_record(payloads)
    assert record.get("error_code") == status
    assert f"(HTTP {status})" in record["error_reason"]


REAL_PROVIDER_CALLS = [
    pytest.param("openai/gpt-4o-mini", "/v1", False, id="openai"),
    pytest.param("openai/gpt-4o-mini", "/v1", True, id="openai_stream"),
    pytest.param("anthropic/claude-sonnet-4-5", "", False, id="anthropic"),
    pytest.param("anthropic/claude-sonnet-4-5", "", True, id="anthropic_stream"),
]
OPENAI_CALLS = REAL_PROVIDER_CALLS[:2]
ANTHROPIC_CALLS = REAL_PROVIDER_CALLS[2:]


class TestRealLiteLLMProviderFailures:
    """BACK-4406: LiteLLM raises a refused connection on its ``openai/`` and
    ``anthropic/`` providers as an ``InternalServerError`` with status 500."""

    @pytest.mark.parametrize("model, path, stream", REAL_PROVIDER_CALLS)
    def test_a_refused_connection_sends_no_error_code(self, payloads, closed_port_base, model, path, stream):
        with pytest.raises(litellm.InternalServerError):
            real_litellm_call(model, closed_port_base + path, stream=stream)

        assert len(payloads) == 1, payloads
        record = payloads[0]
        assert record["stop_reason"] == "ERROR"
        assert "InternalServerError" in record["error_reason"]
        assert "(HTTP" not in record["error_reason"]
        assert "error_code" not in record

    @pytest.mark.parametrize("model, path, stream", REAL_PROVIDER_CALLS)
    def test_a_500_the_provider_answered_sends_it_as_the_error_code(self, payloads, failing_server_base,
                                                                    model, path, stream):
        with pytest.raises(litellm.InternalServerError):
            real_litellm_call(model, failing_server_base + path, stream=stream)

        assert len(payloads) == 1, payloads
        assert payloads[0]["error_code"] == 500
        assert "(HTTP 500)" in payloads[0]["error_reason"]

    def test_a_500_answered_while_the_caller_handles_a_connection_error_keeps_its_code(
            self, payloads, failing_server_base):
        try:
            raise openai.APIConnectionError(request=httpx.Request("POST", failing_server_base))
        except openai.APIConnectionError:
            with pytest.raises(litellm.InternalServerError):
                real_litellm_call("openai/gpt-4o-mini", failing_server_base + "/v1", stream=False)

        assert len(payloads) == 1, payloads
        assert payloads[0]["error_code"] == 500

    @pytest.mark.parametrize("model, path, stream", ANTHROPIC_CALLS)
    def test_an_anthropic_529_is_sent_as_529(self, payloads, server_answering, model, path, stream):
        with pytest.raises(litellm.InternalServerError):
            real_litellm_call(model, server_answering(529) + path, stream=stream)

        assert_recorded_status(payloads, 529)

    @pytest.mark.parametrize("model, path, stream", OPENAI_CALLS)
    def test_an_openai_route_529_keeps_529(self, payloads, server_answering, model, path, stream):
        with pytest.raises(litellm.APIError):
            real_litellm_call(model, server_answering(529) + path, stream=stream)

        assert_recorded_status(payloads, 529)

    @pytest.mark.parametrize("model, path, stream", REAL_PROVIDER_CALLS)
    def test_a_504_the_provider_answered_is_sent_as_504(self, payloads, server_answering, model, path, stream):
        with pytest.raises(litellm.Timeout):
            real_litellm_call(model, server_answering(504) + path, stream=stream)

        assert_recorded_status(payloads, 504)

    @pytest.mark.parametrize("model, path, stream", REAL_PROVIDER_CALLS)
    def test_a_408_the_provider_answered_is_sent_as_408(self, payloads, server_answering, model, path, stream):
        with pytest.raises(litellm.Timeout):
            real_litellm_call(model, server_answering(408) + path, stream=stream)

        assert_recorded_status(payloads, 408)

    @pytest.mark.parametrize("model, path, stream", REAL_PROVIDER_CALLS)
    def test_a_retry_after_a_dropped_connection_keeps_the_last_attempts_429(
            self, payloads, server_answering, model, path, stream):
        with pytest.raises(litellm.RateLimitError):
            retried_litellm_call(model, server_answering(None, 429) + path, stream=stream)

        assert_recorded_status(payloads, 429)

    @pytest.mark.parametrize("model, path, stream", REAL_PROVIDER_CALLS)
    def test_a_retry_where_no_attempt_was_answered_sends_no_error_code(
            self, payloads, server_answering, model, path, stream):
        with pytest.raises(litellm.InternalServerError):
            retried_litellm_call(model, server_answering(None, None) + path, stream=stream)

        record = the_one_failure_record(payloads)
        assert "error_code" not in record
        assert "(HTTP" not in record["error_reason"]

    @pytest.mark.parametrize("model, path, stream", REAL_PROVIDER_CALLS)
    def test_a_retried_500_keeps_500(self, payloads, server_answering, model, path, stream):
        with pytest.raises(litellm.InternalServerError):
            retried_litellm_call(model, server_answering(500, 500) + path, stream=stream)

        assert_recorded_status(payloads, 500)


class TestATextCompletionAnsweredWithoutAStream:
    """A ``stream`` value other than ``True`` that LiteLLM answers with a plain response, as strict provider paths do."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [1, "true"], ids=["one", "string-true"])
    async def test_a_text_completion_answered_without_a_stream_is_metered_once_as_not_streamed(self, payloads, stream):
        response = await litellm.atext_completion(
            model=MODEL, prompt="hi there", mock_response="hello world", stream=stream)

        assert (isinstance(response, mw._ObservedStream),
                [(payload["middleware_source"], payload["is_streamed"], payload["input_token_count"] > 0,
                  payload["output_token_count"] > 0) for payload in payloads]) == (
            False, [("PYTHON", False, True, True)])


class TestWhatCountsAsAStream:
    """The client wrapper meters a response as a stream only when LiteLLM returned one."""

    @pytest.mark.parametrize("response, is_stream", [
        pytest.param(TextCompletionStreamWrapper(completion_stream=iter([]), model=MODEL), True,
                     id="text-completion-stream"),
        pytest.param(CustomStreamWrapper(completion_stream=iter([]), model=MODEL, logging_obj=MagicMock()), True,
                     id="chat-stream"),
        pytest.param(TextCompletionResponse(), False, id="text-completion-response"),
    ])
    def test_only_a_litellm_stream_is_a_stream(self, response, is_stream):
        assert mw._is_stream(response) is is_stream


runs_deployments_in_turn = pytest.mark.skipif(
    not hasattr(litellm, "acompletion_from_deployments"),
    reason="this LiteLLM has no acompletion_from_deployments",
)
DEPLOYMENT_GROUP = "support-models"
SECOND_MODEL = "gpt-4o"


def deployment(model, answer):
    return {"model": model, "mock_response": answer}


def deployment_down():
    return litellm.InternalServerError(message="deployment down", llm_provider="openai", model=MODEL)


def model_list(*deployments):
    return [{"model_name": DEPLOYMENT_GROUP, "litellm_params": params} for params in deployments]


def recorded_calls(payloads):
    return [(payload["model"], payload["stop_reason"]) for payload in payloads]


@runs_deployments_in_turn
class TestAsyncCompletionOverAModelList:

    def test_the_deployment_that_answers_is_recorded_once(self, payloads):
        response = asyncio.run(litellm.acompletion(
            model=DEPLOYMENT_GROUP, messages=MESSAGES,
            model_list=model_list(deployment(MODEL, "from first"), deployment(SECOND_MODEL, "from second")),
        ))

        assert response.choices[0].message.content == "from first"
        assert recorded_calls(payloads) == [(MODEL, "END")]

    def test_a_fallback_to_the_next_deployment_is_recorded_once(self, payloads):
        response = asyncio.run(litellm.acompletion(
            model=DEPLOYMENT_GROUP, messages=MESSAGES,
            model_list=model_list(deployment(MODEL, deployment_down()), deployment(SECOND_MODEL, "from second")),
        ))

        assert response.choices[0].message.content == "from second"
        assert recorded_calls(payloads) == [(SECOND_MODEL, "END")]

    def test_calling_the_deployment_runner_directly_is_recorded_once(self, payloads):
        response = asyncio.run(litellm.acompletion_from_deployments(
            deployments=[deployment(MODEL, "from first"), deployment(SECOND_MODEL, "from second")],
            request={"messages": MESSAGES}, nested_kwargs={},
        ))

        assert response.choices[0].message.content == "from first"
        assert recorded_calls(payloads) == [(MODEL, "END")]

    def test_a_failed_attempt_through_the_runner_adds_an_error_record_and_no_second_success(self, payloads):
        response = asyncio.run(litellm.acompletion_from_deployments(
            deployments=[deployment(MODEL, deployment_down()), deployment(SECOND_MODEL, "from second")],
            request={"messages": MESSAGES}, nested_kwargs={},
        ))

        assert response.choices[0].message.content == "from second"
        assert recorded_calls(payloads) == [(MODEL, "ERROR"), (SECOND_MODEL, "END")]
        assert payloads[0]["input_token_count"] == 0
