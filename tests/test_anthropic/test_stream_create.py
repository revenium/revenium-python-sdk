"""client.messages.create(stream=True) must not crash and must meter.

The raw-stream form returns anthropic.Stream/AsyncStream (no .usage/.id), which
the create wrappers previously dereferenced unconditionally.
"""
import asyncio
import datetime
import gc
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from revenium_middleware.anthropic import middleware as anthropic_middleware
from revenium_middleware.anthropic.provider import Provider
from revenium_middleware.anthropic.stream_create import (
    StreamUsageState, meter_async_stream_helper_events, meter_stream_helper_events,
)


def _middleware_fn(obj):
    """Return the plain middleware function across wrapt versions.

    Depending on the wrapt version, @wrapt.patch_function_wrapper leaves the
    module-level name as either the patched FunctionWrapper (call it directly
    and you invoke the real Anthropic SDK method; the middleware function
    lives at ._self_wrapper) or the plain wrapper function itself.
    """
    return getattr(obj, "_self_wrapper", obj)


create_wrapper = _middleware_fn(anthropic_middleware.create_wrapper)
async_create_wrapper = _middleware_fn(anthropic_middleware.async_create_wrapper)


def make_events():
    """Minimal raw-stream event sequence as emitted by the Anthropic SDK."""
    return [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                id="msg_stream_1",
                model="claude-sonnet-5",
                usage=SimpleNamespace(
                    input_tokens=12,
                    output_tokens=1,
                    cache_creation_input_tokens=3,
                    cache_read_input_tokens=2,
                ),
            ),
        ),
        SimpleNamespace(
            type="content_block_delta",
            delta=SimpleNamespace(type="text_delta", text="Hello"),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=9),
        ),
        SimpleNamespace(type="message_stop"),
    ]


class FakeStream:
    """Stands in for anthropic.Stream: iterable, context manager, closeable.

    Deliberately has no .usage or .id attribute -- exactly like the real Stream.
    """

    def __init__(self, events):
        self._events = list(events)
        self.closed = False

    def __iter__(self):
        return iter(self._events)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        self.closed = True


class FakeAsyncStream:
    """Stands in for anthropic.AsyncStream. No .usage or .id attribute."""

    def __init__(self, events):
        self._events = list(events)
        self.closed = False

    def __aiter__(self):
        self._it = iter(self._events)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.aclose()
        return False

    async def aclose(self):
        self.closed = True


def stream_kwargs():
    return {
        "messages": [{"role": "user", "content": "Hello"}],
        "model": "claude-sonnet-5",
        "max_tokens": 64,
        "stream": True,
        "usage_metadata": {"trace_id": "trace-stream", "organizationName": "AcmeCorp"},
    }


def run_metering_synchronously(coro_func, *args, **kwargs):
    """Run the metering coroutine to completion on a dedicated thread.

    Mirrors production (_safe_run_async_in_thread dispatches to a thread) and
    works whether or not the caller is already inside an event loop.
    """
    import threading

    thread = threading.Thread(target=lambda: asyncio.run(coro_func(*args, **kwargs)))
    thread.start()
    thread.join(timeout=10)
    return MagicMock()


@patch("revenium_middleware.anthropic.middleware._get_thread_safe_client", return_value=MagicMock())
@patch("revenium_middleware.anthropic.middleware.submit_ai_event", return_value=MagicMock(status_code=201))
@patch("revenium_middleware.anthropic.middleware._safe_run_async_in_thread", side_effect=run_metering_synchronously)
class TestSyncStreamTrue:
    def test_events_pass_through_unmodified(self, mock_thread, mock_submit, mock_client):
        events = make_events()
        mock_wrapped = MagicMock(return_value=FakeStream(events))

        result = create_wrapper(mock_wrapped, MagicMock(), (), stream_kwargs())

        assert list(result) == events

    def test_meters_once_with_stream_usage(self, mock_thread, mock_submit, mock_client):
        mock_wrapped = MagicMock(return_value=FakeStream(make_events()))

        result = create_wrapper(mock_wrapped, MagicMock(), (), stream_kwargs())
        for _ in result:
            pass

        assert mock_submit.call_count == 1
        payload = mock_submit.call_args[0][1]
        assert payload["is_streamed"] is True
        assert payload["input_token_count"] == 12
        assert payload["output_token_count"] == 9
        assert payload["cache_creation_token_count"] == 3
        assert payload["cache_read_token_count"] == 2
        assert payload["total_token_count"] == 21
        assert payload["stop_reason"] == "END"
        assert payload["transaction_id"] == "msg_stream_1"
        assert payload["model"] == "claude-sonnet-5"

    def test_context_manager_form_meters_once(self, mock_thread, mock_submit, mock_client):
        fake = FakeStream(make_events())
        mock_wrapped = MagicMock(return_value=fake)

        with create_wrapper(mock_wrapped, MagicMock(), (), stream_kwargs()) as stream:
            for _ in stream:
                pass

        assert fake.closed is True
        assert mock_submit.call_count == 1

    def test_early_break_still_meters_once(self, mock_thread, mock_submit, mock_client):
        mock_wrapped = MagicMock(return_value=FakeStream(make_events()))

        result = create_wrapper(mock_wrapped, MagicMock(), (), stream_kwargs())
        seen = 0
        for _ in result:
            seen += 1
            if seen == 2:
                break
        del result
        gc.collect()

        assert mock_submit.call_count == 1
        payload = mock_submit.call_args[0][1]
        # Only message_start had arrived; partial usage is better than none.
        assert payload["is_streamed"] is True
        assert payload["input_token_count"] == 12

    def test_non_streaming_path_unchanged(self, mock_thread, mock_submit, mock_client):
        response = MagicMock()
        response.id = "msg_plain"
        response.usage.input_tokens = 5
        response.usage.output_tokens = 7
        response.usage.cache_creation_input_tokens = 0
        response.usage.cache_read_input_tokens = 0
        response.stop_reason = "end_turn"
        response.model = "claude-sonnet-5"
        kwargs = stream_kwargs()
        del kwargs["stream"]
        mock_wrapped = MagicMock(return_value=response)

        result = create_wrapper(mock_wrapped, MagicMock(), (), kwargs)

        assert result is response
        assert mock_submit.call_count == 1
        assert mock_submit.call_args[0][1]["is_streamed"] is False


@patch("revenium_middleware.anthropic.middleware._get_thread_safe_client", return_value=MagicMock())
@patch("revenium_middleware.anthropic.middleware.submit_ai_event", return_value=MagicMock(status_code=201))
@patch("revenium_middleware.anthropic.middleware._safe_run_async_in_thread", side_effect=run_metering_synchronously)
class TestAsyncStreamTrue:
    def test_events_pass_through_unmodified(self, mock_thread, mock_submit, mock_client):
        events = make_events()

        async def fake_create(**kwargs):
            return FakeAsyncStream(events)

        async def scenario():
            stream = await async_create_wrapper(fake_create, MagicMock(), (), stream_kwargs())
            return [event async for event in stream]

        received = asyncio.run(scenario())
        assert received == events

    def test_meters_once_with_stream_usage(self, mock_thread, mock_submit, mock_client):
        async def fake_create(**kwargs):
            return FakeAsyncStream(make_events())

        async def scenario():
            stream = await async_create_wrapper(fake_create, MagicMock(), (), stream_kwargs())
            async for _ in stream:
                pass

        asyncio.run(scenario())

        assert mock_submit.call_count == 1
        payload = mock_submit.call_args[0][1]
        assert payload["is_streamed"] is True
        assert payload["input_token_count"] == 12
        assert payload["output_token_count"] == 9
        assert payload["stop_reason"] == "END"
        assert payload["transaction_id"] == "msg_stream_1"

    def test_context_manager_form_meters_once(self, mock_thread, mock_submit, mock_client):
        """__aexit__ must meter even when the stream was not exhausted.

        Consuming only 2 of 4 events means __aiter__'s finally has NOT fired
        by the time the with-block exits (the abandoned inner generator is only
        closed later, by the loop's asyncgen finalizer). So the call_count == 1
        assertion immediately after the with-block can only be satisfied by
        __aexit__'s finalize.
        """
        fake = FakeAsyncStream(make_events())

        async def fake_create(**kwargs):
            return fake

        async def scenario():
            stream = await async_create_wrapper(fake_create, MagicMock(), (), stream_kwargs())
            async with stream as s:
                seen = 0
                async for _ in s:
                    seen += 1
                    if seen == 2:
                        break

            # Immediately after __aexit__: the wrapper is still referenced and
            # the loop has not run the asyncgen finalizer for the abandoned
            # inner generator -- only __aexit__ can have metered.
            assert fake.closed is True
            assert mock_submit.call_count == 1

            # Now let GC and the loop finalize the abandoned inner generator;
            # its finally is idempotent, so the count must stay at 1.
            gc.collect()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert mock_submit.call_count == 1
            return stream

        wrapper = asyncio.run(scenario())

        assert mock_submit.call_count == 1
        # Wrapper alive through every assertion above, so __del__ never ran.
        assert wrapper is not None

    def test_early_break_still_meters_once(self, mock_thread, mock_submit, mock_client):
        """Breaking out of iteration must meter via __aiter__'s finally.

        The wrapper stays referenced the whole time (no __del__) and no
        context manager is used (no __aexit__): after the break, only the
        loop's asyncgen finalizer closing the abandoned __aiter__ generator
        can fire the metering.
        """
        async def fake_create(**kwargs):
            return FakeAsyncStream(make_events())

        async def scenario():
            stream = await async_create_wrapper(fake_create, MagicMock(), (), stream_kwargs())
            seen = 0
            async for _ in stream:
                seen += 1
                if seen == 2:
                    break

            # Drive the loop so its asyncgen finalizer closes the abandoned
            # __aiter__ generator, firing the finally-block metering while the
            # wrapper itself is still alive.
            gc.collect()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert mock_submit.call_count == 1
            return stream

        wrapper = asyncio.run(scenario())

        assert mock_submit.call_count == 1
        payload = mock_submit.call_args[0][1]
        # Only message_start had arrived; partial usage is better than none.
        assert payload["is_streamed"] is True
        assert payload["input_token_count"] == 12
        # Wrapper alive through every assertion above, so __del__ never ran.
        assert wrapper is not None


@patch("revenium_middleware.anthropic.middleware._get_thread_safe_client", return_value=MagicMock())
@patch("revenium_middleware.anthropic.middleware.submit_ai_event", return_value=MagicMock(status_code=201))
@patch("revenium_middleware.anthropic.middleware._safe_run_async_in_thread", side_effect=run_metering_synchronously)
class TestMeterRawStream:
    def test_completion_start_time_uses_first_event_time(self, mock_thread, mock_submit, mock_client):
        """completion_start_time must be the first-event timestamp, not wall-clock.

        Uses a first_event_time_dt far in the past so a wall-clock value
        (datetime.now) could never equal the expected string.
        """
        state = StreamUsageState()
        state.saw_message_start = True
        state.message_id = "msg_cst"
        state.model = "claude-x"
        state.input_tokens = 10
        state.output_tokens = 4
        state.cache_creation_input_tokens = 0
        state.cache_read_input_tokens = 0
        state.first_event_time_dt = datetime.datetime(
            2023, 1, 1, 12, 0, 5, tzinfo=datetime.timezone.utc
        )

        anthropic_middleware._meter_raw_stream(
            state,
            {},
            {"model": "claude-x"},
            "2023-01-01T12:00:00Z",
            datetime.datetime(2023, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc),
            Provider.ANTHROPIC,
        )

        assert mock_submit.call_count == 1
        payload = mock_submit.call_args[0][1]
        assert payload["completion_start_time"] == "2023-01-01T12:00:05Z"
        assert payload["time_to_first_token"] == 5000


def _message_start(usage):
    return SimpleNamespace(type="message_start", message=SimpleNamespace(id="msg_1", model="claude-sonnet-5", usage=usage))


def _message_delta(usage):
    return SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="end_turn"), usage=usage)


class TestStreamUsageStateIterations:
    """BACK-3997: message_delta usage is cumulative and carries the turn's iterations."""

    def test_message_delta_iterations_replace_message_start(self):
        first_pass = [{"type": "message", "input_tokens": 5, "output_tokens": 1}]
        whole_turn = first_pass + [{"type": "compaction", "input_tokens": 90, "output_tokens": 10}]
        state = StreamUsageState()
        state.ingest(_message_start(SimpleNamespace(input_tokens=5, output_tokens=1, iterations=first_pass)))
        state.ingest(_message_delta(SimpleNamespace(output_tokens=4, iterations=whole_turn)))
        state.ingest(_message_delta(SimpleNamespace(output_tokens=6, iterations=None)))
        assert getattr(state, "iterations", None) == whole_turn
        assert state.output_tokens == 6

    @pytest.mark.parametrize("entry", [
        {"type": "advisor_message", "model": "claude-opus-5", "input_tokens": 8, "output_tokens": 9},
        SimpleNamespace(type="advisor_message", model="claude-opus-5", input_tokens=8, output_tokens=9),
    ], ids=["dict", "object"])
    def test_dict_and_object_iterations_are_kept(self, entry):
        state = StreamUsageState()
        state.ingest(_message_start(SimpleNamespace(input_tokens=5, output_tokens=1, iterations=None)))
        state.ingest(_message_delta(SimpleNamespace(output_tokens=4, iterations=[entry])))
        assert getattr(state, "iterations", None) == [entry]

    def test_message_delta_overwrites_cumulative_input_and_cache(self):
        state = StreamUsageState()
        state.ingest(_message_start(SimpleNamespace(
            input_tokens=5, output_tokens=1, cache_creation_input_tokens=1, cache_read_input_tokens=2)))
        state.ingest(_message_delta(SimpleNamespace(
            output_tokens=4, input_tokens=13, cache_creation_input_tokens=None, cache_read_input_tokens=4)))
        assert (state.input_tokens, state.output_tokens) == (13, 4)
        assert state.cache_creation_input_tokens == 1
        assert state.cache_read_input_tokens == 4

    def test_delta_total_change_drops_stale_ttl_split(self):
        """BACK-3997: a cumulative total that outgrows the message_start split must not keep that split."""
        state = StreamUsageState()
        state.ingest(_message_start(SimpleNamespace(
            input_tokens=5, output_tokens=1, cache_creation_input_tokens=100,
            cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=100))))
        assert state.cache_creation_ttl_counts == {"cache_creation5m_token_count": 100}
        state.ingest(_message_delta(SimpleNamespace(output_tokens=4, cache_creation_input_tokens=300)))
        assert state.cache_creation_input_tokens == 300
        assert state.cache_creation_ttl_counts == {}

    def test_delta_with_same_total_keeps_ttl_split(self):
        """BACK-3997: an unchanged total leaves the message_start split valid."""
        state = StreamUsageState()
        state.ingest(_message_start(SimpleNamespace(
            input_tokens=5, output_tokens=1, cache_creation_input_tokens=100,
            cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=100))))
        state.ingest(_message_delta(SimpleNamespace(output_tokens=4, cache_creation_input_tokens=100)))
        assert state.cache_creation_ttl_counts == {"cache_creation5m_token_count": 100}

    def test_delta_breakdown_replaces_ttl_split(self):
        """BACK-3997: a delta carrying its own breakdown supplies the split for its total."""
        state = StreamUsageState()
        state.ingest(_message_start(SimpleNamespace(
            input_tokens=5, output_tokens=1, cache_creation_input_tokens=100,
            cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=100))))
        state.ingest(_message_delta(SimpleNamespace(
            output_tokens=4, cache_creation_input_tokens=300,
            cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=100, ephemeral_1h_input_tokens=200))))
        assert state.cache_creation_ttl_counts == {
            "cache_creation5m_token_count": 100, "cache_creation1h_token_count": 200}


async def _async_events():
    for event in make_events():
        yield event


async def _drain(events):
    return [event async for event in events]


class TestStreamHelperRelay:
    """The helper keeps the response text itself, so its relay holds usage only."""

    @pytest.fixture(autouse=True)
    def _capture_on(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_CAPTURE_PROMPTS", "true")

    def test_sync_relay_reads_usage_and_keeps_no_text(self):
        helper = SimpleNamespace(_iterator=(event for event in make_events()))
        state = StreamUsageState()
        meter_stream_helper_events(helper, state)
        relayed = list(helper._iterator)
        assert [event.type for event in relayed] == [event.type for event in make_events()]
        assert (state.message_id, state.output_tokens, state.reply.text()) == ("msg_stream_1", 9, "")

    def test_async_relay_reads_usage_and_keeps_no_text(self):
        helper = SimpleNamespace(_iterator=_async_events())
        state = StreamUsageState()
        meter_async_stream_helper_events(helper, state)
        relayed = asyncio.run(_drain(helper._iterator))
        assert [event.type for event in relayed] == [event.type for event in make_events()]
        assert (state.message_id, state.output_tokens, state.reply.text()) == ("msg_stream_1", 9, "")


try:
    from anthropic.types import (
        InputJSONDelta, RawContentBlockDeltaEvent, RawContentBlockStartEvent, SignatureDelta, TextBlock, TextDelta,
        ThinkingBlock, ThinkingDelta, ToolUseBlock,
    )
    HAS_STREAM_EVENT_TYPES = True
except ImportError:
    HAS_STREAM_EVENT_TYPES = False

needs_stream_event_types = pytest.mark.skipif(
    not HAS_STREAM_EVENT_TYPES, reason="this anthropic release has no typed thinking or tool-input stream events")

WEATHER_INPUT = {"city": "Paris"}


def _block_start(index, block):
    return RawContentBlockStartEvent(type="content_block_start", index=index, content_block=block)


def _block_delta(index, delta):
    return RawContentBlockDeltaEvent(type="content_block_delta", index=index, delta=delta)


def _text_events(index, text):
    return [_block_start(index, TextBlock(type="text", text="")),
            _block_delta(index, TextDelta(type="text_delta", text=text))]


def _tool_events(index, name="get_weather", block_type="tool_use"):
    whole = '{"city": "Paris"}'
    start = (_block_start(index, ToolUseBlock(type="tool_use", id="toolu_1", name=name, input={}))
             if block_type == "tool_use" else
             SimpleNamespace(type="content_block_start", index=index,
                             content_block=SimpleNamespace(type=block_type, id="srvtoolu_1", name=name, input={})))
    return [start] + [
        _block_delta(index, InputJSONDelta(type="input_json_delta", partial_json=half))
        for half in (whole[:9], whole[9:])]


def _thinking_events(index):
    return [_block_start(index, ThinkingBlock(type="thinking", thinking="", signature="")),
            _block_delta(index, ThinkingDelta(type="thinking_delta", thinking="Let me ")),
            _block_delta(index, ThinkingDelta(type="thinking_delta", thinking="think.")),
            _block_delta(index, SignatureDelta(type="signature_delta", signature="sig"))]


def _reply_events(*block_events):
    first, *rest = make_events()
    usage_events = [event for event in rest if event.type != "content_block_delta"]
    return [first] + [event for events in block_events for event in events] + usage_events


def _non_streamed_blocks(*blocks):
    from revenium_middleware.anthropic.prompt_extractor import extract_response_content

    stored = extract_response_content(SimpleNamespace(content=list(blocks)))["outputResponse"]
    return [_without_nulls(_loaded_or_text(line)) for line in stored.split("\n")]


def _loaded_or_text(line):
    try:
        return json.loads(line)
    except ValueError:
        return line


def _without_nulls(block):
    return {key: value for key, value in block.items() if value is not None} if isinstance(block, dict) else block


def _sync_output_response(mock_submit, events):
    result = create_wrapper(MagicMock(return_value=FakeStream(events)), MagicMock(), (), stream_kwargs())
    for _ in result:
        pass
    assert mock_submit.call_count == 1
    return mock_submit.call_args[0][1]


def _async_output_response(mock_submit, events):
    async def fake_create(**kwargs):
        return FakeAsyncStream(events)

    async def scenario():
        stream = await async_create_wrapper(fake_create, MagicMock(), (), stream_kwargs())
        async for _ in stream:
            pass

    asyncio.run(scenario())
    assert mock_submit.call_count == 1
    return mock_submit.call_args[0][1]


@needs_stream_event_types
@pytest.mark.parametrize("drive", [_sync_output_response, _async_output_response], ids=["sync", "async"])
@patch("revenium_middleware.anthropic.middleware._get_thread_safe_client", return_value=MagicMock())
@patch("revenium_middleware.anthropic.middleware.submit_ai_event", return_value=MagicMock(status_code=201))
@patch("revenium_middleware.anthropic.middleware._safe_run_async_in_thread", side_effect=run_metering_synchronously)
class TestStreamedToolCallCapture:
    """BACK-4479: a raw stream=True reply is stored as the same reply made without streaming."""

    @pytest.fixture(autouse=True)
    def _capture_on(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_CAPTURE_PROMPTS", "true")

    def test_a_streamed_tool_call_is_stored_as_the_non_streamed_call_is(
            self, mock_thread, mock_submit, mock_client, drive):
        payload = drive(mock_submit, _reply_events(_text_events(0, "Let me check."), _tool_events(1)))

        stored = [_loaded_or_text(line) for line in payload["output_response"].split("\n")]
        assert stored == _non_streamed_blocks(
            TextBlock(type="text", text="Let me check."),
            ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input=WEATHER_INPUT))
        assert (stored[-1]["name"], stored[-1]["input"]) == ("get_weather", WEATHER_INPUT)
        assert payload["output_token_count"] == 9

    def test_a_streamed_thinking_block_is_stored_as_the_non_streamed_call_is(
            self, mock_thread, mock_submit, mock_client, drive):
        payload = drive(mock_submit, _reply_events(_thinking_events(0), _text_events(1, "Answer.")))

        stored = [_loaded_or_text(line) for line in payload["output_response"].split("\n")]
        assert stored == _non_streamed_blocks(
            ThinkingBlock(type="thinking", thinking="Let me think.", signature="sig"),
            TextBlock(type="text", text="Answer."))

    def test_a_server_tool_call_between_texts_is_left_out(self, mock_thread, mock_submit, mock_client, drive):
        payload = drive(mock_submit, _reply_events(
            _text_events(0, "text0"), _tool_events(1, "web_search", "server_tool_use"), _text_events(2, "text2")))

        assert payload["output_response"] == "text0\ntext2"

    def test_a_reply_cut_before_it_renders_shorter_than_the_cap_is_flagged(
            self, mock_thread, mock_submit, mock_client, drive, monkeypatch):
        monkeypatch.setattr("revenium_middleware._core.config.Config.MAX_PROMPT_LENGTH", 200)
        padded_input = '{"city":' + " " * 150 + '"Paris"}'
        tool_events = [_block_start(0, ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input={})),
                       _block_delta(0, InputJSONDelta(type="input_json_delta", partial_json=padded_input))]

        payload = drive(mock_submit, _reply_events(tool_events, _text_events(1, "Left out: the cap was used up.")))

        assert len(payload["output_response"]) < 200
        assert payload["prompts_truncated"] is True

    def test_a_reply_that_cannot_be_rendered_still_sends_its_usage_record(
            self, mock_thread, mock_submit, mock_client, drive):
        with patch("revenium_middleware._core.streamed_reply._Block.render", side_effect=RuntimeError("render")):
            payload = drive(mock_submit, _reply_events(_tool_events(0)))

        assert (payload["input_token_count"], payload["output_token_count"]) == (12, 9)
        assert payload["output_response"] is None


def test_an_sse_tool_block_holding_a_nested_object_is_stored_without_it(monkeypatch):
    """BACK-4479: the with_raw_response tap turns every nested wire object into a SimpleNamespace."""
    from revenium_middleware.anthropic.raw_response import _SSEUsageDecoder

    monkeypatch.setenv("REVENIUM_CAPTURE_PROMPTS", "true")
    events = [
        {"type": "message_start", "message": {"id": "msg_sse", "model": "claude-sonnet-5",
                                              "usage": {"input_tokens": 12, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}, "caller": {"type": "direct"}}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
    ]
    finished = []
    decoder = _SSEUsageDecoder(StreamUsageState(), finished.append)

    decoder.feed(b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events))
    decoder.finish()

    (state,) = finished
    assert (state.input_tokens, state.output_tokens) == (12, 9)
    assert json.loads(state.reply.text()) == {
        "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": WEATHER_INPUT}
