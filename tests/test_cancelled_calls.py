"""A cancelled async model call is recorded exactly once (BACK-4474).

The rule: a call the provider finished answering is recorded in full, even if
the caller's code had already timed out; a call cancelled before the answer
arrived gets one record with stop reason CANCELLED, zero tokens and no error
reason, so it is never counted as a failed call.

Every call is cancelled the way ``asyncio.wait_for`` cancels a call that
outlives its timeout, with ``Task.cancel``, against a stub transport that never
answers (or, for the late-timeout case, answers after ignoring one cancel). The
cancel lands once the call reaches a set point, not after a fixed time, so
import time, a slow first call or test order cannot move it. Metering goes
through the real queue to a recording client, so the counts include anything a
later garbage collection or flush would send.
"""
import asyncio
import gc
import json

import httpx
import pytest

from entry_points import calls
from revenium_middleware import idempotency_key
from revenium_middleware._core.metering import flush_metering

SECONDS_TO_REACH_THE_CANCEL_POINT = 5
MESSAGES = [{"role": "user", "content": "hi"}]


def _sent(recording_client):
    gc.collect()
    flush_metering(5)
    calls.wait_for_metering()
    return [recorded.kwargs for recorded in recording_client.ai.create_completion.call_args_list]


def _assert_one_cancelled_record(recording_client, provider, streamed=False):
    sent = _sent(recording_client)
    assert len(sent) == 1, sent
    record = sent[0]
    assert record["provider"] == provider
    assert record["stop_reason"] == "CANCELLED"
    assert (record["input_token_count"], record["output_token_count"], record["total_token_count"]) == (0, 0, 0)
    assert record.get("error_reason") is None
    assert record.get("error_code") is None
    assert record["is_streamed"] is streamed
    assert _sent(recording_client) == sent
    return record


async def _until_cancelled():
    await asyncio.Event().wait()


def _never_answers(reached):
    async def handler(request):
        await request.aread()
        reached.set()
        await _until_cancelled()

    return handler


def _cancelled_once_reached(call):
    """Runs ``call(reached)`` in a task and cancels it once it sets ``reached``."""
    async def go():
        reached = asyncio.Event()
        task = asyncio.create_task(call(reached))
        reaching = asyncio.ensure_future(reached.wait())
        await asyncio.wait({task, reaching}, timeout=SECONDS_TO_REACH_THE_CANCEL_POINT,
                           return_when=asyncio.FIRST_COMPLETED)
        assert reached.is_set(), task.result() if task.done() else "the call never reached its cancel point"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())


class _HangsAfter:
    """A response body that sends ``chunks``, sets ``drained`` once the reader
    asks for more, and then never sends another byte."""

    def __init__(self, library, chunks, drained):
        class Body(library.AsyncByteStream):
            async def __aiter__(self):
                for chunk in chunks:
                    yield chunk
                drained.set()
                await _until_cancelled()

        self.body = Body()


def _event_stream(library, events, drained):
    chunks = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    return lambda request: library.Response(200, headers={"content-type": "text/event-stream"},
                                            stream=_HangsAfter(library, chunks, drained).body)


# ---- OpenAI -----------------------------------------------------------------

def _openai_client(handler):
    import openai
    import revenium_middleware.openai  # noqa: F401  installs the patches
    return openai.AsyncOpenAI(api_key="stub", max_retries=0,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def _openai_chat(reached):
    await _openai_client(_never_answers(reached)).chat.completions.create(model=calls.OPENAI_MODEL, messages=MESSAGES)


async def _openai_responses(reached):
    await _openai_client(_never_answers(reached)).responses.create(model=calls.OPENAI_MODEL, input="hi")


async def _openai_chat_parse(reached):
    import pydantic

    class Answer(pydantic.BaseModel):
        a: int

    await _openai_client(_never_answers(reached)).chat.completions.parse(
        model=calls.OPENAI_MODEL, messages=MESSAGES, response_format=Answer)


async def _openai_responses_parse(reached):
    import pydantic

    class Answer(pydantic.BaseModel):
        a: int

    await _openai_client(_never_answers(reached)).responses.parse(
        model=calls.OPENAI_MODEL, input="hi", text_format=Answer)


async def _openai_chat_stream_before_its_first_chunk(reached):
    stream = await _openai_client(_event_stream(httpx, [], reached)).chat.completions.create(
        model=calls.OPENAI_MODEL, messages=MESSAGES, stream=True)
    async for _ in stream:
        pass


_FIRST_CHAT_CHUNK = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": calls.OPENAI_MODEL,
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "par"},
                                  "finish_reason": None}]}


async def _openai_chat_stream_part_way(reached):
    stream = await _openai_client(_event_stream(httpx, [_FIRST_CHAT_CHUNK], reached)).chat.completions.create(
        model=calls.OPENAI_MODEL, messages=MESSAGES, stream=True)
    async for _ in stream:
        pass


_RESPONSE_CREATED = {"type": "response.created", "sequence_number": 0,
                     "response": calls._response(status="in_progress", output=[], usage=None)}


async def _openai_responses_stream_part_way(reached):
    stream = await _openai_client(_event_stream(httpx, [_RESPONSE_CREATED], reached)).responses.create(
        model=calls.OPENAI_MODEL, input="hi", stream=True)
    async for _ in stream:
        pass


async def _works_on_each_chunk_inside_async_with(stream, reached):
    async with stream:
        async for _ in stream:
            reached.set()
            await _until_cancelled()


async def _openai_chat_stream_cancelled_while_the_caller_works(reached):
    stream = await _openai_client(_event_stream(httpx, [_FIRST_CHAT_CHUNK], reached)).chat.completions.create(
        model=calls.OPENAI_MODEL, messages=MESSAGES, stream=True)
    await _works_on_each_chunk_inside_async_with(stream, reached)


async def _openai_responses_stream_cancelled_while_the_caller_works(reached):
    stream = await _openai_client(_event_stream(httpx, [_RESPONSE_CREATED], reached)).responses.create(
        model=calls.OPENAI_MODEL, input="hi", stream=True)
    await _works_on_each_chunk_inside_async_with(stream, reached)


@pytest.mark.parametrize("call, streamed", [
    (_openai_chat, False),
    (_openai_responses, False),
    (_openai_chat_parse, False),
    (_openai_responses_parse, False),
    (_openai_chat_stream_before_its_first_chunk, True),
    (_openai_chat_stream_part_way, True),
    (_openai_responses_stream_part_way, True),
    (_openai_chat_stream_cancelled_while_the_caller_works, True),
    (_openai_responses_stream_cancelled_while_the_caller_works, True),
], ids=["chat", "responses", "chat-parse", "responses-parse", "chat-stream-before-first-chunk",
        "chat-stream-part-way", "responses-stream-part-way", "chat-stream-cancelled-in-caller-code",
        "responses-stream-cancelled-in-caller-code"])
def test_an_openai_call_cancelled_before_its_answer_sends_one_cancelled_record(mock_revenium_client, call, streamed):
    _cancelled_once_reached(call)

    record = _assert_one_cancelled_record(mock_revenium_client, "OPENAI", streamed)
    assert record["model"] == calls.OPENAI_MODEL


_CHAT_CHUNK_WITH_USAGE = {**_FIRST_CHAT_CHUNK, "choices": [], "usage": calls._OPENAI_USAGE}
_RESPONSE_COMPLETED = {"type": "response.completed", "sequence_number": 1, "response": calls._response()}


async def _openai_chat_stream_cancelled_after_its_usage(reached):
    client = _openai_client(_event_stream(httpx, [_FIRST_CHAT_CHUNK, _CHAT_CHUNK_WITH_USAGE], reached))
    stream = await client.chat.completions.create(model=calls.OPENAI_MODEL, messages=MESSAGES, stream=True)
    async for _ in stream:
        pass


async def _openai_responses_stream_cancelled_after_its_usage(reached):
    client = _openai_client(_event_stream(httpx, [_RESPONSE_CREATED, _RESPONSE_COMPLETED], reached))
    stream = await client.responses.create(model=calls.OPENAI_MODEL, input="hi", stream=True)
    async for _ in stream:
        pass


@pytest.mark.parametrize("call", [
    _openai_chat_stream_cancelled_after_its_usage,
    _openai_responses_stream_cancelled_after_its_usage,
], ids=["chat-stream", "responses-stream"])
def test_a_stream_cancelled_after_its_usage_arrived_is_recorded_in_full(mock_revenium_client, call):
    """The provider answered and billed the call, so its real tokens are kept, not replaced by a CANCELLED record."""
    _cancelled_once_reached(call)

    sent = _sent(mock_revenium_client)
    assert [(r["stop_reason"], r["input_token_count"], r["output_token_count"]) for r in sent] == [
        ("END", calls.INPUT_TOKENS, calls.OUTPUT_TOKENS)]


class _BodyThatNotesItsClose(httpx.AsyncByteStream):
    def __init__(self, events):
        self.chunks = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


def _closed_once_cancelled_inside_async_with(body, create):
    """Whether the body is closed right after the cancel, before the event loop
    shuts down and finalizes every unclosed stream itself."""
    async def go():
        client = _openai_client(lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body))
        reading = asyncio.Event()

        async def call():
            stream = await create(client)
            async with stream:
                async for _ in stream:
                    reading.set()
                    await _until_cancelled()

        task = asyncio.create_task(call())
        await reading.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return body.closed

    return asyncio.run(go())


@pytest.mark.parametrize("events, create", [
    ([_FIRST_CHAT_CHUNK], lambda client: client.chat.completions.create(
        model=calls.OPENAI_MODEL, messages=MESSAGES, stream=True)),
    ([_RESPONSE_CREATED], lambda client: client.responses.create(model=calls.OPENAI_MODEL, input="hi", stream=True)),
], ids=["chat-stream", "responses-stream"])
def test_a_stream_cancelled_inside_async_with_releases_its_connection(mock_revenium_client, events, create):
    assert _closed_once_cancelled_inside_async_with(_BodyThatNotesItsClose(events), create)

    _assert_one_cancelled_record(mock_revenium_client, "OPENAI", streamed=True)


def test_a_cancelled_call_takes_no_key_of_the_callers_idempotency_block(mock_revenium_client):
    """The block's key belongs to the call's rerun, which must not be deduplicated against the cancel."""
    async def call(reached):
        with idempotency_key("caller-block"):
            await _openai_chat(reached)

    _cancelled_once_reached(call)

    record = _assert_one_cancelled_record(mock_revenium_client, "OPENAI")
    assert record["extra_headers"]["Idempotency-Key"] not in ("caller-block", "caller-block:2")


def test_an_answered_async_call_is_still_recorded_once_in_full(mock_revenium_client):
    import revenium_middleware.openai  # noqa: F401  installs the patches

    async def call():
        await asyncio.wait_for(calls._async_openai().chat.completions.create(
            model=calls.OPENAI_MODEL, messages=MESSAGES), 5)

    asyncio.run(call())

    sent = _sent(mock_revenium_client)
    assert [(r["stop_reason"], r["input_token_count"], r["output_token_count"]) for r in sent] == [
        ("END", calls.INPUT_TOKENS, calls.OUTPUT_TOKENS)]


def _answers_after_ignoring_one_cancel(reached):
    async def handler(request):
        await request.aread()
        reached.set()
        try:
            await _until_cancelled()
        except asyncio.CancelledError:
            pass
        return httpx.Response(200, json=calls._chat_completion(calls.OPENAI_MODEL, calls._OPENAI_USAGE))

    return handler


def test_a_langchain_call_answered_after_its_timeout_is_recorded_once_in_full(mock_revenium_client):
    """The occasional record of a timed-out LangChain call: the cancel is absorbed below the OpenAI wrap,
    the provider's answer comes back and is recorded, and langchain-core's gather still raises the
    timeout once its child task ends. One full record, never a second CANCELLED one."""
    langchain_openai = pytest.importorskip("langchain_openai")
    import revenium_middleware.openai  # noqa: F401  installs the patches

    def llm(reached):
        transport = httpx.MockTransport(_answers_after_ignoring_one_cancel(reached))
        return langchain_openai.ChatOpenAI(model=calls.OPENAI_MODEL, api_key="stub", max_retries=0,
                                           http_async_client=httpx.AsyncClient(transport=transport))

    _cancelled_once_reached(lambda reached: llm(reached).ainvoke("hi"))

    sent = _sent(mock_revenium_client)
    assert [(r["stop_reason"], r["input_token_count"], r["output_token_count"]) for r in sent] == [
        ("END", calls.INPUT_TOKENS, calls.OUTPUT_TOKENS)]


# ---- Anthropic, Ollama and Perplexity ---------------------------------------

async def _anthropic_messages(reached):
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    import revenium_middleware.anthropic  # noqa: F401  installs the patches
    transport = httpx2.MockTransport(_never_answers(reached))
    client = anthropic.AsyncAnthropic(api_key="stub", max_retries=0,
                                      http_client=httpx2.AsyncClient(transport=transport))
    await client.messages.create(model=calls.ANTHROPIC_MODEL, max_tokens=16, messages=MESSAGES)


async def _ollama_chat(reached):
    ollama = pytest.importorskip("ollama")
    import revenium_middleware.ollama  # noqa: F401  installs the patches
    client = ollama.AsyncClient(host="http://ollama.internal:8080",
                                transport=httpx.MockTransport(_never_answers(reached)))
    await client.chat(model="llama3", messages=MESSAGES)


async def _perplexity_chat(reached):
    perplexity = pytest.importorskip("perplexity")
    import revenium_middleware.perplexity  # noqa: F401  installs the patches
    transport = httpx.MockTransport(_never_answers(reached))
    client = perplexity.AsyncPerplexity(api_key="stub", max_retries=0,
                                        http_client=httpx.AsyncClient(transport=transport))
    await client.chat.completions.create(model=calls.PERPLEXITY_MODEL, messages=MESSAGES)


@pytest.mark.parametrize("call, provider", [
    (_anthropic_messages, "ANTHROPIC"),
    (_ollama_chat, "OLLAMA"),
    (_perplexity_chat, "PERPLEXITY"),
], ids=["anthropic", "ollama", "perplexity"])
def test_a_call_to_another_provider_cancelled_before_its_answer_sends_one_cancelled_record(
        mock_revenium_client, call, provider):
    _cancelled_once_reached(call)

    _assert_one_cancelled_record(mock_revenium_client, provider)


@pytest.mark.parametrize("call, transport", [
    (_openai_chat, "openai"),
    (_anthropic_messages, "anthropic"),
    (_ollama_chat, "ollama"),
    (_perplexity_chat, "perplexity"),
], ids=["openai", "anthropic", "ollama", "perplexity"])
def test_a_cancelled_call_is_claimed_by_its_transport_like_any_call_it_records(mock_revenium_client, call, transport):
    """The LangChain callback treats a model call no transport claimed as one it must record itself."""
    from revenium_middleware._core.call_ownership import publish_callback_metadata

    publications = []

    async def call_published_by_a_langchain_callback(reached):
        publications.append(publish_callback_metadata({}, {transport}, call_id="run-1"))
        await call(reached)

    _cancelled_once_reached(call_published_by_a_langchain_callback)

    assert publications[0].claimed
    assert len(_sent(mock_revenium_client)) == 1
