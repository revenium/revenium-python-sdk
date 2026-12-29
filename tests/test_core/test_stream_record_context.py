"""A streamed call is recorded with the job and idempotency key it was created in (BACK-4370).

A service that runs each request as a Revenium job, and hands a streamed
answer to a response writer or another task, had the stream recorded under
whichever job was open when the stream finished: the next request's job and
key, or none at all once the request's block had closed. An OpenAI stream
abandoned without ``close()`` took the job of whichever request happened to
run the garbage collector.

A LangChain stream keeps the job, key and fields that were active when it was
created, though LangChain starts the run only when its first chunk is read
(BACK-4436, BACK-6236).
"""
import asyncio
import contextvars
import gc
import itertools
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import revenium_middleware
from revenium_middleware._core import metering, metering_pool
from revenium_middleware._core.context import (
    _agentic_job_context, _idempotency_key_context, next_idempotency_key, set_agentic_job_fields,
    set_idempotency_key,
)

from .test_metering_key_switch import (  # noqa: F401  keys is a fixture
    KEY_A, KEY_B, NOW, STREAM_SITES, anthropic_kwargs, anthropic_messages, drain, gemini_chunk, keys,
    ollama_chunks, only_scoped_keys, openai_chunks, openai_completion, records,
)

CUSTOMER_A = {"organizationName": "CustomerA"}


@pytest.fixture(autouse=True)
def no_job_from_the_environment(monkeypatch):
    monkeypatch.delenv("REVENIUM_AGENTIC_JOB_ID", raising=False)


def enter_job(name):
    """What ``JobContext(job)`` and ``idempotency_key(idem)`` set for a request's block."""
    set_agentic_job_fields(job_id=f"job-{name}")
    set_idempotency_key(f"idem-{name}")


def leave_job():
    """The state once the request's block has closed."""
    _agentic_job_context.set(None)
    _idempotency_key_context.set(None)


def sent(client):
    """``(job id, Idempotency-Key, organization)`` of every usage record ``client`` was asked to deliver."""
    return [
        ((kwargs.get("extra_body") or {}).get("agenticJobId"),
         (kwargs.get("extra_headers") or {}).get("Idempotency-Key"),
         kwargs.get("organization_name"))
        for name, _args, kwargs in client.ai.method_calls
        if name.startswith("create_")
    ]


def enqueue_one_record_with_its_job(organization_name):
    """A provider's record builder, reduced to the fields under test: it resolves the
    job when it builds the record, as every real builder does."""
    from revenium_middleware._core.fields import extract_agentic_job_fields
    from revenium_middleware._core.metering_submission import submit_ai_event

    async def send():
        submit_ai_event("completion", {"organization_name": organization_name,
                                       "extra_body": extract_agentic_job_fields({})})

    return lambda *_: metering.run_async_in_thread(send())


def drive_perplexity_stream(switch):
    from revenium_middleware.perplexity.streaming import MeteredStream, StreamMeter
    stream = MeteredStream(iter(["Hel", "lo"]), StreamMeter(enqueue_one_record_with_its_job("CustomerA")))
    next(stream)
    switch()
    list(stream)


def drive_bedrock_transport_stream(switch):
    from revenium_middleware.anthropic.bedrock_transport import _MeteredEventStream
    stream = iter(_MeteredEventStream(iter([{"chunk": 1}, {"chunk": 2}]), lambda event: None,
                                      enqueue_one_record_with_its_job("CustomerA")))
    next(stream)
    switch()
    list(stream)


def callback_only_streaming_chat_model():
    """A streaming chat model only the LangChain callback records: no Revenium client wrap sees its calls."""
    pytest.importorskip("langchain_core")
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from revenium_middleware.openai.langchain.unified_handler import UnifiedReveniumCallbackHandler

    def chunks():
        yield ChatGenerationChunk(message=AIMessageChunk(content="Hel"))
        yield ChatGenerationChunk(message=AIMessageChunk(
            content="lo", usage_metadata={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8}))

    class StreamingChatStandIn(BaseChatModel):
        @property
        def _llm_type(self):
            return "chat-cohere"

        def _get_ls_params(self, stop=None, **kwargs):
            return {"ls_provider": "cohere", "ls_model_name": "command-r", "ls_model_type": "chat"}

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise AssertionError("this stand-in only streams")

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            yield from chunks()

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            for chunk in chunks():
                yield chunk

    return StreamingChatStandIn(callbacks=[UnifiedReveniumCallbackHandler(usage_metadata=dict(CUSTOMER_A))])


def drive_langchain_chat_stream(switch):
    stream = callback_only_streaming_chat_model().stream("hi")
    next(stream)
    switch()
    list(stream)


def drive_langchain_chat_astream(switch):
    async def read():
        stream = callback_only_streaming_chat_model().astream("hi")
        await stream.__anext__()
        switch()
        async for _chunk in stream:
            pass

    asyncio.run(read())


SITES = {
    **STREAM_SITES,
    "perplexity": drive_perplexity_stream,
    "anthropic_bedrock_transport": drive_bedrock_transport_stream,
    "langchain_chat_stream": drive_langchain_chat_stream,
    "langchain_chat_astream": drive_langchain_chat_astream,
}


def in_job_a(body):
    """Run ``body(a_block)`` in a fresh context inside job A; return job A's block."""
    def run():
        enter_job("A")
        a_block = contextvars.copy_context()
        body(a_block)
        return a_block
    return contextvars.copy_context().run(run)


def entering_job_b(b_blocks):
    def switch():
        enter_job("B")
        b_blocks.append(contextvars.copy_context())
    return switch


@pytest.mark.parametrize("site", sorted(SITES))
def test_a_stream_handed_to_another_job_is_recorded_under_the_job_and_key_it_was_created_in(site, keys):
    b_blocks = []
    a_block = in_job_a(lambda _a: SITES[site](entering_job_b(b_blocks)))
    drain()

    assert sent(keys.a) == [("job-A", "idem-A", "CustomerA")]
    assert sent(keys.b) == []
    assert b_blocks[0].run(next_idempotency_key) == "idem-B"
    assert a_block.run(next_idempotency_key) == "idem-A:2"


def plain_openai_call():
    from revenium_middleware.openai import middleware as mw
    mw.create_wrapper(lambda *a, **k: openai_completion("CustomerA"), SimpleNamespace(_client=None), (),
                      {"model": "gpt-4o-mini", "messages": [], "usage_metadata": dict(CUSTOMER_A)})


def test_a_stream_and_a_plain_call_in_one_job_get_different_keys(keys):
    from revenium_middleware.openai import middleware as mw

    def body(_a_block):
        stream = mw.handle_streaming_response(iter(openai_chunks()), NOW, dict(CUSTOMER_A), None, {})
        next(stream)
        plain_openai_call()
        enter_job("B")
        list(stream)

    in_job_a(body)
    drain()

    records = sent(keys.a)
    assert sorted(records) == [("job-A", "idem-A", "CustomerA"), ("job-A", "idem-A:2", "CustomerA")]


@pytest.mark.parametrize("site", sorted(SITES))
def test_a_stream_read_after_its_job_block_closed_keeps_that_job_and_key(site, keys):
    in_job_a(lambda _a: SITES[site](leave_job))
    drain()

    assert sent(keys.a) == [("job-A", "idem-A", "CustomerA")]


# --- a LangChain stream keeps what was active when it was created ----------------

def in_a_chain(model):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableLambda
    return RunnableLambda(lambda text: text) | model | StrOutputParser()


def in_a_langgraph_agent(model):
    pytest.importorskip("langgraph")
    from langgraph.graph import END, START, MessagesState, StateGraph

    def call_the_model(state):
        reply = None
        for chunk in model.stream(state["messages"]):
            reply = chunk if reply is None else reply + chunk
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_the_model)
    graph.add_edge(START, "model")
    graph.add_edge("model", END)
    return graph.compile()


def in_a_runnable_defined_after_the_sdk(model):
    from langchain_core.runnables import Runnable

    class Relay(Runnable):
        def invoke(self, input, config=None, **kwargs):
            return model.invoke(input, config, **kwargs)

        def stream(self, input, config=None, **kwargs):
            yield from model.stream(input, config, **kwargs)

        async def astream(self, input, config=None, **kwargs):
            async for chunk in model.astream(input, config, **kwargs):
                yield chunk

    return Relay()


def read_to_the_end(stream):
    if hasattr(stream, "__aiter__"):
        async def read():
            async for _chunk in stream:
                pass
        asyncio.run(read())
    else:
        list(stream)


def langgraph_input():
    return {"messages": [("user", "hi")]}


LANGCHAIN_STREAMS = {
    "model.stream": lambda: callback_only_streaming_chat_model().stream("hi"),
    "model.astream": lambda: callback_only_streaming_chat_model().astream("hi"),
    "chain.stream": lambda: in_a_chain(callback_only_streaming_chat_model()).stream("hi"),
    "chain.astream": lambda: in_a_chain(callback_only_streaming_chat_model()).astream("hi"),
    "chain.astream_events": lambda: in_a_chain(callback_only_streaming_chat_model()).astream_events(
        "hi", version="v2"),
    "langgraph.stream": lambda: in_a_langgraph_agent(callback_only_streaming_chat_model()).stream(langgraph_input()),
    "langgraph.astream": lambda: in_a_langgraph_agent(callback_only_streaming_chat_model()).astream(
        langgraph_input()),
    "runnable_defined_later.stream": lambda: in_a_runnable_defined_after_the_sdk(
        callback_only_streaming_chat_model()).stream("hi"),
    "runnable_defined_later.astream": lambda: in_a_runnable_defined_after_the_sdk(
        callback_only_streaming_chat_model()).astream("hi"),
}


@pytest.mark.parametrize("stream", sorted(LANGCHAIN_STREAMS))
def test_a_langchain_stream_created_in_a_job_but_first_read_after_its_block_closed_keeps_that_job(stream, keys):
    created = []
    in_job_a(lambda _a: created.append(LANGCHAIN_STREAMS[stream]()))
    read_to_the_end(created[0])
    drain()

    assert sent(keys.a) == [("job-A", "idem-A", "CustomerA")]


@pytest.mark.parametrize("stream", sorted(LANGCHAIN_STREAMS))
def test_a_langchain_stream_created_in_one_job_and_read_in_another_is_recorded_in_the_first_job(stream, keys):
    created = []
    in_job_a(lambda _a: created.append(LANGCHAIN_STREAMS[stream]()))

    def read_in_job_b():
        enter_job("B")
        read_to_the_end(created[0])

    contextvars.copy_context().run(read_in_job_b)
    drain()

    assert sent(keys.a) == [("job-A", "idem-A", "CustomerA")]
    assert sent(keys.b) == []


def read_one_chunk_per_worker_thread(stream):
    """As Starlette's ``StreamingResponse`` reads a sync stream: each chunk on a
    worker thread, in a copy of the response's context."""
    finished = object()
    with ThreadPoolExecutor(max_workers=2) as workers:
        while workers.submit(contextvars.copy_context().run, next, stream, finished).result() is not finished:
            pass


@pytest.mark.parametrize("stream", ["model.stream", "chain.stream", "langgraph.stream"])
def test_a_langchain_stream_returned_from_a_job_and_read_on_worker_threads_keeps_that_job(stream, keys):
    created = []
    in_job_a(lambda _a: created.append(LANGCHAIN_STREAMS[stream]()))
    read_one_chunk_per_worker_thread(created[0])
    drain()

    assert sent(keys.a) == [("job-A", "idem-A", "CustomerA")]


def test_a_langchain_stream_whose_own_body_opens_a_metering_key_block_can_be_read_on_worker_threads(keys):
    model = callback_only_streaming_chat_model()
    from langchain_core.runnables import Runnable

    class UnderCustomerB(Runnable):
        def invoke(self, input, config=None, **kwargs):
            raise AssertionError("only streamed here")

        def stream(self, input, config=None, **kwargs):
            with revenium_middleware.metering_key(KEY_B):
                yield from model.stream(input, config, **kwargs)

    created = []
    in_job_a(lambda _a: created.append(UnderCustomerB().stream("hi")))
    read_one_chunk_per_worker_thread(created[0])
    drain()

    assert sent_under(keys, KEY_B) == [("job-A", "idem-A", "CustomerA")]


@pytest.mark.parametrize("stream", ["model.stream", "model.astream"])
def test_a_langchain_stream_created_in_a_job_and_never_read_sends_nothing_and_is_freed(stream, keys):
    created = []
    in_job_a(lambda _a: created.append(weakref.ref(LANGCHAIN_STREAMS[stream]())))
    gc.collect()
    drain()

    assert created[0]() is None
    assert sent(keys.a) == sent(keys.b) == []
    assert keys.factory.built == {}


# --- what a LangChain stream takes from the blocks it was created in -------------

SUBSCRIBER = {"id": "subscriber-from-the-decorator"}


def delivered_subscribers(client):
    return [kwargs.get("subscriber") for name, _args, kwargs in client.ai.method_calls
            if name.startswith("create_")]


def sent_under(keys, api_key):
    return [record for (key, _url), client in keys.factory.built.items() if key == api_key
            for record in sent(client)]


@pytest.mark.parametrize("stream", ["model.stream", "model.astream"])
def test_a_langchain_stream_returned_unread_from_a_metering_key_block_with_no_default_key_is_recorded_under_that_key(
        stream, only_scoped_keys):
    created = []

    def create_in_the_blocks(_a_block):
        with revenium_middleware.metering_key(KEY_A):
            created.append(LANGCHAIN_STREAMS[stream]())

    in_job_a(create_in_the_blocks)
    read_to_the_end(created[0])
    drain()

    assert sent_under(only_scoped_keys, KEY_A) == [("job-A", "idem-A", "CustomerA")]
    assert records(only_scoped_keys.a) == records(only_scoped_keys.b) == []


@pytest.mark.parametrize("stream", ["model.stream", "model.astream"])
def test_a_langchain_stream_returned_unread_from_a_metering_key_block_is_recorded_under_that_key_not_the_default(
        stream, keys):
    created = []

    def create_in_the_blocks(_a_block):
        with revenium_middleware.metering_key(KEY_B):
            created.append(LANGCHAIN_STREAMS[stream]())

    in_job_a(create_in_the_blocks)
    read_to_the_end(created[0])
    drain()

    assert sent_under(keys, KEY_B) == [("job-A", "idem-A", "CustomerA")]
    assert sent(keys.a) == sent(keys.b) == []


@pytest.mark.parametrize("stream", ["model.stream", "model.astream"])
def test_with_selective_metering_a_langchain_stream_is_metered_by_where_it_was_created(stream, keys, monkeypatch):
    monkeypatch.setenv("REVENIUM_SELECTIVE_METERING", "true")

    @revenium_middleware.revenium_meter()
    def created_inside_a_metered_function():
        return SimpleNamespace(body=LANGCHAIN_STREAMS[stream]())

    @revenium_middleware.revenium_meter()
    def read_inside_a_metered_function(created_outside):
        read_to_the_end(created_outside)

    read_to_the_end(created_inside_a_metered_function().body)
    drain()
    recorded_when_created_inside = len(sent(keys.a))
    read_inside_a_metered_function(LANGCHAIN_STREAMS[stream]())
    drain()

    assert (recorded_when_created_inside, len(sent(keys.a))) == (1, 1)


@pytest.mark.parametrize("stream", ["model.stream", "model.astream"])
def test_a_langchain_stream_first_read_outside_its_revenium_metadata_function_keeps_those_fields(stream, keys):
    @revenium_middleware.revenium_metadata(subscriber=SUBSCRIBER)
    def answer():
        return SimpleNamespace(body=LANGCHAIN_STREAMS[stream]())

    read_to_the_end(answer().body)
    drain()

    assert delivered_subscribers(keys.a) == [SUBSCRIBER]


def test_a_langchain_stream_returned_bare_from_its_revenium_metadata_function_keeps_those_fields(keys):
    @revenium_middleware.revenium_metadata(subscriber=SUBSCRIBER)
    def answer():
        return callback_only_streaming_chat_model().stream("hi")

    list(answer())
    drain()

    assert delivered_subscribers(keys.a) == [SUBSCRIBER]


def test_a_langchain_stream_whose_first_chunk_is_read_inside_every_block_keeps_job_key_and_fields(
        only_scoped_keys):
    @revenium_middleware.revenium_metadata(subscriber=SUBSCRIBER)
    def first_chunk_read_inside_the_function():
        stream = callback_only_streaming_chat_model().stream("hi")
        first = next(stream)
        return itertools.chain([first], stream)

    def request():
        with revenium_middleware.metering_key(KEY_A), revenium_middleware.idempotency_key("idem-A"):
            set_agentic_job_fields(job_id="job-A")
            stream = first_chunk_read_inside_the_function()
            leave_job()
        return stream

    stream = contextvars.copy_context().run(request)
    list(stream)
    drain()

    under_key_a = [client for (key, _url), client in only_scoped_keys.factory.built.items() if key == KEY_A]
    assert [sent(client) for client in under_key_a] == [[("job-A", "idem-A", "CustomerA")]]
    assert [delivered_subscribers(client) for client in under_key_a] == [[SUBSCRIBER]]
    assert records(only_scoped_keys.a) == records(only_scoped_keys.b) == []


# --- a stream dropped without close() and collected on another thread -------------

def started(stream):
    iterator = iter(stream)
    next(iterator)
    return [stream, iterator]


def started_openai_stream():
    from revenium_middleware.openai import middleware as mw
    return started(mw.handle_streaming_response(iter(openai_chunks()), NOW, dict(CUSTOMER_A), None, {}))


def started_anthropic_raw_stream():
    return started(anthropic_messages(async_client=False).create(**anthropic_kwargs(stream=True)))


def started_gemini_stream():
    from revenium_middleware.google.google_ai import middleware as genai_mw
    return started(genai_mw.handle_streaming_response(
        iter([gemini_chunk("Hel"), gemini_chunk("lo", total=8)]), NOW, dict(CUSTOMER_A)))


def started_litellm_stream():
    pytest.importorskip("litellm")
    from revenium_middleware.litellm.client import middleware as litellm_mw
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=5, total_tokens=8)
    chunks = [SimpleNamespace(usage=None, choices=[], model="gpt-4o-mini", id="chatcmpl-drop"),
              SimpleNamespace(usage=usage, choices=[], model="gpt-4o-mini", id="chatcmpl-drop")]
    return started(litellm_mw.handle_streaming_response(iter(chunks), NOW, dict(CUSTOMER_A)))


def started_ollama_stream():
    pytest.importorskip("ollama")
    from revenium_middleware.ollama import middleware as ollama_mw
    return started(ollama_mw.handle_streaming_response(
        iter(ollama_chunks()), NOW, dict(CUSTOMER_A), "txn-drop", "chat", {"model": "llama3"}))


def started_bedrock_transport_stream():
    from revenium_middleware.anthropic.bedrock_transport import _MeteredEventStream
    return started(_MeteredEventStream(iter([{"chunk": 1}, {"chunk": 2}]), lambda event: None,
                                       enqueue_one_record_with_its_job("CustomerA")))


ABANDONED_STREAMS = {
    "openai_chat": started_openai_stream,
    "anthropic_raw_stream": started_anthropic_raw_stream,
    "gemini": started_gemini_stream,
    "litellm": started_litellm_stream,
    "ollama": started_ollama_stream,
    "anthropic_bedrock_transport": started_bedrock_transport_stream,
}


@pytest.fixture
def submitting_threads(monkeypatch):
    """The thread id each usage record was queued from."""
    threads = []
    submit = metering_pool.MeteringWorkerPool.submit

    def spy(pool, task):
        threads.append(threading.get_ident())
        submit(pool, task)

    monkeypatch.setattr(metering_pool.MeteringWorkerPool, "submit", spy)
    return threads


def abandon_in_a_cycle(stream):
    holder = [stream]
    holder.append(holder)


def collect_inside_job_b():
    collector = {}

    def run():
        enter_job("B")
        collector["thread"] = threading.get_ident()
        gc.collect()

    thread = threading.Thread(target=lambda: contextvars.copy_context().run(run))
    thread.start()
    thread.join(10)
    return collector["thread"]


@pytest.mark.parametrize("site", sorted(ABANDONED_STREAMS))
def test_an_abandoned_stream_collected_on_another_thread_inside_another_job_keeps_its_job(
        site, keys, submitting_threads):
    gc.collect()
    gc.disable()
    try:
        in_job_a(lambda _a: abandon_in_a_cycle(ABANDONED_STREAMS[site]()))
        collector_thread = collect_inside_job_b()
    finally:
        gc.enable()
    drain()

    assert submitting_threads == [collector_thread]
    assert sent(keys.a) == [("job-A", "idem-A", "CustomerA")]


def test_an_openai_stream_broken_off_inside_another_job_gets_an_error_key_from_its_own_block(keys):
    from revenium_middleware.openai import middleware as mw

    def broken_off():
        yield openai_chunks()[0]
        raise ConnectionError("connection reset by peer")

    def body(_a_block):
        stream = mw.handle_streaming_response(broken_off(), NOW, dict(CUSTOMER_A), None, {})
        next(stream)
        enter_job("B")
        with pytest.raises(ConnectionError):
            list(stream)

    in_job_a(body)
    drain()

    [(job, key, organization)] = sent(keys.a)
    assert (job, organization) == ("job-A", "CustomerA")
    assert key.startswith("idem-A:err:")


def job_id():
    return (_agentic_job_context.get() or {}).get("agenticJobId")


def test_call_context_runs_nested_and_concurrently_without_error():
    from revenium_middleware._core.call_context import CallContext

    def created_in_job_a():
        enter_job("A")
        return CallContext()

    call_context = contextvars.copy_context().run(created_in_job_a)
    assert call_context.run(call_context.run, job_id) == "job-A"

    both_inside = threading.Barrier(2, timeout=5)
    seen, errors = [], []

    def finish():
        both_inside.wait()
        return job_id()

    def finish_on_this_thread():
        try:
            seen.append(call_context.run(finish))
        except Exception as error:  # noqa: BLE001 - the assertion below reports it
            errors.append(error)

    threads = [threading.Thread(target=finish_on_this_thread) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert errors == []
    assert seen == ["job-A", "job-A"]


# --- a background Responses stream read inside another job -----------------------

def background_event(response_id):
    return SimpleNamespace(response=SimpleNamespace(
        id=response_id, model="o3", usage=None, status="queued", incomplete_details=None))


def test_a_background_responses_stream_read_inside_another_job_keeps_the_job_it_was_created_in():
    from revenium_middleware.openai import middleware as mw
    response_id = "resp_bg_context"
    created = []
    in_job_a(lambda _a: created.append(mw._ResponsesStreamMeter(NOW, {}, None, "o3", background=True)))
    stream_meter = created[0]

    def read_in_job_b():
        enter_job("B")
        stream_meter.observe(background_event(response_id))

    contextvars.copy_context().run(read_in_job_b)
    pending = mw._pending_background_responses.take(response_id)

    assert pending.usage_metadata.get("agenticJobId") == "job-A"
