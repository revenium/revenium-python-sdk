"""Reads a LangChain stream in the context it was created in (BACK-6236).

A runnable's ``stream`` and ``astream`` are generator functions, so LangChain
starts the model call, and the Revenium wraps and callback capture what is
active, only when the first chunk is read. A stream returned unread from a
job block, as in ``StreamingResponse(chain.stream(...))``, was recorded
outside the job, without the block's idempotency key, ``metering_key()`` key,
``@revenium_metadata`` fields or ``@revenium_meter`` scope.

Covered: ``stream``, ``astream`` and ``astream_events`` on every ``Runnable``
class that defines them, including classes created after this installs, when
the method returns a generator or an async generator. Such a stream runs all
its steps in one copy of the context it was created in, so every model call a
chain or graph makes while it is read takes that context. A stream created
while another one is being read is left as LangChain returns it, so it shares
the outer stream's context, as a model streaming through another model must.
A method that returns any other iterator, and ``transform``, ``atransform``
and ``astream_log`` called directly, are passed through unchanged.

Installed by the root package: importing ``revenium_middleware``, with or
without any integration, registers a hook that wraps the classes when
``langchain_core.runnables.base`` is imported, or at once if it already is.
LangChain is never imported for it.
"""
import contextvars
import inspect
import logging
import threading
import weakref
from typing import Any, AsyncGenerator, Generator

from .patch_registry import register_patch

logger = logging.getLogger("revenium_middleware.langchain")

_RUNNABLE_MODULE = "langchain_core.runnables.base"
_PATCH_KEY = f"_core:{_RUNNABLE_MODULE}.Runnable.stream"
_STREAM_METHODS = ("stream", "astream", "astream_events")

_reading_a_kept_stream: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "revenium_langchain_reading_a_kept_stream", default=False)
_classes_with_wrapped_streams: "weakref.WeakSet[type]" = weakref.WeakSet()
_wrap_lock = threading.Lock()


def _read_in(context: contextvars.Context, stream: Generator) -> Generator:
    step, value = stream.send, None
    while True:
        try:
            item = context.run(step, value)
        except StopIteration as stop:
            return stop.value
        try:
            value = yield item
            step = stream.send
        except GeneratorExit:
            context.run(stream.close)
            raise
        except BaseException as error:
            step, value = stream.throw, error


class _AwaitedIn:
    """Awaits ``awaitable`` with each of its steps run in ``context``."""

    def __init__(self, context: contextvars.Context, awaitable: Any) -> None:
        self._context = context
        self._steps = awaitable.__await__()

    def __await__(self):
        return _read_in(self._context, self._steps)


async def _aread_in(context: contextvars.Context, stream: AsyncGenerator) -> AsyncGenerator:
    step, value = stream.asend, None
    while True:
        try:
            item = await _AwaitedIn(context, step(value))
        except StopAsyncIteration:
            return
        try:
            value = yield item
            step = stream.asend
        except GeneratorExit:
            await _AwaitedIn(context, stream.aclose())
            raise
        except BaseException as error:
            step, value = stream.athrow, error


def _stream_read_in_its_creation_context(wrapped, instance, args, kwargs):
    stream = wrapped(*args, **kwargs)
    if _reading_a_kept_stream.get():
        return stream
    context = contextvars.copy_context()
    context.run(_reading_a_kept_stream.set, True)
    if inspect.isgenerator(stream):
        return _read_in(context, stream)
    if inspect.isasyncgen(stream):
        return _aread_in(context, stream)
    return stream


def _wrap_streams_of(cls: type) -> None:
    import wrapt

    try:
        with _wrap_lock:
            if cls in _classes_with_wrapped_streams:
                return
            for name in _STREAM_METHODS:
                if name in vars(cls):
                    wrapt.wrap_function_wrapper(cls, name, _stream_read_in_its_creation_context)
            _classes_with_wrapped_streams.add(cls)
    except Exception as error:  # one class that refuses the wrap must not stop the others, or its own creation
        logger.debug("Streams of %s keep the context of their first read: %s", cls.__qualname__, error)


def _init_subclass_wrapping_streams(runnable: type) -> classmethod:
    own = vars(runnable).get("__init_subclass__")

    def init_subclass(cls, **kwargs):
        if own is None:
            super(runnable, cls).__init_subclass__(**kwargs)
        else:
            own.__get__(None, cls)(**kwargs)
        _wrap_streams_of(cls)

    return classmethod(init_subclass)


def _runnable_classes(runnable: type):
    pending, seen = [runnable], set()
    while pending:
        cls = pending.pop()
        if cls in seen:
            continue
        seen.add(cls)
        yield cls
        pending.extend(cls.__subclasses__())


def _install_on(runnables_module: Any) -> None:
    if not register_patch(_PATCH_KEY):
        return
    runnable = runnables_module.Runnable
    runnable.__init_subclass__ = _init_subclass_wrapping_streams(runnable)
    for cls in list(_runnable_classes(runnable)):
        _wrap_streams_of(cls)


def install_langchain_stream_context() -> None:
    """Make every LangChain runnable's stream read in the context it was created in,
    once langchain-core's runnables are imported."""
    try:
        import wrapt
    except ImportError:  # the integrations report the missing wrapt themselves
        return
    wrapt.when_imported(_RUNNABLE_MODULE)(_install_on)
