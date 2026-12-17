"""Store-and-forward buffer for metering events that exhaust retries.

Events that fail with a retryable error after the HTTP client's own retries
are buffered here instead of being discarded, and replayed by a background
daemon thread when the backend becomes reachable again. Memory-only, bounded,
with FIFO eviction and a 24h event TTL aligned with the backend's
Idempotency-Key window.

It also holds metering tasks the delivery queue had no room for: each flush
first runs them with delivery deferred, so they build and buffer their event
instead of sending it, and the event then replays like any other. AI records
the delivery circuit of their key and address holds back during an outage
arrive here the same way, and the first answer from that key and address
afterwards, a refusal included, wakes the flush thread to replay them.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import heapq
import itertools
import logging
import os
import queue
import threading
import time
from collections import deque
from operator import attrgetter
from typing import Any, Callable, Deque, Dict, FrozenSet, Iterator, List, NamedTuple, Optional, Protocol, Set, Tuple

import httpx

from revenium_middleware._core.config import read_env_number
from revenium_middleware._core.log_sanitize import address_origin
from revenium_middleware._core.delivery_circuit import (
    Destination,
    as_destination,
    describe_destination,
    destination_of,
    get_circuit,
    is_open,
    resolve_destination,
)
from revenium_middleware._core.metering_status import (
    record_metering_error,
    record_metering_eviction,
    record_metering_success,
)

logger = logging.getLogger("revenium_middleware")

# Eleven minutes of records at 30 calls a second (5.5 at two records a call),
# about 45 MB of typical LiteLLM records at the measured 2.3 KB each.
DEFAULT_MAX_SIZE = 20_000
DEFAULT_FLUSH_INTERVAL = 30.0
DEFAULT_MAX_AGE_SECONDS = 24 * 60 * 60
# httpx rejects a timeout of zero or less with a ValueError, which the replay
# would classify as a permanent failure and discard; a spent budget must
# instead fail as a timeout, which is retryable and leaves the event buffered.
MIN_REPLAY_TIMEOUT_SECONDS = 0.001
# Replays in flight at once while a backlog drains: at a 300 ms round trip
# that replays about 50 records a second next to the live traffic.
REPLAY_CONCURRENCY = 16
# Replays in flight at once in the exit flush, where no live traffic competes:
# the 32 connections the delivery workers use clear 500 held records in about
# 4 seconds at a 250 ms round trip, inside the default 5 second budget.
EXIT_REPLAY_CONCURRENCY = 32
# Replay slots a batch keeps from the probes of open circuits, which can hang
# until the deadline: at a 250 ms round trip the other records still replay
# about 32 a second behind any number of hanging probes.
REPLAY_SLOTS_KEPT_FROM_PROBES = 8

# 409 is deliberately absent (diverging from the vendored client's blanket
# retry): the backend's idempotency_key_mismatch 409 is permanent and would
# otherwise circle in the buffer until TTL, while the retryable
# idempotency_key_in_progress 409 carries Retry-After and is caught by the
# header rule below. Matches the Go and Node SDKs.
_RETRYABLE_STATUS_CODES = frozenset({408, 429})


AI_KIND = "ai"
TOOL_KIND = "tool"
OVERFLOW_KIND = "overflow"


class _Deferral(NamedTuple):
    enqueued_at: float
    counted: bool


_deferral: contextvars.ContextVar[Optional[_Deferral]] = contextvars.ContextVar(
    "revenium_delivery_deferral", default=None
)


@contextlib.contextmanager
def delivery_deferred_to_buffer(enqueued_at: float, counted: bool = True) -> Iterator[None]:
    """Make metering submissions in this context buffer their event instead of sending it.

    ``enqueued_at`` is when the task entered the buffer; the event it builds
    keeps that age, so the buffer's TTL still counts from then. ``counted`` says
    the buffer already counted the task (an overflowed one); a record the
    delivery circuit held back is counted when its event is buffered.
    """
    token = _deferral.set(_Deferral(enqueued_at, counted))
    try:
        yield
    finally:
        _deferral.reset(token)


def is_delivery_deferred_to_buffer() -> bool:
    return _deferral.get() is not None


def buffer_deferred_event(kind: str, payload: Dict[str, Any]) -> None:
    """Buffer the event a deferred task just built, in place of sending it."""
    deferral = _deferral.get()
    if deferral is None:
        raise RuntimeError("buffer_deferred_event called outside delivery_deferred_to_buffer")
    get_buffer()._append(kind, payload, deferral.enqueued_at, counted=deferral.counted)


class BuildDeadlineExceeded(Exception):
    """An overflow task's build ran out of time before it buffered its event, which is lost."""


class OverflowTask(Protocol):
    """A metering task that overflowed the delivery queue before building its payload.

    ``blocks_synchronously``: building it runs synchronous code that a build
    timeout cannot cut short.
    """

    blocks_synchronously: bool

    def materialize(self, enqueued_at: float, timeout: Optional[float] = None) -> None:
        """Build the event and buffer it (under ``delivery_deferred_to_buffer(enqueued_at)``).

        With ``timeout``, give up on a build still awaiting after that many
        seconds and raise ``BuildDeadlineExceeded``; the task is settled either way.
        """

    def discard(self) -> None:
        """Drop the task without running it."""


_buffer_entries = itertools.count()


class BufferedEvent:
    """One undelivered metering event plus everything needed to replay it.

    ``seq`` numbers events in the order they entered the buffer, which
    eviction follows whichever of the buffer's queues an event is in.
    """

    __slots__ = ("kind", "payload", "enqueued_at", "seq")

    def __init__(self, kind: str, payload: Dict[str, Any], enqueued_at: float):
        self.kind = kind  # AI_KIND | TOOL_KIND | OVERFLOW_KIND
        self.payload = payload
        self.enqueued_at = enqueued_at
        self.seq = next(_buffer_entries)


_entry_order = attrgetter("seq")


def _insert_in_entry_order(queue: Deque[BufferedEvent], event: BufferedEvent) -> None:
    """Add ``event`` to ``queue``, which is kept in the order events entered the buffer."""
    if not queue or queue[-1].seq < event.seq:
        queue.append(event)
        return
    low, high = 0, len(queue)
    while low < high:
        middle = (low + high) // 2
        if queue[middle].seq < event.seq:
            low = middle + 1
        else:
            high = middle
    queue.insert(low, event)


def _take_lanes_with_their_lane(
    queue: Deque[BufferedEvent], lanes: Set[_Lane]
) -> List[Tuple[BufferedEvent, _Lane]]:
    """Remove the events of ``lanes`` from ``queue`` and return each with its lane; both keep their entry order."""
    taken: List[Tuple[BufferedEvent, _Lane]] = []
    staying: List[BufferedEvent] = []
    for event in queue:
        lane = _lane(event)
        if lane in lanes:
            taken.append((event, lane))
        else:
            staying.append(event)
    queue.clear()
    queue.extend(staying)
    return taken


def _take_lanes(queue: Deque[BufferedEvent], lanes: Set[_Lane]) -> List[BufferedEvent]:
    return [event for event, _ in _take_lanes_with_their_lane(queue, lanes)]


def _merge_in_entry_order(queue: Deque[BufferedEvent], events: List[BufferedEvent]) -> None:
    """Add ``events`` to ``queue``, both kept in the order they entered the buffer."""
    if len(events) == 1:
        _insert_in_entry_order(queue, events[0])
        return
    events = sorted(events, key=_entry_order)
    if not events:
        return
    if not queue or queue[-1].seq < events[0].seq:
        queue.extend(events)
    elif events[-1].seq < queue[0].seq:
        queue.extendleft(reversed(events))
    else:
        merged = list(heapq.merge(queue, events, key=_entry_order))
        queue.clear()
        queue.extend(merged)


class _Lane(NamedTuple):
    """What a retryable failure pauses for the rest of a flush: the tool events or the AI records of one destination."""

    kind: str
    destination: Optional[Destination]


def _recorded_ai_destination(payload: Dict[str, Any]) -> Optional[Destination]:
    return as_destination(payload.get("api_key"), payload.get("base_url"))


def _default_replay_cannot_send(event: BufferedEvent) -> bool:
    """An AI record recorded without a key and address: sending it under the process-wide key would bill that key."""
    return event.kind == AI_KIND and _recorded_ai_destination(event.payload) is None


def _no_recorded_destination() -> ValueError:
    return ValueError("buffered AI event has no frozen credentials")


def _lane(event: BufferedEvent) -> _Lane:
    """The key and address an event was recorded with.

    An AI record without them, which only a replay function passed to the
    buffer replays, shares the process-wide client's lane.
    """
    if event.kind == AI_KIND:
        return _Lane(AI_KIND, resolve_destination(_recorded_ai_destination(event.payload)))
    return _Lane(event.kind, as_destination(event.payload.get("key"), event.payload.get("url")))


def _circuit_is_open(lane: _Lane) -> bool:
    """Whether the lane's circuit is open, so a batch sends one of its records to find out whether it answers."""
    return lane.kind == AI_KIND and is_open(lane.destination)


def _discard_if_overflow(event: BufferedEvent) -> None:
    if event.kind == OVERFLOW_KIND:
        event.payload["task"].discard()


def _settle_evicted(events: List[BufferedEvent]) -> None:
    """Count evicted events in the metering status and drop their overflow tasks.

    Called only after the buffer lock is released: a thread inside
    ``get_metering_status`` holds the status lock and can be interrupted by a
    finalizer that meters into the buffer, so taking the status lock under the
    buffer lock could leave the two threads waiting for each other.
    """
    if events:
        record_metering_eviction(len(events))
    _discard_overflow(events)


def _discard_overflow(events: List[BufferedEvent]) -> None:
    for event in events:
        _discard_if_overflow(event)


class _OverflowBuild:
    """Builds overflow tasks in order on one thread; anyone can stop it and take back the unstarted ones."""

    def __init__(self, overflow: List[BufferedEvent]):
        self._overflow = overflow
        # Reentrant: the opt-in SIGTERM handler can run the exit drain, which
        # reclaims and counts builds, on a main thread inside one of these.
        self._lock = threading.RLock()
        self._next = 0
        self._built = 0
        self._cut_short = 0
        self._stopped = False
        self._finished = threading.Event()

    def run(self, until: Optional[float] = None) -> None:
        """Build every task; with ``until``, a ``time.monotonic()`` value, start none after it and bound each by it."""
        try:
            while True:
                with self._lock:
                    if self._stopped or self._next == len(self._overflow):
                        return
                    timeout = None if until is None else until - time.monotonic()
                    if timeout is not None and timeout <= 0:
                        return
                    event = self._overflow[self._next]
                    self._next += 1
                cut_short = self._materialize(event, timeout)
                with self._lock:
                    self._built += 1
                    self._cut_short += cut_short
        finally:
            self._finished.set()

    @staticmethod
    def _materialize(event: BufferedEvent, timeout: Optional[float]) -> int:
        """Build one task; 1 when the deadline cut it short, else 0."""
        try:
            event.payload["task"].materialize(event.enqueued_at, timeout)
        except BuildDeadlineExceeded:
            return 1
        return 0

    def wait(self, timeout: Optional[float]) -> None:
        self._finished.wait(timeout)

    def add(self, event: BufferedEvent) -> None:
        """Take on one more task, built after the ones already taken unless the build was stopped."""
        with self._lock:
            self._overflow.append(event)

    def reclaim(self) -> List[BufferedEvent]:
        """Stop starting tasks and hand back the unstarted ones; later calls return only tasks added since."""
        with self._lock:
            self._stopped = True
            unstarted = self._overflow[self._next:]
            self._overflow = self._overflow[:self._next]
            return unstarted

    def set_aside_blocking(self) -> List[BufferedEvent]:
        """Hand back the unstarted tasks that block synchronously; the others stay in this build."""
        with self._lock:
            unstarted = self._overflow[self._next:]
            blocking = [event for event in unstarted if event.payload["task"].blocks_synchronously]
            if blocking:
                kept = [event for event in unstarted if not event.payload["task"].blocks_synchronously]
                self._overflow = self._overflow[:self._next] + kept
            return blocking

    def unbuilt(self) -> int:
        """Tasks this build took on and has not finished, excluding any reclaimed."""
        with self._lock:
            return len(self._overflow) - self._built

    def cut_short(self) -> int:
        """Tasks the deadline stopped before they buffered their event."""
        with self._lock:
            return self._cut_short


class _BuildWorker:
    """One long-lived daemon thread that runs overflow builds in turn.

    It starts with the first overflowed task, so the exit drain never has to
    start a thread to build: an interpreter shutting down may refuse to
    (Python 3.12.0 to 3.12.2 do, from ``atexit``), as may a process at its
    thread limit.
    """

    def __init__(self) -> None:
        self._jobs: "queue.SimpleQueue[Callable[[], None]]" = queue.SimpleQueue()
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._starting = False
        self._unfinished_jobs = 0

    def ensure_started(self) -> bool:
        """Start the thread unless it is running or starting; False when no thread can be started now.

        A call re-entered while this thread is starting the build thread (a
        finalizer that meters) counts on that thread; should it fail to
        start, the caller's build wait is what bounds the queued job.
        """
        with self._lock:
            if self._starting or (self._thread is not None and self._thread.is_alive()):
                return True
            self._starting = True
            try:
                return self._start()
            finally:
                self._starting = False

    def _start(self) -> bool:
        thread = threading.Thread(target=self._work, name="MeteringOverflowBuild", daemon=True)
        try:
            thread.start()
        except RuntimeError as exc:
            logger.debug("Could not start the overflow build thread: %s", exc)
            return False
        self._thread = thread
        return True

    def submit(self, job: Callable[[], None]) -> bool:
        """Queue ``job`` behind the ones already queued; False when there is no thread to run it."""
        if not self.ensure_started():
            return False
        with self._lock:
            self._unfinished_jobs += 1
        self._jobs.put(job)
        return True

    def is_busy(self) -> bool:
        """Whether a job is running or queued, so a new one would wait for it."""
        with self._lock:
            return self._unfinished_jobs > 0

    def is_current_thread(self) -> bool:
        return self._thread is threading.current_thread()

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                job()
            except BaseException as exc:  # noqa: BLE001 - the builds queued behind this one still need the thread
                logger.warning("Overflow build failed: %s", exc)
            finally:
                del job
                with self._lock:
                    self._unfinished_jobs -= 1


def _event_loop_running_here() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _is_redirect(status_code: int) -> bool:
    return 300 <= status_code < 400


def _status_is_retryable(status_code: int, headers: Any) -> bool:
    """Mirror the vendored HTTP client's _should_retry status semantics, except that a redirect is never retried."""
    if _is_redirect(status_code):
        # The same address answers the same way: holding the record would
        # keep it, captured prompts included, for a day and open the circuit
        # for good records.
        return False
    should_retry_header = ""
    if headers is not None:
        should_retry_header = headers.get("x-should-retry", "")
    if should_retry_header == "true":
        return True
    if should_retry_header == "false":
        return False
    # A Retry-After header is an explicit backend invitation to retry,
    # whatever the status code (e.g. 409 idempotency_key_in_progress).
    if headers is not None and headers.get("retry-after"):
        return True
    return status_code in _RETRYABLE_STATUS_CODES or status_code >= 500


def is_retryable_failure(exc: BaseException) -> bool:
    """Whether a metering delivery failure is worth buffering for replay.

    Transient failures (connection/timeout errors, 408/409/429, 5xx, or an
    explicit ``x-should-retry: true``) qualify. Permanent failures -- other
    4xx such as 401/403/404/422, and every redirect -- must never be buffered.
    """
    # Vendored metering-client exceptions (AI events).
    from revenium_middleware._metering._exceptions import (
        APIConnectionError,
        APIStatusError,
    )

    if isinstance(exc, APIConnectionError):
        return True
    if isinstance(exc, APIStatusError):
        response = getattr(exc, "response", None)
        if response is None:
            return False
        return _status_is_retryable(response.status_code, response.headers)

    # Raw httpx failures (tool events).
    if isinstance(exc, httpx.HTTPStatusError):
        return _status_is_retryable(exc.response.status_code, exc.response.headers)
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True

    return False


def endpoint_answered(exc: BaseException) -> bool:
    """Whether a failed delivery got an HTTP answer, which shows the endpoint reachable whatever the answer said."""
    return isinstance(getattr(getattr(exc, "response", None), "status_code", None), int)


def _failure_without_address(error: BaseException) -> str:
    """The failure's class and HTTP status: an HTTP error's own text quotes the request URL, path included."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    name = type(error).__name__
    return f"{name} (HTTP {status})" if isinstance(status, int) else name


def _redirect_target(response: httpx.Response) -> str:
    location = response.headers.get("location")
    if not location:
        return "with no Location header"
    try:
        target = address_origin(response.request.url.join(location))
        if target == address_origin(response.request.url):
            return "pointing to another path at the same address"
        return f"pointing to {target}"
    except Exception:  # noqa: BLE001 - an unreadable Location must not hide the warning
        return "pointing to an address that is not a valid URL"


def warn_if_redirected(exc: BaseException) -> bool:
    """Log one WARNING and return True when a metering request failed because it was answered with a redirect.

    The metering clients never follow a redirect, so the record was not
    delivered. Only the scheme, host and port of each address are logged:
    never the path, which a gateway address can carry a credential in, a query
    string, credentials, headers or the response body.
    """
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int) or not _is_redirect(status_code):
        return False
    try:
        asked = address_origin(response.request.url)
    except Exception:  # noqa: BLE001 - a response built without its request still deserves the warning
        asked = "the Revenium address"
    logger.warning(
        "Revenium metering request to %s was answered with a %d redirect %s; the SDK does not follow redirects, "
        "so the record was not sent anywhere else and was dropped. Set the Revenium address to the final address.",
        asked,
        status_code,
        _redirect_target(response),
    )
    return True


class _ReplayClients:
    """Clients for AI records held under another key than the current client's, one per Revenium address.

    Shared for one flush and closed when it ends: building a client costs
    milliseconds of CPU in TLS setup, which a client per held record multiplied.
    """

    def __init__(self) -> None:
        self._clients: Dict[str, Any] = {}
        self._lock = threading.Lock()
        # Apart from _lock, so that closing the clients at the end of a flush
        # does not wait for a build that its deadline left running.
        self._build_lock = threading.Lock()

    def get(self, api_key: str, base_url: str) -> Any:
        """Return the client for ``base_url``; its own key is whichever record built it, so set the key per request."""
        from revenium_middleware._core.metering import _new_client

        with self._build_lock:
            with self._lock:
                client = self._clients.get(base_url)
            if client is None:
                client = _new_client(api_key, base_url)
                with self._lock:
                    self._clients[base_url] = client
            return client

    def close_all(self) -> None:
        with self._lock:
            clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            try:
                client.close()
            except Exception as exc:  # noqa: BLE001 - must not keep the flush lock held
                logger.debug("Closing a replay client failed: %s", exc)


def _replay_ai_event(payload: Dict[str, Any], timeout_seconds: float, replay_clients: _ReplayClients) -> None:
    """Re-submit a buffered AI event under the key and endpoint it was recorded with."""
    from revenium_middleware._core.metering import get_client

    destination = _recorded_ai_destination(payload)
    if destination is None:
        raise _no_recorded_destination()

    current = get_client()
    if destination_of(current) == destination:
        _send_ai_replay(current, payload, timeout_seconds)
        return
    _send_ai_replay(replay_clients.get(*destination), payload, timeout_seconds)


def _send_ai_replay(client: Any, payload: Dict[str, Any], timeout_seconds: float) -> None:
    # The buffer's own replay cycle is the retry loop; client-side retries
    # would multiply the per-call timeout and overrun a flush deadline.
    sender = client.with_options(api_key=payload["api_key"], max_retries=0)
    method = getattr(sender.ai, f"create_{payload['operation']}")
    kwargs = dict(payload["args"])
    # Replay owns the timeout: the flush budget must win over any frozen
    # caller-supplied value (which applied to the original call, not replay).
    kwargs["timeout"] = _time_left_for_call(timeout_seconds)
    method(**kwargs)


def _replay_tool_event(payload: Dict[str, Any], timeout_seconds: float) -> None:
    """Re-POST a buffered tool event to the endpoint, and under the key, it was dispatched with."""
    from revenium_middleware._core.tool_event_transport import post_tool_event

    post_tool_event(payload, timeout_seconds)


def _default_replay(event: BufferedEvent, timeout_seconds: float, replay_clients: _ReplayClients) -> None:
    if event.kind == AI_KIND:
        _replay_ai_event(event.payload, timeout_seconds, replay_clients)
    elif event.kind == TOOL_KIND:
        _replay_tool_event(event.payload, timeout_seconds)
    else:  # unknown kinds are a programming error; treat as permanent
        raise ValueError(f"Unknown buffered event kind: {event.kind!r}")


class _ReplayOutcome(NamedTuple):
    """``answered``: lanes whose endpoint delivered or refused a record."""

    sent: int
    discarded: int
    retry: List[BufferedEvent]
    status: List[Optional[Tuple[BaseException, str]]]
    unreachable: Set[_Lane]
    answered: Set[_Lane]


class _Batch(NamedTuple):
    """Events taken to replay together, with their lanes; ``probes``: the indexes of those sent to probe a circuit.

    ``expired`` and ``unsendable`` are the events met on the way that are
    dropped instead: too old, or AI records the default replay cannot send.
    """

    events: List[BufferedEvent]
    lanes: List[_Lane]
    expired: List[BufferedEvent]
    unsendable: List[BufferedEvent]
    probes: Set[int]


class _NotAttempted(Exception):
    """The flush deadline passed before this event's replay could start."""


def _time_for_one_call(timeout_seconds: float, deadline: Optional[float]) -> Optional[float]:
    """``timeout_seconds``, capped by what is left before ``deadline`` (``time.monotonic()``); None once it passed."""
    if deadline is None:
        return timeout_seconds
    left = deadline - time.monotonic()
    if left <= 0:
        return None
    return max(MIN_REPLAY_TIMEOUT_SECONDS, min(timeout_seconds, left))


# The deadline of the flush whose replay runs on this thread: building the
# replay's client can wait on another replay's build, which uses up its time.
_replay_deadline: "contextvars.ContextVar[Optional[float]]" = contextvars.ContextVar(
    "revenium_replay_deadline", default=None
)


def _time_left_for_call(timeout_seconds: float) -> float:
    """``timeout_seconds``, capped by what is left of this replay's flush; raises ``_NotAttempted`` once it passed."""
    timeout = _time_for_one_call(timeout_seconds, _replay_deadline.get())
    if timeout is None:
        raise _NotAttempted()
    return timeout


def _join_by(threads: List[threading.Thread], deadline: Optional[float]) -> None:
    for thread in threads:
        thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))


class _Replays(NamedTuple):
    """Replays started together: each event's error or None, whether its replay ended, and its thread if it had one.

    ``threads_failed_to_start``: a replay thread could not start, so the
    rest of the batch replayed one at a time on the flush thread, except the
    ``deferred`` probes, which did not replay at all.
    """

    errors: List[Optional[Exception]]
    ended_flags: List[bool]
    threads: List[Optional[threading.Thread]]
    threads_failed_to_start: bool
    deferred: FrozenSet[int] = frozenset()

    def result(self, index: int) -> Optional[Exception]:
        """The event's error, or None once delivered; ``_NotAttempted`` while its replay has not ended."""
        return self.errors[index] if self.ended_flags[index] else _NotAttempted()


def _start_replays(
    replay_fn: Callable[[BufferedEvent, float], None],
    batch: List[BufferedEvent],
    timeout_seconds: float,
    deadline: Optional[float],
    replay_ended_signal: threading.Event,
    probes: Set[int],
    defer_unstarted_probes: bool,
) -> _Replays:
    """Replay ``batch`` with one thread per event; set ``replay_ended_signal`` as each ends.

    A batch of one replays here instead, unless it holds one of the
    ``probes``: a probe must not hold the flush, whose next batches go on
    while it replays.

    From the first thread that cannot start (Python 3.12.0 to 3.12.2 inside
    atexit), the rest of the batch replays here, one at a time, each call
    capped by what is left before ``deadline``; events it leaves untried fail
    with ``_NotAttempted``. The probes among them, which can hang until the
    deadline, replay after the others, or not at all if
    ``defer_unstarted_probes``.
    """
    errors: List[Optional[Exception]] = [_NotAttempted() for _ in batch]
    ended_flags = [False] * len(batch)
    threads: List[Optional[threading.Thread]] = [None] * len(batch)

    def replay(index: int) -> None:
        try:
            timeout = _time_for_one_call(timeout_seconds, deadline)
            if timeout is None:
                return
            token = _replay_deadline.set(deadline)
            try:
                replay_fn(batch[index], timeout)
            except Exception as exc:  # noqa: BLE001 - classified by the flush that waits on the batch
                errors[index] = exc
            else:
                errors[index] = None
            finally:
                _replay_deadline.reset(token)
        finally:
            ended_flags[index] = True
            replay_ended_signal.set()

    on_threads = len(batch) > 1 or bool(probes)
    inline_from = len(batch) if on_threads else 0
    for index in range(inline_from):
        thread = threading.Thread(target=replay, args=(index,), name="MeteringReplay", daemon=True)
        try:
            thread.start()
        except RuntimeError:
            inline_from = index
            break
        threads[index] = thread
    unstarted_probes = [index for index in range(inline_from, len(batch)) if index in probes]
    deferred = frozenset(unstarted_probes) if defer_unstarted_probes else frozenset()
    for index in range(inline_from, len(batch)):
        if index not in probes:
            replay(index)
    for index in unstarted_probes:
        if index not in deferred:
            replay(index)
    return _Replays(errors, ended_flags, threads, on_threads and inline_from < len(batch), deferred)


class _ProbeInFlight(NamedTuple):
    """A probe still replaying when the rest of its batch was settled."""

    event: BufferedEvent
    lane: _Lane
    replays: _Replays
    index: int

    def has_ended(self) -> bool:
        return self.replays.ended_flags[self.index]


def _probe_slots(width: int) -> int:
    """How many of a batch's ``width`` slots open circuits' probes may hold at once; the rest go to other records."""
    return max(1, width - REPLAY_SLOTS_KEPT_FROM_PROBES)


def _slots_kept_from_probes(width: int) -> int:
    return width - _probe_slots(width)


def _record_slots(width: int, probes_in_flight: int, threads_failed_to_start: bool) -> int:
    """How many records the next batch of ``width`` may take beside the ``probes_in_flight``.

    Each probe in flight holds a slot of its own, except once threads failed
    to start: the batch then replays on the flush's own thread, which no
    probe running on a thread of its own occupies. A wider flush can leave
    more probes in flight than this width has probe slots; the slots kept
    from probes stay free of those too, so until they end the replays in
    flight exceed ``width``, by no more than the wider flush's own width.
    """
    if threads_failed_to_start:
        return width
    return max(width - probes_in_flight, _slots_kept_from_probes(width))


class _Tally:
    """What a flush has replayed, discarded and expired so far, and the outcomes the metering status records."""

    def __init__(self) -> None:
        self.sent = 0
        self.discarded = 0
        self.expired = 0
        self.statuses: List[Optional[Tuple[BaseException, str]]] = []

    def add(self, outcome: "_ReplayOutcome") -> None:
        self.sent += outcome.sent
        self.discarded += outcome.discarded
        self.statuses.extend(outcome.status)

    def add_expired(self, statuses: List[Optional[Tuple[BaseException, str]]]) -> None:
        self.expired += len(statuses)
        self.statuses.extend(statuses)

    def add_discarded(self, statuses: List[Optional[Tuple[BaseException, str]]]) -> None:
        self.discarded += len(statuses)
        self.statuses.extend(statuses)


def _sort_outcomes(
    batch: List[BufferedEvent], lanes: List[_Lane], errors: List[Optional[Exception]]
) -> _ReplayOutcome:
    sent = discarded = 0
    retry: List[BufferedEvent] = []
    status: List[Optional[Tuple[BaseException, str]]] = []
    unreachable: Set[_Lane] = set()
    answered: Set[_Lane] = set()
    for event, lane, error in zip(batch, lanes, errors):
        if error is None:
            sent += 1
            answered.add(lane)
            status.append(None)
        elif isinstance(error, _NotAttempted):
            retry.append(event)
        elif is_retryable_failure(error):
            logger.debug(
                "Buffer flush paused replaying %s events%s for the rest of this flush; their endpoint is still "
                "unreachable: %s",
                event.kind,
                describe_destination(lane.destination),
                _failure_without_address(error),
            )
            retry.append(event)
            unreachable.add(lane)
        else:
            discarded += 1
            status.append((error, event.kind))
            if endpoint_answered(error):
                answered.add(lane)
            if not warn_if_redirected(error):
                logger.debug("Discarded buffered event after permanent failure: %s", error)
    return _ReplayOutcome(sent, discarded, retry, status, unreachable, answered)


def _got_an_answer(error: Optional[Exception]) -> bool:
    """Whether a replay with this result reached its endpoint: delivered, or refused for good by an answer from it."""
    if error is None:
        return True
    return not isinstance(error, _NotAttempted) and not is_retryable_failure(error) and endpoint_answered(error)


def _report_to_circuits(outcome: _ReplayOutcome) -> None:
    """A lane whose endpoint answered any record is reachable; one whose records all failed counts one failure.

    Records of an answering lane that failed with a retryable error in the
    same batch are parked with the lane for the rest of the flush, unless the
    answer came from the lane's probe, and return in entry order when the
    flush ends.
    """
    for lane in outcome.answered | outcome.unreachable:
        if lane.kind != AI_KIND:
            continue
        if lane in outcome.answered:
            get_circuit(lane.destination).record_success()
        else:
            get_circuit(lane.destination).record_failure()


def _discard_unsendable(events: List[BufferedEvent]) -> List[Optional[Tuple[BaseException, str]]]:
    """The errors status records for ``events``: AI records taken out that the default replay cannot send."""
    statuses: List[Optional[Tuple[BaseException, str]]] = []
    for event in events:
        error = _no_recorded_destination()
        logger.debug("Discarded buffered event after permanent failure: %s", error)
        statuses.append((error, event.kind))
    return statuses


def _expiry_error(kind: str, max_age_seconds: float) -> TimeoutError:
    """Expiry is a terminal failure with no delivery exception in hand; this one carries the signal."""
    return TimeoutError(
        f"buffered {kind} metering event expired after {max_age_seconds:.0f}s without successful replay"
    )


class MeteringBuffer:
    """Thread-safe bounded FIFO buffer with a periodic replay thread.

    Pushes may be re-entered on the same thread, so its locks are reentrant:
    stream wrappers meter from finalizers, which the garbage collector runs
    on whichever thread it interrupts, including one inside a push.
    """

    def __init__(
        self,
        max_size: int = DEFAULT_MAX_SIZE,
        flush_interval: float = DEFAULT_FLUSH_INTERVAL,
        max_age_seconds: float = DEFAULT_MAX_AGE_SECONDS,
        replay_fn: Optional[Callable[[BufferedEvent, float], None]] = None,
        now_fn: Callable[[], float] = time.time,
        replay_concurrency: Optional[int] = None,
        replay_timeout_seconds: Optional[float] = None,
        exit_replay_concurrency: Optional[int] = None,
    ):
        """Without ``replay_concurrency``, replay ``REPLAY_CONCURRENCY`` events at once with the default replay, else 1.

        ``exit_replay_concurrency`` is the width of a flush with a deadline;
        by default ``EXIT_REPLAY_CONCURRENCY`` with the default replay, else
        ``replay_concurrency``. ``replay_timeout_seconds`` caps one replay
        attempt; by default, ``REVENIUM_METERING_TIMEOUT_SECONDS``.
        """
        if replay_timeout_seconds is None:
            from revenium_middleware._core.metering import metering_client_timeout

            replay_timeout_seconds = metering_client_timeout().read
        self._replay_timeout_seconds = replay_timeout_seconds
        self._max_size = max_size
        self._flush_interval = flush_interval
        self._max_age_seconds = max_age_seconds
        self._replay_clients = _ReplayClients()
        self._replay_fn = replay_fn or functools.partial(_default_replay, replay_clients=self._replay_clients)
        self._discards_records_without_a_destination = replay_fn is None
        if replay_concurrency is None:
            replay_concurrency = REPLAY_CONCURRENCY if replay_fn is None else 1
        self._replay_concurrency = replay_concurrency
        if exit_replay_concurrency is None:
            exit_replay_concurrency = (
                max(replay_concurrency, EXIT_REPLAY_CONCURRENCY) if replay_fn is None else replay_concurrency
            )
        self._exit_replay_concurrency = exit_replay_concurrency
        self._now_fn = now_fn

        self._events: Deque[BufferedEvent] = deque()
        # Records of a lane whose endpoint failed during the running flush,
        # in entry order like the other queues; the flush merges them back into
        # _events by entry order when it ends, and eviction takes the record
        # that entered first whichever queue holds it.
        self._parked: Deque[BufferedEvent] = deque()
        # Records of an open circuit's lane met behind the record the running
        # batch sends to probe it; when the batch settles they go back to the
        # front if it got through, else they are parked with it.
        self._awaiting_probe: Deque[BufferedEvent] = deque()
        # Records of open circuits' lanes met while every slot a probe may
        # take was in use; they go back to the queue once a slot frees or
        # their circuit closes.
        self._awaiting_probe_slot: Deque[BufferedEvent] = deque()
        self._lanes_awaiting_probe_slot: Set[_Lane] = set()
        # Probes a flush left still replaying when it ended: at its deadline,
        # or when the exit drain took over; the next flush settles them.
        self._probes_handed_over: List[_ProbeInFlight] = []
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._active_builds: Set[_OverflowBuild] = set()
        self._exit_build_started = False
        self._build_worker = _BuildWorker()
        self._was_full = False
        self._evicted_unreported = 0
        self._replays_in_flight = 0
        self._timed_flushes_waiting = 0
        self._replay_requested = threading.Event()
        self._replay_progress = threading.Event()
        self._appended = 0

        self._total_buffered = 0
        self._total_replayed = 0
        self._total_evicted = 0
        self._total_expired = 0
        self._total_discarded = 0
        self._total_overflowed = 0
        self._total_cut_short = 0

    def push_overflow(self, task: OverflowTask) -> None:
        """Hold a task the delivery queue had no room for until a flush builds it."""
        with self._lock:
            self._total_overflowed += 1
        self._build_worker.ensure_started()
        self.push(OVERFLOW_KIND, {"task": task})

    def push(self, kind: str, payload: Dict[str, Any]) -> None:
        """Buffer one undelivered event, evicting the oldest when full."""
        self._append(kind, payload, self._now_fn(), counted=False)

    def _append(self, kind: str, payload: Dict[str, Any], enqueued_at: float, counted: bool) -> None:
        with self._lock:
            evicted = self._evict_down_to(self._max_size - 1)
            self._events.append(BufferedEvent(kind, payload, enqueued_at))
            self._appended += 1
            if not counted:
                self._total_buffered += 1
            depth = self._held()
        self._replay_progress.set()
        _settle_evicted(evicted)
        logger.debug("Buffered undelivered %s metering event (buffer depth: %d)", kind, depth)
        self._ensure_flush_thread()

    def flush(self, deadline_seconds: Optional[float] = None, exit_drain: bool = False) -> Dict[str, int]:
        """Replay buffered events oldest-first within each lane.

        A lane is the tool events, or the AI records of one key and address.
        Lanes go to endpoints that can fail apart, so a retryable failure
        (endpoint still unreachable) stops replaying that lane only: its
        events are parked, each visited once, and are merged back into the queue
        in entry order when the flush ends, while the other lanes' events behind them
        are still replayed. Stops when every lane has failed, on the deadline,
        or when the buffer is drained. Permanent failures, expired events and
        AI records the default replay cannot send are discarded; a refusal
        still shows the lane's endpoint answering.
        Up to ``replay_concurrency`` events are replayed at once, or
        ``exit_replay_concurrency`` with a deadline (the exit drain,
        ``flush_metering()``), no more than one of each lane whose delivery
        circuit is open, and one at a time once a replay thread could not
        start, when the probes no thread could start wait until the others
        have had their turn. Such a probe does not hold up the other lanes: it replays on a
        thread of its own even alone in its batch, the next batches fill its
        batch's other slots from them while it is still replaying, records
        buffered meanwhile included, and probes never hold the last ``REPLAY_SLOTS_KEPT_FROM_PROBES``
        slots of a batch wider than that. Any other replay holds its batch until it ends, which an
        address that hangs before its circuit opens makes the replay timeout,
        capped by the deadline. Serialized: concurrent flushes queue up, and one with
        a deadline stops waiting for the flush in progress when the deadline
        passes, replaying nothing; a flush without a deadline stops after its
        current batch once the exit drain has started, and does not start
        replaying after that, so that drain replays the rest at its own width.
        Nor does it wait for its probes still replaying then: the exit drain
        takes them over, waits on them within its deadline and settles them.
        A flush without a deadline left with nothing but probes still
        replaying also gives way to a flush with a deadline waiting for it,
        which takes them over the same way.
        A flush whose deadline passes leaves its probes still replaying to the
        next flush the same way, so their records are not sent again while
        they replay. Only the ``exit_drain``, the last flush, which the exit
        handler alone runs, settles them as not attempted instead.
        """
        started = time.monotonic()

        def remaining_budget() -> Optional[float]:
            if deadline_seconds is None:
                return None
            return max(0.0, deadline_seconds - (time.monotonic() - started))

        self.materialize_overflow(remaining_budget())
        if deadline_seconds is None:
            acquired = self._flush_lock.acquire()
        else:
            budget_left = deadline_seconds - (time.monotonic() - started)
            acquired = budget_left > 0 and self._acquire_flush_lock_with_a_deadline(budget_left)
        if not acquired:
            logger.debug("Buffer flush skipped: another flush was still running at the %ss deadline",
                         deadline_seconds)
            return {"sent": 0, "expired": 0, "discarded": 0, "remaining": self.undelivered()}
        with self._lock:
            late_overflow = self._register_build([])
        try:
            tally = self._replay(deadline_seconds, started, late_overflow, exit_drain)
        finally:
            try:
                self._unpark()
            finally:
                try:
                    self._close_replay_clients_unless_probes_were_handed_over()
                finally:
                    self._flush_lock.release()

        # Status recording is deferred until _flush_lock is released:
        # record_metering_error() runs subscriber callbacks synchronously, and
        # a callback that calls back into this buffer would self-deadlock on
        # the non-reentrant lock.
        for status in tally.statuses:
            if status is None:
                record_metering_success()
            else:
                error, kind = status
                record_metering_error(error, operation=kind)
        # Built outside _flush_lock for the same reason status is recorded
        # there: a task that fails reports to subscriber callbacks
        # synchronously. Building only pushes the event back as a regular
        # one, so it is neither a replay nor a delivery success.
        self._build_unless_exiting(late_overflow, remaining_budget())

        remaining = self.undelivered()
        if tally.sent or tally.expired or tally.discarded:
            logger.debug(
                "Buffer flush: %d replayed, %d expired, %d discarded, %d remaining",
                tally.sent, tally.expired, tally.discarded, remaining,
            )
        return {"sent": tally.sent, "expired": tally.expired, "discarded": tally.discarded, "remaining": remaining}

    def _replay(
        self, deadline_seconds: Optional[float], started: float, late_overflow: _OverflowBuild, exit_drain: bool
    ) -> _Tally:
        """Replay batches until the buffer is drained, every lane is paused, or the flush must stop.

        A lane is paused for the rest of the flush once its endpoint fails
        with a retryable error, or its probe ends without an answer from it.
        """
        tally = _Tally()
        paused: Set[_Lane] = set()
        in_flight = self._take_probes_handed_over()
        deadline = None if deadline_seconds is None else started + deadline_seconds
        threads_failed_to_start = False
        probes_wait_for_the_others = False
        try:
            while self._may_replay_more(deadline_seconds, started):
                self._settle_probes([probe for probe in in_flight if probe.has_ended()], in_flight, tally, paused)
                width = self._batch_size(deadline_seconds, threads_failed_to_start)
                appended_before_scan = self._appended
                batch = self._take_replay_batch(
                    _record_slots(width, len(in_flight), threads_failed_to_start),
                    0 if probes_wait_for_the_others else max(0, _probe_slots(width) - len(in_flight)),
                    paused, {probe.lane for probe in in_flight}, late_overflow,
                )
                tally.add_expired(self._expire(batch.expired))
                tally.add_discarded(_discard_unsendable(batch.unsendable))
                if not batch.events:
                    if probes_wait_for_the_others and self._holds_records_awaiting_a_probe_slot():
                        probes_wait_for_the_others = False
                        continue
                    if not in_flight:
                        break
                    self._wait_for_a_probe_or_a_push(in_flight, appended_before_scan, deadline)
                    if self._gives_way(deadline):
                        break
                    continue
                replays = _start_replays(
                    self._replay_fn, batch.events, self._replay_timeout(deadline_seconds, started), deadline,
                    self._replay_progress, batch.probes, defer_unstarted_probes=not threads_failed_to_start,
                )
                threads_failed_to_start = threads_failed_to_start or replays.threads_failed_to_start
                probes_wait_for_the_others = probes_wait_for_the_others or bool(replays.deferred)
                in_flight.extend(self._settle_batch(batch, replays, deadline, tally, paused))
        finally:
            if deadline is not None:
                _join_by([probe.replays.threads[probe.index] for probe in in_flight], deadline)
            self._settle_probes([probe for probe in in_flight if probe.has_ended()], in_flight, tally, paused)
            if exit_drain:
                self._settle_probes(list(in_flight), in_flight, tally, paused)
            else:
                self._hand_over_probes(in_flight)
        return tally

    def _acquire_flush_lock_with_a_deadline(self, timeout: float) -> bool:
        """Wait up to ``timeout`` for ``_flush_lock``; a flush without a deadline waiting on its probes gives way."""
        with self._lock:
            self._timed_flushes_waiting += 1
        try:
            self._replay_progress.set()
            return self._flush_lock.acquire(timeout=timeout)
        finally:
            with self._lock:
                self._timed_flushes_waiting -= 1

    def _gives_way(self, deadline: Optional[float]) -> bool:
        """Whether a flush without a ``deadline`` must stop and hand its probes over: to the exit drain, or to a flush
        with a deadline waiting for ``_flush_lock``."""
        if deadline is not None:
            return False
        with self._lock:
            return _exit_drain_started() or self._timed_flushes_waiting > 0

    def _hand_over_probes(self, in_flight: List[_ProbeInFlight]) -> None:
        """Leave the probes still replaying to the next flush, still counted as undelivered, so none is sent twice."""
        with self._lock:
            self._probes_handed_over.extend(in_flight)
        in_flight.clear()

    def _take_probes_handed_over(self) -> List[_ProbeInFlight]:
        with self._lock:
            taken, self._probes_handed_over = self._probes_handed_over, []
        return taken

    def _close_replay_clients_unless_probes_were_handed_over(self) -> None:
        """Keep the clients open while a handed-over probe may still send through one; its flush closes them."""
        with self._lock:
            if self._probes_handed_over:
                return
        self._replay_clients.close_all()

    def _wait_for_a_probe_or_a_push(
        self, in_flight: List[_ProbeInFlight], appended_before_scan: int, deadline: Optional[float]
    ) -> None:
        """Return once a probe ``in_flight`` ended, an event was buffered since the last scan, or a lane waiting
        for a probe slot had its circuit closed, once a flush without ``deadline`` must give way, or at ``deadline``."""
        self._replay_progress.clear()
        if (
            self._gives_way(deadline)
            or self._appended != appended_before_scan
            or any(probe.has_ended() for probe in in_flight)
            or self._recovered_lanes_awaiting_probe_slot()
        ):
            return
        self._replay_progress.wait(None if deadline is None else max(0.0, deadline - time.monotonic()))

    def _settle_batch(
        self, batch: "_Batch", replays: _Replays, deadline: Optional[float], tally: _Tally, paused: Set[_Lane]
    ) -> List[_ProbeInFlight]:
        """Wait for the batch's replays, its probes excepted, and settle the ended ones; return the probes still out.

        Deferred probes wait for a probe slot again, with the events behind them.
        """
        _join_by([
            thread for index, thread in enumerate(replays.threads)
            if thread is not None and index not in batch.probes
        ], deadline)
        if replays.deferred:
            self._return_to_awaiting_probe_slot(
                [batch.events[index] for index in sorted(replays.deferred)],
                {batch.lanes[index] for index in replays.deferred},
            )
        still_probing = [
            index for index in sorted(batch.probes)
            if not replays.ended_flags[index] and index not in replays.deferred
        ]
        settled = [
            index for index in range(len(batch.events))
            if index not in still_probing and index not in replays.deferred
        ]
        settled_probes = [index for index in settled if index in batch.probes]
        self._settle(
            [batch.events[index] for index in settled],
            [batch.lanes[index] for index in settled],
            [replays.result(index) for index in settled],
            {batch.lanes[index] for index in settled_probes},
            {batch.lanes[index] for index in settled_probes if _got_an_answer(replays.result(index))},
            tally, paused,
        )
        return [_ProbeInFlight(batch.events[index], batch.lanes[index], replays, index) for index in still_probing]

    def _settle_probes(
        self, finished: List[_ProbeInFlight], in_flight: List[_ProbeInFlight], tally: _Tally, paused: Set[_Lane]
    ) -> None:
        """Settle the ``finished`` probes, any still replaying as not attempted, and drop them from ``in_flight``."""
        if not finished:
            return
        for probe in finished:
            in_flight.remove(probe)
        self._settle(
            [probe.event for probe in finished],
            [probe.lane for probe in finished],
            [probe.replays.result(probe.index) for probe in finished],
            {probe.lane for probe in finished},
            {probe.lane for probe in finished if _got_an_answer(probe.replays.result(probe.index))},
            tally, paused,
        )

    def _settle(
        self,
        events: List[BufferedEvent],
        lanes: List[_Lane],
        errors: List[Optional[Exception]],
        probe_lanes: Set[_Lane],
        answered_probe_lanes: Set[_Lane],
        tally: _Tally,
        paused: Set[_Lane],
    ) -> None:
        """``answered_probe_lanes``: the ``probe_lanes`` whose own probe got an answer. Another record of the lane
        delivered in the same batch closes its circuit, but only the probe's answer resumes the lane in this flush."""
        if not events:
            return
        outcome = _sort_outcomes(events, lanes, errors)
        unparking = answered_probe_lanes & (paused | outcome.unreachable)
        paused.difference_update(answered_probe_lanes)
        paused.update(self._settle_replays(outcome, probe_lanes, answered_probe_lanes, unparking))
        tally.add(outcome)

    @staticmethod
    def _may_replay_more(deadline_seconds: Optional[float], started: float) -> bool:
        """Until the deadline; without one, until the exit drain starts, which then replays the rest at its width."""
        if deadline_seconds is None:
            return not _exit_drain_started()
        return time.monotonic() - started < deadline_seconds

    def _batch_size(self, deadline_seconds: Optional[float], threads_failed_to_start: bool) -> int:
        if threads_failed_to_start:
            return 1
        if deadline_seconds is None:
            return self._replay_concurrency
        return self._exit_replay_concurrency

    def _replay_timeout(self, deadline_seconds: Optional[float], started: float) -> float:
        """Cap each replay call so a single slow network call cannot blow through the flush deadline.

        The remaining budget strictly bounds the call: a tiny timeout just
        fails fast, which is better than letting a slow call overrun the deadline.
        Never below ``MIN_REPLAY_TIMEOUT_SECONDS``, even once the budget is spent.
        """
        if deadline_seconds is None:
            return self._replay_timeout_seconds
        remaining = deadline_seconds - (time.monotonic() - started)
        return max(MIN_REPLAY_TIMEOUT_SECONDS, min(self._replay_timeout_seconds, remaining))

    def _take_replay_batch(
        self,
        size: int,
        probe_slots: int,
        paused: Set[_Lane],
        lanes_with_a_probe_in_flight: Set[_Lane],
        late_overflow: _OverflowBuild,
    ) -> "_Batch":
        """Take up to ``size`` of the oldest replayable events with their lanes, plus those met on the way to drop.

        Events of ``paused`` lanes are parked. Expired events, and AI records
        the default replay cannot send, are dropped before they can stand as
        a lane's probe. A lane whose circuit is open
        sends its first event to probe it, and its others wait behind that
        probe, as do those of the ``lanes_with_a_probe_in_flight``, whose probe is still
        replaying, so they never hold back the other lanes' events. At most
        ``probe_slots`` lanes start a probe; the events of open lanes met
        after that wait, in order, until a later batch has a probe slot free
        or their circuit has closed, and the scan goes on to the other lanes' events. No event is visited
        twice in one flush unless its lane's probe got an answer or it waited
        for a probe slot.
        Overflowed tasks met on the way join ``late_overflow``, a registered
        build the exit drain can take over. Taken events are out of the
        buffer while they replay, so a push at capacity cannot evict one that
        is being delivered, and counted in ``undelivered`` until
        ``_settle_replays`` accounts for them.
        """
        batch: List[BufferedEvent] = []
        lanes: List[_Lane] = []
        expired: List[BufferedEvent] = []
        unsendable: List[BufferedEvent] = []
        lanes_with_a_probe_in_flight = set(lanes_with_a_probe_in_flight)
        probes: Set[int] = set()
        with self._lock:
            if probe_slots:
                self._return_awaiting_probe_slot()
            else:
                self._return_recovered_awaiting_probe_slot()
            while self._events and len(batch) < size:
                event = self._events.popleft()
                if self._now_fn() - event.enqueued_at > self._max_age_seconds:
                    self._total_expired += 1
                    expired.append(event)
                    continue
                if event.kind == OVERFLOW_KIND:
                    late_overflow.add(event)
                    continue
                if self._discards_records_without_a_destination and _default_replay_cannot_send(event):
                    self._total_discarded += 1
                    unsendable.append(event)
                    continue
                lane = _lane(event)
                if lane in paused:
                    _insert_in_entry_order(self._parked, event)
                elif lane in lanes_with_a_probe_in_flight:
                    _insert_in_entry_order(self._awaiting_probe, event)
                elif lane in self._lanes_awaiting_probe_slot:
                    _insert_in_entry_order(self._awaiting_probe_slot, event)
                elif not _circuit_is_open(lane):
                    batch.append(event)
                    lanes.append(lane)
                elif len(probes) < probe_slots:
                    probes.add(len(batch))
                    batch.append(event)
                    lanes.append(lane)
                    lanes_with_a_probe_in_flight.add(lane)
                else:
                    self._lanes_awaiting_probe_slot.add(lane)
                    _insert_in_entry_order(self._awaiting_probe_slot, event)
            self._replays_in_flight += len(batch)
        return _Batch(batch, lanes, expired, unsendable, probes)

    def _expire(self, expired: List[BufferedEvent]) -> List[Optional[Tuple[BaseException, str]]]:
        """Drop ``expired`` events already taken from the buffer; return the errors status should record."""
        for event in expired:
            _discard_if_overflow(event)
        return [(_expiry_error(event.kind, self._max_age_seconds), event.kind) for event in expired]

    def _settle_replays(
        self, outcome: _ReplayOutcome, probe_lanes: Set[_Lane], answered_probe_lanes: Set[_Lane], unparking: Set[_Lane]
    ) -> Set[_Lane]:
        """Count a batch's outcome, park its retryable failures and report AI ones to their circuits.

        ``probe_lanes`` are the lanes whose probe this outcome holds; the
        parked events of the ``unparking`` ones go back to the queue. Returns
        the lanes to pause for the rest of the flush: those still unreachable
        unless their probe got an answer, and those whose probe got none.
        """
        with self._lock:
            self._replays_in_flight -= outcome.sent + outcome.discarded + len(outcome.retry)
            self._total_replayed += outcome.sent
            self._total_discarded += outcome.discarded
            _merge_in_entry_order(self._parked, outcome.retry)
            if probe_lanes:
                self._release_awaiting_probe(probe_lanes, answered_probe_lanes)
            if unparking:
                self._unpark_lanes(unparking)
            evicted = self._evict_down_to(self._max_size)
            if outcome.sent and self._held() < self._max_size:
                self._was_full = False
        _settle_evicted(evicted)
        _report_to_circuits(outcome)
        return (outcome.unreachable | probe_lanes) - answered_probe_lanes

    def _release_awaiting_probe(self, probe_lanes: Set[_Lane], answered: Set[_Lane]) -> None:
        """Send the events waiting behind the ``probe_lanes``' probes back to the queue if answered, else park them.

        Caller holds ``_lock``.
        """
        released = _take_lanes_with_their_lane(self._awaiting_probe, probe_lanes)
        _merge_in_entry_order(self._events, [event for event, lane in released if lane in answered])
        _merge_in_entry_order(self._parked, [event for event, lane in released if lane not in answered])

    def _unpark_lanes(self, lanes: Set[_Lane]) -> None:
        """Put the parked events of ``lanes`` back in the queue, in entry order; caller holds ``_lock``."""
        _merge_in_entry_order(self._events, _take_lanes(self._parked, lanes))

    def _return_to_awaiting_probe_slot(self, probes: List[BufferedEvent], lanes: Set[_Lane]) -> None:
        """Have ``probes`` no thread started, and the events of their ``lanes`` behind them, wait for a probe slot."""
        with self._lock:
            self._replays_in_flight -= len(probes)
            behind = _take_lanes(self._awaiting_probe, lanes)
            _merge_in_entry_order(self._awaiting_probe_slot, probes + behind)
            self._lanes_awaiting_probe_slot |= lanes

    def _holds_records_awaiting_a_probe_slot(self) -> bool:
        with self._lock:
            return bool(self._awaiting_probe_slot)

    def _return_awaiting_probe_slot(self) -> None:
        """Put the events of open lanes that waited for a probe slot back in the queue; caller holds ``_lock``."""
        _merge_in_entry_order(self._events, list(self._awaiting_probe_slot))
        self._awaiting_probe_slot.clear()
        self._lanes_awaiting_probe_slot.clear()

    def _return_recovered_awaiting_probe_slot(self) -> None:
        """Put back in the queue, to replay without a probe, the events waiting for a probe slot whose circuit closed.

        Caller holds ``_lock``.
        """
        recovered = self._recovered_lanes_awaiting_probe_slot()
        if not recovered:
            return
        self._lanes_awaiting_probe_slot -= recovered
        _merge_in_entry_order(self._events, _take_lanes(self._awaiting_probe_slot, recovered))

    def _recovered_lanes_awaiting_probe_slot(self) -> Set[_Lane]:
        with self._lock:
            return {lane for lane in self._lanes_awaiting_probe_slot if not _circuit_is_open(lane)}

    def _unpark(self) -> None:
        """Put the events the flush parked, and any still waiting on a probe or a slot, back in the queue, in order."""
        with self._lock:
            _merge_in_entry_order(self._events, list(self._parked) + list(self._awaiting_probe))
            self._awaiting_probe.clear()
            self._parked.clear()
            self._return_awaiting_probe_slot()

    def _held(self) -> int:
        """Events in the buffer, parked and probe-waiting ones included; caller holds ``_lock``."""
        return len(self._events) + len(self._parked) + len(self._awaiting_probe) + len(self._awaiting_probe_slot)

    def _evict_down_to(self, size: int) -> List[BufferedEvent]:
        """Evict the events that entered the buffer first, whichever queue holds them, until at most ``size`` remain.

        Caller holds ``_lock``, and hands the result to ``_settle_evicted``
        once it has released the lock.
        """
        evicted: List[BufferedEvent] = []
        while self._held() > size:
            queues = (self._parked, self._awaiting_probe, self._awaiting_probe_slot, self._events)
            oldest_first = min((queue for queue in queues if queue), key=lambda queue: queue[0].seq)
            evicted.append(oldest_first.popleft())
            self._total_evicted += 1
            self._evicted_unreported += 1
            if not self._was_full:
                logger.warning(
                    "Metering buffer full (%d events); evicting oldest events, which are lost",
                    self._max_size,
                )
                self._was_full = True
        return evicted

    def undelivered(self) -> int:
        """Events buffered plus those a flush has taken out to replay and not yet accounted for."""
        with self._lock:
            return self._held() + self._replays_in_flight

    def report_evictions(self) -> None:
        """Log how many events were evicted since the last report, if any."""
        with self._lock:
            evicted, self._evicted_unreported = self._evicted_unreported, 0
            total = self._total_evicted
        if evicted:
            logger.warning(
                "Metering buffer evicted %d undelivered event(s) since its last report because it was full "
                "(%d in total); their usage is lost",
                evicted, total,
            )

    def request_replay(self) -> None:
        """Wake the flush thread to replay now rather than at its next interval, and a flush waiting on its probes."""
        self._replay_requested.set()
        self._replay_progress.set()

    def materialize_overflow(self, deadline_seconds: Optional[float] = None) -> int:
        """Build every waiting overflow task's event now, oldest first; return how many are left unbuilt.

        Tasks the deadline leaves unbuilt go back to the buffer, as do all of
        them once the exit drain has started building (see ``build_all_overflow``).
        """
        with self._lock:
            build = self._register_build(self._take_overflow())
        return self._build_unless_exiting(build, deadline_seconds)

    def build_all_overflow(self, deadline_seconds: float) -> int:
        """Like ``materialize_overflow``, but also takes over tasks another flush is still building.

        Their unstarted tasks are built here, including those a flush has
        taken out of the buffer and not started; the ones they are building
        are waited for with what is left of the deadline. Returns how many are left unbuilt.

        From this call on, no other build starts: the exit drain sets
        ``shutdown_event`` next, and a task built after that skips itself
        without buffering an event, so the exit warning could not count it.
        """
        started = time.monotonic()
        with self._lock:
            self._exit_build_started = True
            in_progress = list(self._active_builds)
            reclaimed = [event for build in in_progress for event in build.reclaim()]
            building = [build for build in in_progress if build.unbuilt()]
            takeover = self._register_build(reclaimed + self._take_overflow())
        # A build blocked in its first task holds the build thread; queued
        # behind it, the takeover would build nothing before the deadline.
        unbuilt = self._build_overflow(takeover, deadline_seconds, own_thread_if_worker_busy=True)
        for build in building:
            build.wait(max(0.0, deadline_seconds - (time.monotonic() - started)))
            unbuilt += build.unbuilt()
        return unbuilt

    def _register_build(self, overflow: List[BufferedEvent]) -> _OverflowBuild:
        """A build of ``overflow`` that ``build_all_overflow`` can take over; caller holds ``_lock``."""
        build = _OverflowBuild(overflow)
        self._active_builds.add(build)
        return build

    def _build_unless_exiting(self, build: _OverflowBuild, deadline_seconds: Optional[float]) -> int:
        """Run ``build``, or return its tasks to the buffer unbuilt once the exit drain has started building."""
        with self._lock:
            exiting = self._exit_build_started
            if exiting:
                self._active_builds.discard(build)
                unstarted = build.reclaim()
        if not exiting:
            return self._build_overflow(build, deadline_seconds)
        self._return_in_entry_order(unstarted)
        return len(unstarted)

    def _build_overflow(
        self, build: _OverflowBuild, deadline_seconds: Optional[float], own_thread_if_worker_busy: bool = False
    ) -> int:
        """Run a registered build, waiting at most ``deadline_seconds``; return how many tasks are unbuilt.

        Tasks not started by then go back to the buffer. The one being built
        when the wait ends finishes on its thread and buffers its event then.
        With ``own_thread_if_worker_busy``, a build thread busy with another
        build is passed over for a thread started for this one.
        """
        if not build.unbuilt():
            self._forget_build(build)
            return 0
        worker = self._build_worker
        if worker.is_current_thread():
            return self._build_on_this_thread(build, deadline_seconds)
        # A task builds on an event loop of its own, which cannot run on a
        # thread already running one (an async host shutting down), and it can
        # block past the deadline, synchronously where wait_for cannot cut it
        # short; a thread other than the caller's absorbs both.
        if own_thread_if_worker_busy and worker.is_busy():
            handed_off = self._start_build_thread(build)
        else:
            handed_off = worker.submit(lambda: self._run_build(build))
        if not handed_off:
            return self._build_on_this_thread(build, deadline_seconds)
        build.wait(deadline_seconds)
        return self._return_unstarted(build)

    def _start_build_thread(self, build: _OverflowBuild) -> bool:
        thread = threading.Thread(target=self._run_build, args=(build,), name="MeteringOverflowTakeover", daemon=True)
        try:
            thread.start()
        except RuntimeError as exc:
            logger.debug("Could not start a thread for the overflow takeover: %s", exc)
            return False
        return True

    def _build_on_this_thread(self, build: _OverflowBuild, deadline_seconds: Optional[float]) -> int:
        """Build here, by the deadline if there is one.

        With a deadline, tasks that block synchronously stay buffered unbuilt;
        on a thread running an event loop, every task does.
        """
        if _event_loop_running_here():
            self._forget_build(build)
            unstarted = build.reclaim()
            logger.warning("No thread could build %d overflowed metering event(s) and this one runs an event loop; "
                           "they stay buffered unbuilt", len(unstarted))
            self._return_in_entry_order(unstarted)
            return len(unstarted)
        if deadline_seconds is None:
            return self._build_here_until(build, None)
        until = time.monotonic() + deadline_seconds
        blocking = build.set_aside_blocking()
        self._return_in_entry_order(blocking)
        if blocking:
            logger.warning("No thread could build %d overflowed metering event(s) that run synchronous code, which "
                           "the %.3fs deadline could not cut short; they stay buffered unbuilt",
                           len(blocking), deadline_seconds)
        return self._build_here_until(build, until) + len(blocking)

    def _build_here_until(self, build: _OverflowBuild, until: Optional[float]) -> int:
        try:
            build.run(until)
        finally:
            self._forget_build(build)
        return self._return_unstarted(build)

    def _return_unstarted(self, build: _OverflowBuild) -> int:
        unstarted = build.reclaim()
        self._return_in_entry_order(unstarted)
        return len(unstarted) + build.unbuilt()

    def _run_build(self, build: _OverflowBuild) -> None:
        try:
            build.run()
        finally:
            self._forget_build(build)

    def overflow_in_build(self) -> int:
        """Overflowed tasks a build has taken out of the buffer and not finished."""
        with self._lock:
            builds = list(self._active_builds)
        return sum(build.unbuilt() for build in builds)

    def overflow_lost_to_deadlines(self) -> int:
        """Overflowed tasks whose build ran out of time before buffering their event, since this buffer was created."""
        with self._lock:
            return self._total_cut_short + sum(build.cut_short() for build in self._active_builds)

    def _forget_build(self, build: _OverflowBuild) -> None:
        with self._lock:
            if build in self._active_builds:
                self._active_builds.discard(build)
                self._total_cut_short += build.cut_short()

    def _return_in_entry_order(self, events: List[BufferedEvent]) -> None:
        if not events:
            return
        with self._lock:
            _merge_in_entry_order(self._events, events)
            evicted = self._evict_down_to(self._max_size)
        _settle_evicted(evicted)

    def _take_overflow(self) -> List[BufferedEvent]:
        """Remove and return the waiting overflow tasks; caller holds ``_lock``."""
        overflow = [event for event in self._events if event.kind == OVERFLOW_KIND]
        if overflow:
            self._events = deque(event for event in self._events if event.kind != OVERFLOW_KIND)
        return overflow

    def stats(self) -> Dict[str, int]:
        """Snapshot of the counters.

        ``size`` counts every event not yet delivered, including those a flush
        is replaying right now. ``total_buffered`` counts each event once, when
        it enters the buffer: an overflowed task counts when it overflows (also
        in ``total_overflowed``), not again when its event is built.
        """
        with self._lock:
            return {
                "size": self._held() + self._replays_in_flight,
                "max_size": self._max_size,
                "total_buffered": self._total_buffered,
                "total_replayed": self._total_replayed,
                "total_evicted": self._total_evicted,
                "total_expired": self._total_expired,
                "total_discarded": self._total_discarded,
                "total_overflowed": self._total_overflowed,
            }

    def _ensure_flush_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            thread = threading.Thread(target=self._run, name="MeteringBufferFlush", daemon=True)
            try:
                thread.start()
            except RuntimeError as exc:
                logger.debug("Could not start the buffer flush thread; the exit drain still flushes: %s", exc)
                return
            self._thread = thread

    def _run(self) -> None:
        while True:
            self._replay_requested.wait(self._flush_interval)
            self._replay_requested.clear()
            # Final drain happens in handle_exit(), which owns the shutdown budget.
            if _exit_drain_started():
                return
            try:
                self.flush()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Metering buffer flush error: %s", exc)
            self.report_evictions()


def _exit_drain_started() -> bool:
    from revenium_middleware._core.metering import shutdown_event

    return shutdown_event.is_set()


_buffer: Optional[MeteringBuffer] = None
# Reentrant for the same reason as the buffer's own locks.
_buffer_init_lock = threading.RLock()
# A forked child keeps its parents' buffers so the overflowed coroutines they
# hold, which the parent sends, are never collected unawaited in the child.
_buffers_left_by_parent: List[MeteringBuffer] = []


def _forget_parent_buffer() -> None:
    """Give a forked child an empty buffer of its own; the parent's held events are the parent's to send."""
    global _buffer, _buffer_init_lock
    if _buffer is not None:
        _buffers_left_by_parent.append(_buffer)
    _buffer = None
    _buffer_init_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_parent_buffer)


def _is_usable_flush_interval(seconds: float) -> bool:
    """Above zero, so the flush thread pauses between replays, and a wait ``threading.Event`` accepts."""
    return 0 < seconds <= threading.TIMEOUT_MAX


def _whole_number(raw: str) -> int:
    """Accept "500", "500.0" and "1e3" alike, as this variable always has."""
    return int(float(raw))


def get_buffer() -> MeteringBuffer:
    """Return the process-wide buffer singleton (created on first use).

    A call re-entered while this thread builds the buffer (a finalizer that
    meters) publishes its own first; the outer call keeps that one and drops
    its own, which holds no events and no threads yet.
    """
    global _buffer
    if _buffer is None:
        with _buffer_init_lock:
            if _buffer is None:
                built = MeteringBuffer(
                    max_size=read_env_number(
                        "REVENIUM_BUFFER_MAX_SIZE", DEFAULT_MAX_SIZE, _whole_number, lambda size: size >= 1
                    ),
                    flush_interval=read_env_number(
                        "REVENIUM_BUFFER_FLUSH_INTERVAL", DEFAULT_FLUSH_INTERVAL, float, _is_usable_flush_interval
                    ),
                )
                if _buffer is None:
                    _buffer = built
    return _buffer


def request_replay() -> None:
    """Wake the buffer's flush thread, if there is a buffer, to replay what it holds now."""
    if _buffer is not None:
        _buffer.request_replay()


def get_buffer_stats() -> Dict[str, int]:
    """Snapshot of the buffer's counters for programmatic observability."""
    return get_buffer().stats()
