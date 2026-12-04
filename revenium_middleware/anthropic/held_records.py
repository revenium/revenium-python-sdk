"""Bedrock calls by a routed ARN, held until the lookup names the model they ran.

An application inference profile or Provisioned Throughput ARN does not name
its model, and the transport looks it up in the background. A call made before
that lookup answers is held here, never dropped. Once the lookup answers, the
call is sent under the Claude model the ARN runs. When the lookup cannot
answer, the call is sent under the ARN itself, which the platform prices at
zero.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Protocol, Tuple

from revenium_middleware._core import metering
from revenium_middleware._core.config import is_capture_prompts_enabled
from revenium_middleware.anthropic.inference_profiles import CachedRoute, RouteState

logger = logging.getLogger("revenium_middleware")

_HELD_RECORD_LIMIT = 1000
# A record with prompt capture on keeps a prompt and a reply of up to the capture limit each.
_HELD_RECORD_LIMIT_WITH_CAPTURE = 200
# Longer than a lookup can take (2 s to connect, 3 s to read, plus credential resolution).
_LONGEST_HOLD_SECONDS = 30

_UNRESOLVED = CachedRoute(RouteState.FAILED)


class HeldRecord(Protocol):
    """One call's record, built when the call ended, waiting for its model."""

    sends_when_not_claude: bool
    sends_when_unresolved: bool

    def send(self, model_id: str) -> bool:
        """Send the record under ``model_id``; True when it was handed off for delivery."""


@dataclass(frozen=True)
class _Held:
    arn: str
    record: HeldRecord
    held_at: float


_Due = Tuple[_Held, CachedRoute]


def _model_to_send_under(held: _Held, route: CachedRoute) -> Optional[str]:
    if route.state is RouteState.CLAUDE:
        return route.claude_model_id
    if route.state is RouteState.NOT_CLAUDE:
        return held.arn if held.record.sends_when_not_claude else None
    return held.arn if held.record.sends_when_unresolved else None


def _send(held: _Held, route: CachedRoute) -> None:
    model_id = _model_to_send_under(held, route)
    if model_id is None:
        logger.debug("A Bedrock call held for its routed ARN's model was left unrecorded, as its own call would be")
        return
    try:
        sent = held.record.send(model_id)
    except Exception as exc:  # noqa: BLE001 - a held record must never fail the caller or the lookup
        logger.warning("Revenium could not send a held Bedrock call record (%s); its usage is not recorded",
                       type(exc).__name__)
        return
    if not sent:
        logger.warning("Revenium could not send a held Bedrock call record; its usage is not recorded")


class HeldRecords:
    """Every call of this process held for its routed ARN's model.

    A call's route is read and its record appended under the same lock a
    release drains under, so a lookup that lands while the call runs gives it
    exactly one record, whichever comes first. Records are sent outside the
    lock, each on its own.
    """

    def __init__(self, *, route_of: Callable[[str], CachedRoute], in_flight: Callable[[str], bool]) -> None:
        self._route_of = route_of
        self._in_flight = in_flight
        self.forget()

    def forget(self) -> None:
        """Drop every held record and start on a fresh lock without taking the
        old one: in a forked child, a parent thread may have held it at the
        fork, and the parent sends its own records."""
        # Reentrant: an abandoned stream's record is built by the garbage
        # collector, which can run on a thread already inside this lock.
        self._lock = threading.RLock()
        self._released = threading.Condition(self._lock)
        self._held: List[_Held] = []
        self._handing_off_count = 0
        self._changing = False
        self._warned_at_limit = False

    @contextlib.contextmanager
    def _changing_the_list(self) -> Iterator[None]:
        self._changing = True
        try:
            yield
        finally:
            self._changing = False

    def hold(self, arn: str, record: HeldRecord) -> None:
        """Send ``record`` now when ``arn``'s model is settled, else hold it until it is."""
        now = time.monotonic()
        with self._lock:
            if self._changing:
                # Nested on this thread inside another change to the list (the
                # garbage collector): only append, which that change tolerates;
                # the next release, sweep or flush settles the record.
                self._held.append(_Held(arn, record, now))
                return
            with self._changing_the_list():
                due = self._take_aged_out(now)
                route = self._settled_route(arn)
                if route is None:
                    self._held.append(_Held(arn, record, now))
                    due += self._take_over_limit()
                else:
                    due.append((_Held(arn, record, now), route))
            self._handing_off_count += len(due)
        if route is None:
            # A multiprocessing child flushes at exit only once armed, which
            # otherwise first happens when a record is queued for delivery.
            metering.arm_child_exit_flush()
        self._hand_off(due)

    def release(self, arn: str) -> None:
        """Send the records held for ``arn`` once its lookup has settled its model."""
        with self._lock, self._changing_the_list():
            route = self._settled_route(arn)
            due = [] if route is None else [(held, route) for held in self._take(lambda held: held.arn == arn)]
            due += self._take_aged_out(time.monotonic())
            self._handing_off_count += len(due)
        self._hand_off(due)

    def release_all(self, wait_seconds: float) -> None:
        """Send every held record, first waiting up to ``wait_seconds`` while a
        lookup is still running for one of them, or another thread is still
        handing records it took off for delivery. A record whose model is
        still unknown then goes under its ARN."""
        deadline = time.monotonic() + wait_seconds
        with self._lock:
            while self._handing_off_count or (
                    self._held and any(self._in_flight(held.arn) for held in self._held)):
                seconds_left = deadline - time.monotonic()
                if seconds_left <= 0:
                    break
                self._released.wait(seconds_left)
            with self._changing_the_list():
                due = [(held, self._settled_route(held.arn) or _UNRESOLVED) for held in self._take(lambda held: True)]
        self._send_all(due)

    def _hand_off(self, due: List[_Due]) -> None:
        """Send ``due`` outside the lock, then tell a waiting ``release_all`` they are queued."""
        try:
            self._send_all(due)
        finally:
            with self._lock:
                self._handing_off_count -= len(due)
                self._released.notify_all()

    def _settled_route(self, arn: str) -> Optional[CachedRoute]:
        """The route a record by ``arn`` is sent by now, or None while it must stay held."""
        if self._in_flight(arn):
            return None
        route = self._route_of(arn)
        return None if route.state is RouteState.PENDING else route

    def _take(self, belongs: Callable[[_Held], bool]) -> List[_Held]:
        """Remove and return the records ``belongs`` picks, in the order held.
        The list is changed in place, never replaced, so a record a nested
        ``hold`` appends meanwhile stays held instead of being lost."""
        taken = []
        for index in range(len(self._held) - 1, -1, -1):
            if belongs(self._held[index]):
                taken.append(self._held.pop(index))
        taken.reverse()
        return taken

    def _take_aged_out(self, now: float) -> List[_Due]:
        return [(held, _UNRESOLVED) for held in self._take(lambda held: now - held.held_at > _LONGEST_HOLD_SECONDS)]

    def _take_over_limit(self) -> List[_Due]:
        limit_count = _HELD_RECORD_LIMIT_WITH_CAPTURE if is_capture_prompts_enabled() else _HELD_RECORD_LIMIT
        over_count = len(self._held) - limit_count
        if over_count <= 0:
            return []
        oldest = [self._held.pop(0) for _ in range(over_count)]
        if not self._warned_at_limit:
            self._warned_at_limit = True
            logger.warning("Revenium holds at most %d Bedrock calls whose model is not known yet; "
                           "the oldest are recorded at once, under their ARN at no cost, or a LangChain "
                           "Converse profile call under its base model", limit_count)
        return [(held, _UNRESOLVED) for held in oldest]

    @staticmethod
    def _send_all(due: List[_Due]) -> None:
        for held, route in due:
            _send(held, route)
