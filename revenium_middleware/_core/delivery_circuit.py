"""Stops sending usage records to a metering destination that has stopped answering.

A destination is the Revenium key and address records are sent under, and
each one has a circuit of its own, so a service that meters several customers
with ``metering_key()`` never holds back one customer's records because
another customer's key or address is failing.

While a destination answers, every record is sent as it comes. Once
``FAILURES_TO_OPEN`` deliveries in a row fail with a retryable error, its
circuit opens: the delivery workers buffer its new records without sending
them, so an outage no longer holds a worker through every attempt's timeout
for each record. One record every ``PROBE_INTERVAL_SECONDS`` is still sent,
and the first one the destination answers closes the circuit again, even when
the answer refuses the record (a 4xx or a redirect): a destination that answers
is reachable, and a refusal is not fixed by holding the records back.
"""
from __future__ import annotations

import collections
import logging
import os
import threading
import time
from typing import Any, Callable, List, Optional, Tuple

import httpx

from revenium_middleware._core.log_sanitize import address_origin, credential_fingerprint

logger = logging.getLogger("revenium_middleware")

Destination = Tuple[str, str]
"""The API key and base URL a record is sent under."""

FAILURES_TO_OPEN = 3
PROBE_INTERVAL_SECONDS = 5.0
# Four times the metering_key() client cache (MAX_SCOPED_CLIENTS), so a service
# cycling through more customers than that cache holds still remembers every
# recently failing one; a circuit takes a few hundred bytes.
MAX_CIRCUITS = 1024
_UNATTRIBUTED: Destination = ("", "")


def _no_process_destination() -> Optional[Destination]:
    return None


_process_destination: Callable[[], Optional[Destination]] = _no_process_destination


def follow_process_destination(resolver: Callable[[], Optional[Destination]]) -> None:
    """Have records that name no destination follow ``resolver()``, the process-wide client's destination."""
    global _process_destination
    _process_destination = resolver


def as_destination(api_key: Any, base_url: Any) -> Optional[Destination]:
    """``api_key`` and ``base_url`` as a destination; None unless both are given and neither is empty.

    The key must be a string. A record sent without a destination counts
    against the process-wide client's circuit (``resolve_destination``); once
    buffered, the replay discards it unsent rather than bill the process-wide
    key for it.
    """
    if not isinstance(api_key, str) or not api_key or base_url is None:
        return None
    address = str(base_url)
    return (api_key, address) if address else None


def destination_of(client: Any) -> Optional[Destination]:
    """The key and address ``client`` sends under; None without a client, or for one that lacks a key or an address."""
    return as_destination(getattr(client, "api_key", None), getattr(client, "base_url", None))


def describe_destination(destination: Optional[Destination]) -> str:
    """The address's origin and a key fingerprint for a log line; empty when there is no destination.

    Never the key, nor the address's path: a gateway address can carry a credential in it.
    """
    if not destination or destination == _UNATTRIBUTED:
        return ""
    api_key, base_url = destination
    try:
        address = address_origin(httpx.URL(base_url))
    except Exception:  # noqa: BLE001 - an unreadable address must not stop the warning
        address = "at an address that is not a valid URL"
    fingerprint = credential_fingerprint(api_key)
    return f" {address} (key fingerprint {fingerprint})" if fingerprint else f" {address}"


class DeliveryCircuit:
    """Counts consecutive retryable delivery failures and rations sends while the destination is down.

    Its lock is reentrant because delivery outcomes are recorded from metering
    code that a garbage-collector finalizer can run on any thread.
    """

    def __init__(
        self,
        failures_to_open: int = FAILURES_TO_OPEN,
        probe_interval: float = PROBE_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        destination: Optional[Destination] = None,
    ):
        self._failures_to_open = failures_to_open
        self._probe_interval = probe_interval
        self._clock = clock
        self._destination = destination
        self._lock = threading.RLock()
        self._consecutive_failures = 0
        self._open = False
        self._next_probe_at = 0.0

    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def is_quiet(self) -> bool:
        """Closed with no failure counted, so a fresh circuit would behave the same."""
        with self._lock:
            return not self._open and self._consecutive_failures == 0

    def allows_send(self) -> bool:
        """Whether the next record should be sent; while open, True once per probe interval."""
        with self._lock:
            if not self._open:
                return True
            now = self._clock()
            if now < self._next_probe_at:
                return False
            self._next_probe_at = now + self._probe_interval
            return True

    def record_success(self) -> bool:
        """Note that the destination answered a record, delivered or refused; True when it closed the circuit."""
        with self._lock:
            self._consecutive_failures = 0
            was_open, self._open = self._open, False
        if was_open:
            logger.warning(
                "Metering endpoint%s is answering again; sending its usage records and replaying buffered ones",
                describe_destination(self._destination),
            )
        return was_open

    def record_failure(self) -> None:
        """Note a record that failed with a retryable error after the client's own retries."""
        with self._lock:
            self._consecutive_failures += 1
            self._next_probe_at = self._clock() + self._probe_interval
            if self._open or self._consecutive_failures < self._failures_to_open:
                return
            self._open = True
        logger.warning(
            "Metering endpoint%s failed %d deliveries in a row; buffering its new usage records without sending "
            "them and trying one every %.0fs until it answers",
            describe_destination(self._destination),
            self._failures_to_open, self._probe_interval,
        )

    def forget_parent_lock(self) -> None:
        self._lock = threading.RLock()


class _PerDestinationCircuits:
    """One circuit per destination, at most ``max_circuits`` of them.

    Past the cap it forgets a quarter of them in one pass, least recently used
    quiet ones first, so a stream of new destinations scans the registry once
    per quarter of the cap rather than once per destination.
    """

    def __init__(self, max_circuits: int = MAX_CIRCUITS):
        self._max_circuits = max_circuits
        self._keep_after_pruning = max_circuits - max(1, max_circuits // 4)
        self._circuits: "collections.OrderedDict[Destination, DeliveryCircuit]" = collections.OrderedDict()
        self._lock = threading.RLock()

    def get(self, destination: Destination) -> DeliveryCircuit:
        with self._lock:
            circuit = self._circuits.get(destination)
            if circuit is not None:
                self._circuits.move_to_end(destination)
                return circuit
            circuit = DeliveryCircuit(destination=destination)
            self._circuits[destination] = circuit
            if len(self._circuits) > self._max_circuits:
                self._prune(keep=destination)
            return circuit

    def is_open(self, destination: Destination) -> bool:
        """Whether ``destination`` has an open circuit, without making one for it or counting the lookup as a use."""
        with self._lock:
            circuit = self._circuits.get(destination)
        return circuit is not None and circuit.is_open()

    def _prune(self, keep: Destination) -> None:
        """Forget circuits down to ``_keep_after_pruning``, quiet ones before the rest, oldest first.

        ``keep`` is never forgotten. Caller holds ``_lock``.
        """
        excess = len(self._circuits) - self._keep_after_pruning
        quiet: List[Destination] = []
        others: List[Destination] = []
        for destination, circuit in self._circuits.items():
            if len(quiet) == excess:
                break
            if destination == keep:
                continue
            (quiet if circuit.is_quiet() else others).append(destination)
        for destination in (quiet + others)[:excess]:
            del self._circuits[destination]

    def __len__(self) -> int:
        with self._lock:
            return len(self._circuits)

    def forget_parent_locks(self) -> None:
        self._lock = threading.RLock()
        for circuit in self._circuits.values():
            circuit.forget_parent_lock()


_circuit = _PerDestinationCircuits()


def resolve_destination(destination: Optional[Destination]) -> Destination:
    """``destination``, or for a record that names none, the process-wide client's."""
    if destination is not None:
        return destination
    return _process_destination() or _UNATTRIBUTED


def get_circuit(destination: Optional[Destination] = None) -> DeliveryCircuit:
    """The circuit of the records sent under ``destination``; by default, the process-wide client's."""
    return _circuit.get(resolve_destination(destination))


def is_open(destination: Optional[Destination] = None) -> bool:
    """Whether the circuit of ``destination`` is open; a destination without one is closed, and none is made for it."""
    return _circuit.is_open(resolve_destination(destination))


def circuit_count() -> int:
    return len(_circuit)


def reset() -> None:
    """Start over with every circuit closed."""
    global _circuit
    _circuit = _PerDestinationCircuits()


def _forget_parent_lock() -> None:
    """Keep the circuits' state in a forked child, but not a lock a parent thread held at the fork."""
    _circuit.forget_parent_locks()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_parent_lock)
