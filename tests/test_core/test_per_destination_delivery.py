"""One customer's failing metering endpoint never holds back another customer's records (BACK-6967).

A process that meters several customers with ``metering_key()`` sends each
one's records under its own key, and often to its own address. A retryable
failure for one of them must pause delivery to that key and address only,
live and when the buffer replays.
"""
import asyncio
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

import revenium_middleware
from revenium_middleware._core import delivery_circuit, metering, metering_buffer, metering_pool, metering_submission
from revenium_middleware._core.config import Config
from revenium_middleware._core.delivery_circuit import FAILURES_TO_OPEN
from revenium_middleware._core.log_sanitize import credential_fingerprint
from revenium_middleware._core.metering_buffer import MeteringBuffer
from revenium_middleware._core.metering_submission import submit_ai_event
from revenium_middleware._metering._exceptions import APIStatusError

pytestmark = pytest.mark.usefixtures("isolated_metering")

KEY_A = "hak_fake_tenant_a_delivery_key"
KEY_B = "hak_fake_tenant_b_delivery_key"
KEY_C = "hak_fake_tenant_c_delivery_key"
URL = "https://api.test/meter/"
GATEWAY_URL = "https://gateway.test/t/sk-path-credential/meter/"
PROCESS_URL = "https://process.test/meter/"

COMPLETION_ARGS = {
    "completion_start_time": "2026-12-02T00:00:00Z",
    "cost_type": "AI",
    "input_token_count": 3,
    "is_streamed": False,
    "model": "gpt-4o-mini",
    "output_token_count": 2,
    "provider": "OPENAI",
    "request_duration": 10,
    "request_time": "2026-12-02T00:00:00Z",
    "response_time": "2026-12-02T00:00:01Z",
    "stop_reason": "END",
    "total_token_count": 5,
    "transaction_id": "txn-tenant-probe",
}


class MeterServer(ThreadingHTTPServer):
    daemon_threads = True
    # socketserver listens with a backlog of 5; on Linux a replay batch's
    # connections beyond it can wait a second for a SYN retransmit, long
    # enough to time out a short send.
    request_queue_size = 128


class KeyAwareMeter:
    """A local metering address that answers each key with the status set for it, 201 by default.

    ``accepted`` lists the key and Idempotency-Key of every record it stored.
    """

    def __init__(self):
        self.status_by_key = {}
        self.accepted = []
        self.attempts = []
        meter = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                key = self.headers.get("x-api-key")
                status = meter.status_by_key.get(key, 201)
                meter.attempts.append(key)
                if status < 300:
                    meter.accepted.append((key, self.headers.get("Idempotency-Key")))
                reply = b'{"resourceType":"metered-event"}'
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                pass

        self._server = MeterServer(("127.0.0.1", 0), Handler)
        self.meter_url = f"http://127.0.0.1:{self._server.server_address[1]}/meter/"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def accepted_for(self, key):
        return [idempotency_key for accepted_key, idempotency_key in self.accepted if accepted_key == key]

    def stop(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def meter():
    stub = KeyAwareMeter()
    yield stub
    stub.stop()


def refused_address():
    """An address on this host where nothing listens, so every connection is refused at once."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}/meter/"


async def one_record():
    submit_ai_event("completion", dict(COMPLETION_ARGS))


def meter_under(key, base_url, count=1):
    """Meter ``count`` records under ``key`` through the delivery workers, one after another."""
    for _ in range(count):
        with revenium_middleware.metering_key(key, base_url=base_url):
            task = metering.run_async_in_thread(one_record())
        task.join(15)


def buffered_keys(buffer):
    return [event.payload.get("api_key") for event in buffer._events]


def frozen_record(client, idempotency_key):
    """The payload submit_ai_event buffers for a completion sent through ``client``."""
    args = {**COMPLETION_ARGS, "extra_headers": {"Idempotency-Key": idempotency_key}}
    return metering_submission._replay_payload("completion", args, client)


def service_unavailable():
    request = httpx.Request("POST", "https://api.test/meter/v2/ai/completions")
    return APIStatusError("boom", response=httpx.Response(503, request=request), body=None)


def unauthorized():
    request = httpx.Request("POST", "https://api.test/meter/v2/ai/completions")
    return APIStatusError("revoked", response=httpx.Response(401, request=request), body=None)


def redirected_from(address, location):
    request = httpx.Request("POST", address)
    response = httpx.Response(307, headers={"location": location}, request=request)
    return httpx.HTTPStatusError("redirected", request=request, response=response)


def key_of(payload):
    return payload.get("api_key") or payload.get("key")


class TenantReplayer:
    """Replays a record unless its key is ``failing`` (503) or ``refusing`` (401), or its seq is ``broken``.

    A broken record fails before any request is sent. Records every attempt.
    """

    def __init__(self, failing=()):
        self.failing = set(failing)
        self.refusing = set()
        self.broken = set()
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, event, timeout_seconds):
        with self._lock:
            self.calls.append(event.payload)
        if event.payload["seq"] in self.broken:
            raise ValueError("buffered record cannot be rebuilt")
        if key_of(event.payload) in self.failing:
            raise service_unavailable()
        if key_of(event.payload) in self.refusing:
            raise unauthorized()

    def tried(self, key):
        return [payload["seq"] for payload in self.calls if key_of(payload) == key]


class HangingReplayer:
    """Delivers each record at once, except that the address of each ``hanging`` key hangs, then times out.

    A hang ends when the replay of ``released_by`` starts, or, if it
    ``honours_timeout``, once the replay's timeout passes. ``order`` lists
    the start and end of every replay as they happen.
    """

    LIMIT_SECONDS = 30

    def __init__(self, hanging, released_by, honours_timeout):
        self.hanging = set(hanging)
        self.released_by = released_by
        self.honours_timeout = honours_timeout
        self.release = threading.Event()
        self.hang_timeouts = []
        self.hangs_released = []
        self.delivered = []
        self.order = []
        self._lock = threading.Lock()

    def __call__(self, event, timeout_seconds):
        seq = event.payload["seq"]
        self._note("start", seq)
        try:
            if seq == self.released_by:
                self.release.set()
            if key_of(event.payload) in self.hanging:
                self._hang(timeout_seconds)
            with self._lock:
                self.delivered.append(seq)
        finally:
            self._note("end", seq)

    def _hang(self, timeout_seconds):
        self.hang_timeouts.append(timeout_seconds)
        released = self.release.wait(timeout_seconds if self.honours_timeout else self.LIMIT_SECONDS)
        self.hangs_released.append(released)
        raise httpx.ReadTimeout("no answer")

    def _note(self, step, seq):
        with self._lock:
            self.order.append((step, seq))


def flushed_by_flush_metering(monkeypatch, replay_fn, send_timeout):
    """A buffer, as wide as the default one, that ``flush_metering`` drains through ``replay_fn``."""
    buffer = MeteringBuffer(
        max_size=1000,
        flush_interval=3600,
        replay_fn=replay_fn,
        replay_concurrency=metering_buffer.REPLAY_CONCURRENCY,
        exit_replay_concurrency=metering_buffer.EXIT_REPLAY_CONCURRENCY,
        replay_timeout_seconds=send_timeout,
    )
    monkeypatch.setattr(metering_buffer, "_buffer", buffer)
    return buffer


def record(key, seq):
    return {"api_key": key, "base_url": URL, "seq": seq}


def tool_event(key, seq):
    return {"key": key, "url": "https://tools.test/meter/v2/tool/events", "seq": seq, "event_payload": {}}


def open_by_replay(buffer):
    """Fail the buffered records' replays until their circuits are open, the way an outage opens them."""
    for _ in range(FAILURES_TO_OPEN):
        buffer.flush()


def open_circuit(key):
    """Open the circuit of ``key`` at ``URL`` the way failed live sends do."""
    for _ in range(FAILURES_TO_OPEN):
        delivery_circuit.get_circuit((key, URL)).record_failure()


class TestLiveDelivery:
    def test_a_refused_address_for_one_key_does_not_hold_back_another_keys_records(self, meter, isolated_metering):
        meter_under(KEY_A, refused_address(), FAILURES_TO_OPEN)

        meter_under(KEY_B, meter.meter_url, 10)

        assert len(meter.accepted_for(KEY_B)) == 10
        assert buffered_keys(isolated_metering) == [KEY_A] * FAILURES_TO_OPEN

    def test_429_for_one_key_at_a_shared_address_does_not_hold_back_the_other_key(self, meter, isolated_metering):
        meter.status_by_key[KEY_A] = 429
        meter_under(KEY_A, meter.meter_url, FAILURES_TO_OPEN)

        meter_under(KEY_B, meter.meter_url, 10)

        assert len(meter.accepted_for(KEY_B)) == 10
        assert buffered_keys(isolated_metering) == [KEY_A] * FAILURES_TO_OPEN

    def test_the_failing_key_is_still_held_back_after_its_failures(self, meter, isolated_metering):
        meter.status_by_key[KEY_A] = 503
        meter_under(KEY_A, meter.meter_url, FAILURES_TO_OPEN)
        attempts_before = meter.attempts.count(KEY_A)

        meter_under(KEY_B, meter.meter_url, 3)
        meter_under(KEY_A, meter.meter_url, 5)

        assert meter.attempts.count(KEY_A) - attempts_before <= 1
        assert buffered_keys(isolated_metering) == [KEY_A] * (FAILURES_TO_OPEN + 5)

    def test_a_permanent_refusal_shows_the_address_answering_and_resumes_sending(self, meter, isolated_metering):
        meter.status_by_key[KEY_A] = 503
        meter_under(KEY_A, meter.meter_url, FAILURES_TO_OPEN)
        meter.status_by_key[KEY_A] = 401
        circuit = delivery_circuit.get_circuit((KEY_A, meter.meter_url))
        circuit._next_probe_at = 0.0

        meter_under(KEY_A, meter.meter_url)
        meter_under(KEY_A, meter.meter_url, 2)
        isolated_metering.flush()

        assert not circuit.is_open()
        assert isolated_metering.stats()["total_buffered"] == FAILURES_TO_OPEN
        assert isolated_metering.stats()["total_discarded"] == FAILURES_TO_OPEN
        assert meter.attempts.count(KEY_A) == FAILURES_TO_OPEN + 1 + 2 + FAILURES_TO_OPEN


class TestFlushMetering:
    def test_flush_delivers_the_healthy_keys_records_while_the_other_still_fails(self, meter, isolated_metering):
        meter.status_by_key[KEY_A] = 503
        meter.status_by_key[KEY_B] = 503
        meter_under(KEY_A, meter.meter_url, FAILURES_TO_OPEN)
        meter_under(KEY_B, meter.meter_url, FAILURES_TO_OPEN)
        meter_under(KEY_A, meter.meter_url, 2)
        meter_under(KEY_B, meter.meter_url, 4)
        del meter.status_by_key[KEY_B]

        left = revenium_middleware.flush_metering(10)

        delivered = meter.accepted_for(KEY_B)
        assert len(delivered) == FAILURES_TO_OPEN + 4
        assert len(set(delivered)) == len(delivered)
        assert left == FAILURES_TO_OPEN + 2
        assert buffered_keys(isolated_metering) == [KEY_A] * (FAILURES_TO_OPEN + 2)

    def test_a_single_key_outage_recovers_fully_with_each_record_stored_once(self, meter, isolated_metering):
        meter.status_by_key[KEY_A] = 503
        meter_under(KEY_A, meter.meter_url, FAILURES_TO_OPEN + 4)
        del meter.status_by_key[KEY_A]

        left = revenium_middleware.flush_metering(10)

        delivered = meter.accepted_for(KEY_A)
        assert left == 0
        assert len(delivered) == FAILURES_TO_OPEN + 4
        assert len(set(delivered)) == len(delivered)
        assert isolated_metering.stats()["size"] == 0

    def test_a_hanging_address_whose_circuit_is_closed_holds_the_flush_for_one_send_timeout(self, monkeypatch):
        send_timeout = 0.2
        first_of_the_next_batch = f"B-{metering_buffer.EXIT_REPLAY_CONCURRENCY - 1}"
        replayer = HangingReplayer(hanging={KEY_A}, released_by=first_of_the_next_batch, honours_timeout=True)
        buffer = flushed_by_flush_metering(monkeypatch, replayer, send_timeout)
        buffer.push("ai", record(KEY_A, "A-0"))
        for n in range(100):
            buffer.push("ai", record(KEY_B, f"B-{n}"))

        started = time.monotonic()
        left = revenium_middleware.flush_metering(60)

        assert replayer.hang_timeouts == [send_timeout]
        assert replayer.hangs_released == [False]
        assert time.monotonic() - started >= send_timeout
        assert replayer.order.index(("end", "A-0")) < replayer.order.index(("start", first_of_the_next_batch))
        assert sorted(replayer.delivered) == sorted(f"B-{n}" for n in range(100))
        assert left == 1
        assert delivery_circuit.get_circuit((KEY_A, URL))._consecutive_failures == 1

    def test_a_hanging_address_whose_circuit_is_open_does_not_spend_the_deadline_of_the_others(self, monkeypatch):
        replayer = HangingReplayer(hanging={KEY_A}, released_by="B-99", honours_timeout=False)
        buffer = flushed_by_flush_metering(monkeypatch, replayer, send_timeout=60)
        open_circuit(KEY_A)
        for n in range(3):
            buffer.push("ai", record(KEY_A, f"A-{n}"))
        for n in range(100):
            buffer.push("ai", record(KEY_B, f"B-{n}"))

        left = revenium_middleware.flush_metering(60)

        assert replayer.hangs_released == [True]
        assert sorted(replayer.delivered) == sorted(f"B-{n}" for n in range(100))
        assert left == 3

    def test_hanging_probes_of_open_circuits_never_take_every_replay_slot_from_the_other_records(self, monkeypatch):
        open_keys = [f"hak_fake_open_tenant_{n}" for n in range(metering_buffer.EXIT_REPLAY_CONCURRENCY)]
        replayer = HangingReplayer(hanging=open_keys, released_by="B-0", honours_timeout=False)
        buffer = flushed_by_flush_metering(monkeypatch, replayer, send_timeout=60)
        batches = []
        start_replays = metering_buffer._start_replays

        def noting_each_batch(replay_fn, events, *args, **kwargs):
            batches.append([event.payload["seq"] for event in events])
            return start_replays(replay_fn, events, *args, **kwargs)

        monkeypatch.setattr(metering_buffer, "_start_replays", noting_each_batch)
        for key in open_keys:
            open_circuit(key)
            buffer.push("ai", record(key, f"{key}-0"))
        for n in range(10):
            buffer.push("ai", record(KEY_B, f"B-{n}"))

        left = revenium_middleware.flush_metering(10)

        probe_slots = metering_buffer.EXIT_REPLAY_CONCURRENCY - metering_buffer.REPLAY_SLOTS_KEPT_FROM_PROBES
        assert sorted(replayer.delivered) == sorted(f"B-{n}" for n in range(10))
        assert "B-0" in batches[0]
        assert sum(not seq.startswith("B-") for seq in batches[0]) == probe_slots
        assert replayer.hangs_released == [True] * len(open_keys)
        assert left == len(open_keys)

    def test_a_background_flush_waiting_only_on_a_hanging_probe_gives_way_to_flush_metering(self, monkeypatch):
        release, waiting_on_the_probe = threading.Event(), threading.Event()
        b_attempts = []

        def replay(event, timeout_seconds):
            if event.payload["seq"] == "A-0":
                release.wait(HangingReplayer.LIMIT_SECONDS)
                raise httpx.ReadTimeout("no answer")
            b_attempts.append(event.payload["seq"])
            if len(b_attempts) == 1:
                raise service_unavailable()

        buffer = flushed_by_flush_metering(monkeypatch, replay, send_timeout=60)
        monkeypatch.setattr(buffer, "_ensure_flush_thread", lambda: None)
        wait_for_a_probe_or_a_push = buffer._wait_for_a_probe_or_a_push

        def noting_the_wait(*args):
            waiting_on_the_probe.set()
            wait_for_a_probe_or_a_push(*args)

        monkeypatch.setattr(buffer, "_wait_for_a_probe_or_a_push", noting_the_wait)
        open_circuit(KEY_A)
        buffer.push("ai", record(KEY_A, "A-0"))
        buffer.push("ai", record(KEY_B, "B-0"))
        background = threading.Thread(target=buffer.flush, daemon=True)
        background.start()

        try:
            assert waiting_on_the_probe.wait(HangingReplayer.LIMIT_SECONDS)
            left = revenium_middleware.flush_metering(1)
        finally:
            release.set()
            background.join(HangingReplayer.LIMIT_SECONDS)

        assert b_attempts == ["B-0", "B-0"]
        assert left == 1

    def test_probes_left_by_a_wider_flush_do_not_take_every_slot_of_the_narrower_flush_that_follows(self):
        probes_a_wide_flush_starts = metering_buffer._probe_slots(metering_buffer.EXIT_REPLAY_CONCURRENCY)
        assert probes_a_wide_flush_starts > metering_buffer.REPLAY_CONCURRENCY
        open_keys = [f"hak_fake_open_tenant_{n}" for n in range(probes_a_wide_flush_starts)]
        healthy = [f"B-{n}" for n in range(metering_buffer.REPLAY_SLOTS_KEPT_FROM_PROBES + 2)]
        release, every_healthy_record_delivered = threading.Event(), threading.Event()
        probes_started, delivered = [], []

        def replay(event, timeout_seconds):
            seq = event.payload["seq"]
            if seq.startswith("B-"):
                delivered.append(seq)
                if len(delivered) == len(healthy):
                    every_healthy_record_delivered.set()
                return
            probes_started.append(seq)
            release.wait(HangingReplayer.LIMIT_SECONDS)

        buffer = MeteringBuffer(
            max_size=1000, flush_interval=3600, replay_fn=replay,
            replay_concurrency=metering_buffer.REPLAY_CONCURRENCY,
            exit_replay_concurrency=metering_buffer.EXIT_REPLAY_CONCURRENCY,
        )
        for key in open_keys:
            open_circuit(key)
            buffer.push("ai", record(key, f"{key}-0"))
        background = threading.Thread(target=buffer.flush, daemon=True)

        try:
            buffer.flush(deadline_seconds=0.2)
            probes_left_to_the_next_flush = len(probes_started)
            for seq in healthy:
                buffer.push("ai", record(KEY_B, seq))
            background.start()
            delivered_while_every_probe_hung = every_healthy_record_delivered.wait(3)
        finally:
            release.set()
            if background.is_alive():
                background.join(HangingReplayer.LIMIT_SECONDS)

        assert probes_left_to_the_next_flush == probes_a_wide_flush_starts
        assert delivered_while_every_probe_hung
        assert sorted(delivered) == sorted(healthy)
        assert buffer.undelivered() == 0


def refuse_to_start(thread):
    raise RuntimeError("can't create new thread at interpreter shutdown")


def exit_while_a_background_probe_hangs(monkeypatch, replayer, healthy, threads_start_at_exit=True):
    """Run the exit drain while a background flush probes ``KEY_A``'s open circuit through ``replayer``.

    The background flush replays one record at a time, so the ``healthy``
    records queued for ``KEY_B`` while its probe replays wait for the exit
    drain. Returns the buffer and the records delivered before the probe was
    released; ``replayer.order`` also notes when the replay clients closed.
    """
    monkeypatch.setenv(Config.ENV_REVENIUM_SHUTDOWN_TIMEOUT_SECONDS, "5")
    probe_started = threading.Event()

    def replay(event, timeout_seconds):
        if event.payload["seq"] == "A-0":
            probe_started.set()
        replayer(event, timeout_seconds)

    buffer = MeteringBuffer(
        max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=1,
        exit_replay_concurrency=metering_buffer.EXIT_REPLAY_CONCURRENCY,
    )
    monkeypatch.setattr(metering_buffer, "_buffer", buffer)
    monkeypatch.setattr(metering_pool, "_pool", None)
    monkeypatch.setattr(buffer, "_ensure_flush_thread", lambda: None)
    close_all = buffer._replay_clients.close_all

    def noting_when_clients_close():
        replayer._note("clients closed", None)
        close_all()

    monkeypatch.setattr(buffer._replay_clients, "close_all", noting_when_clients_close)
    open_circuit(KEY_A)
    buffer.push("ai", record(KEY_A, "A-0"))
    background = threading.Thread(target=buffer.flush, daemon=True)
    background.start()
    assert probe_started.wait(HangingReplayer.LIMIT_SECONDS)
    for n in range(healthy):
        buffer.push("ai", record(KEY_B, f"B-{n}"))

    try:
        with monkeypatch.context() as at_exit:
            if not threads_start_at_exit:
                at_exit.setattr(threading.Thread, "start", refuse_to_start)
            metering.handle_exit()
        delivered_before_the_probe_was_released = list(replayer.delivered)
    finally:
        replayer.release.set()
        background.join(HangingReplayer.LIMIT_SECONDS)
        metering.shutdown_event.clear()
    return buffer, delivered_before_the_probe_was_released


class TestExitDrain:
    def test_a_probe_hanging_in_a_background_flush_does_not_keep_the_exit_flush_from_the_other_records(
        self, monkeypatch
    ):
        replayer = HangingReplayer(hanging={KEY_A}, released_by="B-0", honours_timeout=False)

        buffer, delivered = exit_while_a_background_probe_hangs(monkeypatch, replayer, healthy=10)

        assert sorted(delivered) == sorted(f"B-{n}" for n in range(10))
        assert replayer.hangs_released == [True]
        assert replayer.order.index(("start", "B-0")) < replayer.order.index(("end", "A-0"))
        assert replayer.order.index(("end", "A-0")) < replayer.order.index(("clients closed", None))
        assert [event.payload["seq"] for event in buffer._events] == ["A-0"]
        assert buffer.undelivered() == 1

    def test_an_exit_flush_that_cannot_start_threads_replays_the_other_records_beside_a_probe_in_flight(
        self, monkeypatch
    ):
        healthy = metering_buffer.EXIT_REPLAY_CONCURRENCY + 5
        last = f"B-{healthy - 1}"
        replayer = HangingReplayer(hanging={KEY_A}, released_by=last, honours_timeout=False)

        buffer, delivered = exit_while_a_background_probe_hangs(
            monkeypatch, replayer, healthy, threads_start_at_exit=False
        )

        assert sorted(delivered) == sorted(f"B-{n}" for n in range(healthy))
        assert replayer.hangs_released == [True]
        assert replayer.order.index(("start", last)) < replayer.order.index(("end", "A-0"))
        assert [event.payload["seq"] for event in buffer._events] == ["A-0"]
        assert buffer.undelivered() == 1

    def test_an_exit_flush_that_cannot_start_threads_replays_the_other_records_before_a_new_probe(self, monkeypatch):
        monkeypatch.setenv(Config.ENV_REVENIUM_SHUTDOWN_TIMEOUT_SECONDS, "1")
        healthy = metering_buffer.EXIT_REPLAY_CONCURRENCY + 5
        last = f"B-{healthy - 1}"
        replayer = HangingReplayer(hanging={KEY_A}, released_by=last, honours_timeout=True)
        buffer = flushed_by_flush_metering(monkeypatch, replayer, send_timeout=60)
        monkeypatch.setattr(metering_pool, "_pool", None)
        monkeypatch.setattr(buffer, "_ensure_flush_thread", lambda: None)
        open_circuit(KEY_A)
        buffer.push("ai", record(KEY_A, "A-0"))
        for n in range(healthy):
            buffer.push("ai", record(KEY_B, f"B-{n}"))

        try:
            with monkeypatch.context() as at_exit:
                at_exit.setattr(threading.Thread, "start", refuse_to_start)
                metering.handle_exit()
        finally:
            metering.shutdown_event.clear()

        assert sorted(replayer.delivered) == sorted(f"B-{n}" for n in range(healthy))
        assert replayer.order.index(("end", last)) < replayer.order.index(("start", "A-0"))
        assert replayer.hangs_released == [True]
        assert [event.payload["seq"] for event in buffer._events] == ["A-0"]

    def test_a_flush_metering_call_that_overlaps_shutdown_hands_its_probe_to_the_exit_drain_and_it_is_not_sent_again(
        self, monkeypatch
    ):
        monkeypatch.setenv(Config.ENV_REVENIUM_SHUTDOWN_TIMEOUT_SECONDS, "2")
        probe_started, release = threading.Event(), threading.Event()
        attempts, clients_closed_while_probing = [], []

        def replay(event, timeout_seconds):
            attempts.append(event.payload["seq"])
            probe_started.set()
            release.wait(HangingReplayer.LIMIT_SECONDS)
            raise httpx.ReadTimeout("no answer")

        buffer = flushed_by_flush_metering(monkeypatch, replay, send_timeout=60)
        monkeypatch.setattr(metering_pool, "_pool", None)
        monkeypatch.setattr(buffer, "_ensure_flush_thread", lambda: None)
        close_all = buffer._replay_clients.close_all

        def noting_when_clients_close():
            clients_closed_while_probing.append(not release.is_set())
            close_all()

        monkeypatch.setattr(buffer._replay_clients, "close_all", noting_when_clients_close)
        open_circuit(KEY_A)
        buffer.push("ai", record(KEY_A, "A-0"))
        overlapping = threading.Thread(target=revenium_middleware.flush_metering, args=(0.5,), daemon=True)
        overlapping.start()

        try:
            assert probe_started.wait(HangingReplayer.LIMIT_SECONDS)
            metering.handle_exit()
            held_after_the_exit_drain = [event.payload["seq"] for event in buffer._events]
        finally:
            release.set()
            overlapping.join(HangingReplayer.LIMIT_SECONDS)
            metering.shutdown_event.clear()

        assert attempts == ["A-0"]
        assert clients_closed_while_probing == [True]
        assert held_after_the_exit_drain == ["A-0"]


class TestReplayFairness:
    @pytest.mark.parametrize("deadline", [None, 5.0], ids=["background flush", "flush with a deadline"])
    def test_a_failing_keys_records_at_the_head_do_not_starve_the_others(self, deadline):
        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=16)
        for i in range(100):
            buffer.push("ai", record(KEY_A, f"{KEY_A}-{i}"))
        open_by_replay(buffer)
        for i in range(20):
            buffer.push("ai", record(KEY_B, f"{KEY_B}-{i}"))
        replayer.calls.clear()

        result = buffer.flush(deadline_seconds=deadline)

        assert replayer.tried(KEY_A) == [f"{KEY_A}-0"]
        assert sorted(replayer.tried(KEY_B)) == sorted(f"{KEY_B}-{i}" for i in range(20))
        assert result["sent"] == 20
        assert [event.payload["seq"] for event in buffer._events] == [f"{KEY_A}-{i}" for i in range(100)]

    def test_a_key_whose_probe_succeeds_replays_the_rest_of_its_records_in_the_same_flush(self):
        replayer = TenantReplayer(failing={KEY_A, KEY_B})
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=16)
        for i in range(30):
            buffer.push("ai", record(KEY_A, f"{KEY_A}-{i}"))
            buffer.push("ai", record(KEY_B, f"{KEY_B}-{i}"))
        open_by_replay(buffer)
        replayer.failing = {KEY_A}
        replayer.calls.clear()

        result = buffer.flush()

        assert replayer.tried(KEY_A) == [f"{KEY_A}-0"]
        assert replayer.tried(KEY_B)[0] == f"{KEY_B}-0"
        assert sorted(replayer.tried(KEY_B)) == sorted(f"{KEY_B}-{i}" for i in range(30))
        assert result["sent"] == 30
        assert [event.payload["seq"] for event in buffer._events] == [f"{KEY_A}-{i}" for i in range(30)]

    def test_open_circuits_beyond_the_probe_slots_are_probed_in_the_same_flush_with_their_oldest_record(self):
        keys = [f"hak_fake_open_tenant_{n}" for n in range(20)]
        replayer = TenantReplayer()
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=16)
        for key in keys:
            open_circuit(key)
        for i in range(3):
            for key in keys:
                buffer.push("ai", record(key, f"{key}-{i}"))

        result = buffer.flush()

        assert result["sent"] == 60
        assert [replayer.tried(key)[0] for key in keys] == [f"{key}-0" for key in keys]

    def test_open_circuits_whose_probes_fail_keep_every_record_in_order(self):
        keys = [f"hak_fake_open_tenant_{n}" for n in range(20)]
        replayer = TenantReplayer(failing=keys)
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=16)
        for key in keys:
            open_circuit(key)
        for i in range(3):
            for key in keys:
                buffer.push("ai", record(key, f"{key}-{i}"))

        result = buffer.flush()

        assert result == {"sent": 0, "expired": 0, "discarded": 0, "remaining": 60}
        assert [replayer.tried(key) for key in keys] == [[f"{key}-0"] for key in keys]
        assert [event.payload["seq"] for event in buffer._events] == [f"{key}-{i}" for i in range(3) for key in keys]

    def test_records_held_behind_a_probe_count_toward_capacity_and_keep_their_order(self):
        seen = {}

        def replay(event, timeout_seconds):
            if event.payload["seq"] == f"{KEY_A}-0" and "undelivered" not in seen:
                buffer.push("ai", record(KEY_B, "new-0"))
                buffer.push("ai", record(KEY_B, "new-1"))
                seen["undelivered"] = buffer.undelivered()
                buffer.push("ai", record(KEY_B, "new-2"))
            replayer(event, timeout_seconds)

        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=6, flush_interval=3600, replay_fn=replayer, replay_concurrency=16)
        for i in range(4):
            buffer.push("ai", record(KEY_A, f"{KEY_A}-{i}"))
        open_by_replay(buffer)
        buffer._replay_fn = replay

        buffer.flush()

        assert seen["undelivered"] == 6
        assert buffer.stats()["total_evicted"] == 1
        assert [event.payload["seq"] for event in buffer._events] == [f"{KEY_A}-{i}" for i in range(1, 4)]

    def test_a_permanently_refused_probe_closes_the_circuit_and_the_rest_replay_at_full_width(self, monkeypatch):
        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=16)
        for i in range(200):
            buffer.push("ai", record(KEY_A, f"{KEY_A}-{i}"))
        open_by_replay(buffer)
        replayer.failing = set()
        replayer.refusing = {KEY_A}
        replayer.calls.clear()
        visits = []
        lane_of = metering_buffer._lane
        monkeypatch.setattr(metering_buffer, "_lane", lambda event: visits.append(event) or lane_of(event))

        result = buffer.flush()

        assert not delivery_circuit.get_circuit((KEY_A, URL)).is_open()
        assert result["discarded"] == 200
        assert len(visits) <= 4 * 200

    def test_a_probe_that_fails_without_an_answer_leaves_its_lane_for_the_next_flush_visiting_each_record_once(
        self, monkeypatch
    ):
        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=16)
        for i in range(50):
            buffer.push("ai", record(KEY_A, f"{KEY_A}-{i}"))
        open_by_replay(buffer)
        replayer.failing = set()
        replayer.broken = {f"{KEY_A}-0"}
        replayer.calls.clear()
        for i in range(5):
            buffer.push("ai", record(KEY_B, f"{KEY_B}-{i}"))
        visits = []
        lane_of = metering_buffer._lane
        monkeypatch.setattr(metering_buffer, "_lane", lambda event: visits.append(event) or lane_of(event))

        result = buffer.flush()

        assert replayer.tried(KEY_A) == [f"{KEY_A}-0"]
        assert result == {"sent": 5, "expired": 0, "discarded": 1, "remaining": 49}
        assert [event.payload["seq"] for event in buffer._events] == [f"{KEY_A}-{i}" for i in range(1, 50)]
        assert len(visits) <= 2 * 55

    def test_eviction_takes_the_oldest_record_whichever_queue_holds_it(self):
        c_pushed, c_replaying = threading.Event(), threading.Event()

        def replay(event, timeout_seconds):
            seq = event.payload["seq"]
            if seq == "B-0":
                for n in range(3):
                    buffer.push("ai", record(KEY_C, f"C-{n}"))
                c_pushed.set()
                c_replaying.wait(HangingReplayer.LIMIT_SECONDS)
            elif seq == "A-0":
                c_pushed.wait(HangingReplayer.LIMIT_SECONDS)
            elif seq.startswith("C-"):
                c_replaying.set()
            replayer(event, timeout_seconds)

        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=4, flush_interval=3600, replay_fn=replay, replay_concurrency=16)
        buffer.push("ai", record(KEY_B, "B-0"))
        buffer.push("ai", record(KEY_B, "B-1"))
        buffer.push("ai", record(KEY_A, "A-0"))
        for _ in range(FAILURES_TO_OPEN):
            delivery_circuit.get_circuit((KEY_B, URL)).record_failure()

        buffer.flush()

        assert buffer.stats()["total_evicted"] == 1
        assert "B-1" not in [payload["seq"] for payload in replayer.calls]
        assert [event.payload["seq"] for event in buffer._events] == ["A-0"]

    def test_a_probe_still_replaying_at_a_flush_deadline_is_settled_by_the_next_flush_and_not_sent_again(self):
        probe_started, release = threading.Event(), threading.Event()
        attempts = []

        def replay(event, timeout_seconds):
            attempts.append(event.payload["seq"])
            if event.payload["seq"] == "A-0":
                probe_started.set()
                release.wait(HangingReplayer.LIMIT_SECONDS)

        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=16)
        open_circuit(KEY_A)
        buffer.push("ai", record(KEY_A, "A-0"))
        buffer.push("ai", record(KEY_A, "A-1"))

        try:
            at_the_deadline = buffer.flush(deadline_seconds=0.2)
            assert probe_started.is_set()
            held_while_the_probe_replays = [event.payload["seq"] for event in buffer._events]
        finally:
            release.set()
        next_flush = buffer.flush()

        assert at_the_deadline == {"sent": 0, "expired": 0, "discarded": 0, "remaining": 2}
        assert held_while_the_probe_replays == ["A-1"]
        assert next_flush == {"sent": 2, "expired": 0, "discarded": 0, "remaining": 0}
        assert attempts == ["A-0", "A-1"]
        assert not delivery_circuit.get_circuit((KEY_A, URL)).is_open()

    def test_a_probe_alone_in_its_batch_does_not_hold_the_flush_while_another_answered_probe_waits(self):
        a_started, a_released = threading.Event(), threading.Event()
        hangs_released = []

        def replay(event, timeout_seconds):
            seq = event.payload["seq"]
            if seq == "C-0":
                buffer.push("ai", record(KEY_A, "A-0"))
            elif seq == "B-0":
                a_started.wait(HangingReplayer.LIMIT_SECONDS)
            elif seq == "B-1":
                a_released.set()
            elif seq == "A-0":
                a_started.set()
                hangs_released.append(a_released.wait(HangingReplayer.LIMIT_SECONDS))
                raise httpx.ReadTimeout("no answer")

        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=16)
        open_circuit(KEY_A)
        open_circuit(KEY_B)
        for seq in ("B-0", "C-0", "B-1", "B-2"):
            buffer.push("ai", record(KEY_C if seq == "C-0" else KEY_B, seq))

        result = buffer.flush()

        assert hangs_released == [True]
        assert result == {"sent": 4, "expired": 0, "discarded": 0, "remaining": 1}
        assert [event.payload["seq"] for event in buffer._events] == ["A-0"]

    def test_a_record_buffered_while_the_flush_waits_on_a_probe_is_replayed_before_the_probe_ends(self):
        scan_came_up_empty, c_started = threading.Event(), threading.Event()
        hangs_released = []

        def replay(event, timeout_seconds):
            if event.payload["seq"] == "C-0":
                c_started.set()
                return
            scan_came_up_empty.wait(HangingReplayer.LIMIT_SECONDS)
            buffer.push("ai", record(KEY_C, "C-0"))
            hangs_released.append(c_started.wait(HangingReplayer.LIMIT_SECONDS))
            raise httpx.ReadTimeout("no answer")

        def take_noting_an_empty_scan(*args):
            batch = take(*args)
            if not batch.events:
                scan_came_up_empty.set()
            return batch

        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=16)
        take = buffer._take_replay_batch
        buffer._take_replay_batch = take_noting_an_empty_scan
        open_circuit(KEY_A)
        buffer.push("ai", record(KEY_A, "A-0"))

        result = buffer.flush()

        assert hangs_released == [True]
        assert result == {"sent": 1, "expired": 0, "discarded": 0, "remaining": 1}

    def test_records_waiting_for_a_probe_slot_replay_in_order_once_their_circuit_closes_while_every_probe_hangs(
        self,
    ):
        b_started = threading.Event()
        hangs_released, b_replayed = [], []

        def replay(event, timeout_seconds):
            seq = event.payload["seq"]
            if seq == "C-0":
                delivery_circuit.get_circuit((KEY_B, URL)).record_success()
            elif seq.startswith("B-"):
                b_replayed.append(seq)
                b_started.set()
            else:
                hangs_released.append(b_started.wait(HangingReplayer.LIMIT_SECONDS))
                raise httpx.ReadTimeout("no answer")

        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=2)
        open_circuit(KEY_A)
        open_circuit(KEY_B)
        for key, seq in ((KEY_A, "A-0"), (KEY_B, "B-0"), (KEY_B, "B-1"), (KEY_C, "C-0")):
            buffer.push("ai", record(key, seq))

        result = buffer.flush()

        assert hangs_released == [True]
        assert b_replayed == ["B-0", "B-1"]
        assert result == {"sent": 3, "expired": 0, "discarded": 0, "remaining": 1}

    def test_a_live_send_that_closes_a_circuit_waiting_for_a_probe_slot_wakes_the_flush_waiting_on_the_probes(
        self, monkeypatch
    ):
        scan_came_up_empty, b_started = threading.Event(), threading.Event()
        hangs_released = []
        answering_client = SimpleNamespace(
            api_key=KEY_B, base_url=URL, ai=SimpleNamespace(create_completion=lambda **kwargs: None)
        )

        def replay(event, timeout_seconds):
            if event.payload["seq"] == "B-0":
                b_started.set()
                return
            scan_came_up_empty.wait(HangingReplayer.LIMIT_SECONDS)
            submit_ai_event("completion", dict(COMPLETION_ARGS))
            hangs_released.append(b_started.wait(HangingReplayer.LIMIT_SECONDS))
            raise httpx.ReadTimeout("no answer")

        def take_noting_an_empty_scan(*args):
            batch = take(*args)
            if not batch.events:
                scan_came_up_empty.set()
            return batch

        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=2)
        monkeypatch.setattr(metering_buffer, "_buffer", buffer)
        monkeypatch.setattr(buffer, "_ensure_flush_thread", lambda: None)
        monkeypatch.setattr(metering_submission, "current_client", lambda: answering_client)
        take = buffer._take_replay_batch
        buffer._take_replay_batch = take_noting_an_empty_scan
        open_circuit(KEY_A)
        open_circuit(KEY_B)
        buffer.push("ai", record(KEY_A, "A-0"))
        buffer.push("ai", record(KEY_B, "B-0"))

        result = buffer.flush()

        assert hangs_released == [True]
        assert result == {"sent": 1, "expired": 0, "discarded": 0, "remaining": 1}

    def test_a_record_taken_before_its_circuit_opened_mid_scan_is_not_mistaken_for_its_lanes_probe(
        self, monkeypatch
    ):
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=TenantReplayer(), replay_concurrency=16)
        for n in range(3):
            buffer.push("ai", record(KEY_B, f"B-{n}"))
        circuit_is_open = metering_buffer._circuit_is_open

        def opening_b_after_each_check(lane):
            was_open = circuit_is_open(lane)
            open_circuit(KEY_B)
            return was_open

        monkeypatch.setattr(metering_buffer, "_circuit_is_open", opening_b_after_each_check)
        batch = buffer._take_replay_batch(3, 1, set(), set(), buffer._register_build([]))
        b_0_delivered_while_b_1_probes = metering_buffer._Replays(
            [None, metering_buffer._NotAttempted()], [True, False], [None, None], False
        )

        still_probing = buffer._settle_batch(
            batch, b_0_delivered_while_b_1_probes, None, metering_buffer._Tally(), set()
        )

        assert [event.payload["seq"] for event in batch.events] == ["B-0", "B-1"]
        assert [probe.event.payload["seq"] for probe in still_probing] == ["B-1"]
        assert [event.payload["seq"] for event in buffer._awaiting_probe] == ["B-2"]

    def test_an_answered_probe_resumes_its_lane_in_the_same_flush_after_an_older_record_of_it_failed(
        self, monkeypatch
    ):
        attempts = []

        def replay(event, timeout_seconds):
            attempts.append(event.payload["seq"])
            if attempts.count("B-0") == 1 and event.payload["seq"] == "B-0":
                raise service_unavailable()

        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=16)
        for n in range(3):
            buffer.push("ai", record(KEY_B, f"B-{n}"))
        circuit_is_open = metering_buffer._circuit_is_open
        opened_mid_scan = []

        def opening_b_after_the_first_check(lane):
            was_open = circuit_is_open(lane)
            if not opened_mid_scan:
                opened_mid_scan.append(True)
                open_circuit(KEY_B)
            return was_open

        monkeypatch.setattr(metering_buffer, "_circuit_is_open", opening_b_after_the_first_check)

        result = buffer.flush()

        assert sorted(attempts[:2]) == ["B-0", "B-1"]
        assert sorted(attempts[2:]) == ["B-0", "B-2"]
        assert result == {"sent": 3, "expired": 0, "discarded": 0, "remaining": 0}
        assert not delivery_circuit.get_circuit((KEY_B, URL)).is_open()

    def test_a_probe_that_fails_keeps_its_lane_paused_though_an_older_record_of_it_was_delivered(self, monkeypatch):
        attempts = []
        the_probe_failed = threading.Event()

        def replay(event, timeout_seconds):
            seq = event.payload["seq"]
            attempts.append(seq)
            if seq == "B-1":
                the_probe_failed.set()
                raise service_unavailable()
            if seq == "B-0":
                the_probe_failed.wait(HangingReplayer.LIMIT_SECONDS)
                time.sleep(0.1)

        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replay, replay_concurrency=16)
        for n in range(3):
            buffer.push("ai", record(KEY_B, f"B-{n}"))
        circuit_is_open = metering_buffer._circuit_is_open
        opened_mid_scan = []

        def opening_b_after_the_first_check(lane):
            was_open = circuit_is_open(lane)
            if not opened_mid_scan:
                opened_mid_scan.append(True)
                open_circuit(KEY_B)
            return was_open

        monkeypatch.setattr(metering_buffer, "_circuit_is_open", opening_b_after_the_first_check)

        result = buffer.flush()

        assert sorted(attempts) == ["B-0", "B-1"]
        assert result == {"sent": 1, "expired": 0, "discarded": 0, "remaining": 2}
        assert [event.payload["seq"] for event in buffer._events] == ["B-1", "B-2"]

    def test_a_failing_key_whose_circuit_is_still_closed_gets_one_batch_of_attempts_in_a_flush(self):
        width = metering_buffer.REPLAY_CONCURRENCY
        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=width)
        for i in range(width + 10):
            buffer.push("ai", record(KEY_A, f"{KEY_A}-{i}"))
        for i in range(5):
            buffer.push("ai", record(KEY_B, f"{KEY_B}-{i}"))

        result = buffer.flush()

        assert sorted(replayer.tried(KEY_A)) == sorted(f"{KEY_A}-{i}" for i in range(width))
        assert sorted(replayer.tried(KEY_B)) == sorted(f"{KEY_B}-{i}" for i in range(5))
        assert result["sent"] == 5
        assert [event.payload["seq"] for event in buffer._events] == [f"{KEY_A}-{i}" for i in range(width + 10)]

    def test_a_failing_tool_address_does_not_hold_back_another_customers_tool_events(self):
        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=1)
        for i in range(3):
            buffer.push("tool", tool_event(KEY_A, f"{KEY_A}-tool-{i}"))
        for i in range(3):
            buffer.push("tool", tool_event(KEY_B, f"{KEY_B}-tool-{i}"))

        result = buffer.flush()

        assert replayer.tried(KEY_A) == [f"{KEY_A}-tool-0"]
        assert replayer.tried(KEY_B) == [f"{KEY_B}-tool-{i}" for i in range(3)]
        assert result["sent"] == 3
        assert [event.payload["seq"] for event in buffer._events] == [f"{KEY_A}-tool-{i}" for i in range(3)]

    def test_the_replay_debug_line_names_the_paused_lane_but_never_its_key(self, caplog):
        replayer = TenantReplayer(failing={KEY_A})
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=replayer, replay_concurrency=1)
        buffer.push("ai", record(KEY_A, "A-0"))

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            buffer.flush()

        paused = [r.getMessage() for r in caplog.records if "paused replaying" in r.getMessage()]
        assert len(paused) == 1
        assert "https://api.test" in paused[0]
        assert credential_fingerprint(KEY_A) in paused[0]
        assert KEY_A not in paused[0]


class TestCircuitPerDestination:
    def test_failures_for_one_destination_leave_another_closed(self):
        for _ in range(FAILURES_TO_OPEN):
            delivery_circuit.get_circuit((KEY_A, "https://a.test/meter/")).record_failure()

        assert delivery_circuit.get_circuit((KEY_A, "https://a.test/meter/")).is_open()
        assert not delivery_circuit.get_circuit((KEY_B, "https://a.test/meter/")).is_open()
        assert not delivery_circuit.get_circuit((KEY_A, "https://b.test/meter/")).is_open()

    def test_a_record_without_a_destination_follows_the_process_wide_client(self, monkeypatch):
        monkeypatch.setattr(metering, "client", metering._new_client(KEY_A, "https://a.test/meter/"))

        assert delivery_circuit.get_circuit() is delivery_circuit.get_circuit((KEY_A, "https://a.test/meter/"))

    def test_the_number_of_circuits_stays_bounded_and_an_open_one_outlives_quiet_ones(self):
        failing = (KEY_A, "https://a.test/meter/")
        for _ in range(FAILURES_TO_OPEN):
            delivery_circuit.get_circuit(failing).record_failure()

        for n in range(delivery_circuit.MAX_CIRCUITS * 2):
            delivery_circuit.get_circuit((f"hak_fake_customer_{n}", "https://a.test/meter/"))

        assert delivery_circuit.circuit_count() <= delivery_circuit.MAX_CIRCUITS
        assert delivery_circuit.get_circuit(failing).is_open()

    def test_its_warnings_name_the_address_but_never_the_key(self, caplog):
        circuit = delivery_circuit.get_circuit((KEY_A, "https://user:secret@a.test:8443/meter/?token=x"))
        with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
            for _ in range(FAILURES_TO_OPEN):
                circuit.record_failure()
            circuit.record_success()

        text = "\n".join(record.getMessage() for record in caplog.records)
        assert "https://a.test:8443" in text
        assert KEY_A not in text
        assert "secret" not in text and "token" not in text

    def test_its_warnings_leave_out_the_path_which_a_gateway_address_can_carry_a_credential_in(self, caplog):
        circuit = delivery_circuit.get_circuit((KEY_A, GATEWAY_URL))
        with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
            for _ in range(FAILURES_TO_OPEN):
                circuit.record_failure()
            circuit.record_success()

        text = "\n".join(record.getMessage() for record in caplog.records)
        assert "https://gateway.test" in text
        assert "sk-path-credential" not in text

    def test_a_redirect_warning_leaves_out_the_path_of_both_addresses(self, caplog):
        location = "https://other.test/t/sk-other-credential/meter/"

        with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
            assert metering_buffer.warn_if_redirected(redirected_from(GATEWAY_URL, location))

        [warning] = [record.getMessage() for record in caplog.records]
        assert "https://gateway.test" in warning and "https://other.test" in warning
        assert "sk-path-credential" not in warning and "sk-other-credential" not in warning

    def test_a_redirect_to_another_path_at_the_same_address_says_so_without_naming_either_path(self, caplog):
        with caplog.at_level(logging.WARNING, logger="revenium_middleware"):
            assert metering_buffer.warn_if_redirected(redirected_from(GATEWAY_URL, "/t/sk-other-credential/meter/"))

        [warning] = [record.getMessage() for record in caplog.records]
        assert "another path at the same address" in warning
        assert "sk-path-credential" not in warning and "sk-other-credential" not in warning

    def test_the_replay_debug_line_leaves_out_the_path_a_failed_request_quotes(self, caplog):
        def replay(event, timeout_seconds):
            httpx.Response(503, request=httpx.Request("POST", GATEWAY_URL)).raise_for_status()

        buffer = MeteringBuffer(max_size=10, flush_interval=3600, replay_fn=replay, replay_concurrency=1)
        buffer.push("tool", {"key": KEY_A, "url": GATEWAY_URL, "seq": "tool-0", "event_payload": {}})

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            buffer.flush()

        [paused] = [r.getMessage() for r in caplog.records if "paused replaying" in r.getMessage()]
        assert "HTTPStatusError (HTTP 503)" in paused
        assert "sk-path-credential" not in paused

    def test_a_record_without_a_destination_follows_the_destination_the_process_registered(self, monkeypatch):
        monkeypatch.setattr(delivery_circuit, "_process_destination", lambda: (KEY_B, "https://b.test/meter/"))

        assert delivery_circuit.get_circuit() is delivery_circuit.get_circuit((KEY_B, "https://b.test/meter/"))

    def test_past_the_cap_new_destinations_do_not_each_scan_every_circuit(self, monkeypatch):
        for n in range(delivery_circuit.MAX_CIRCUITS):
            delivery_circuit.get_circuit((f"hak_fake_failing_{n}", "https://a.test/meter/")).record_failure()
        checks = []
        is_quiet = delivery_circuit.DeliveryCircuit.is_quiet
        monkeypatch.setattr(
            delivery_circuit.DeliveryCircuit, "is_quiet", lambda self: checks.append(1) or is_quiet(self)
        )

        for n in range(delivery_circuit.MAX_CIRCUITS // 4):
            delivery_circuit.get_circuit((f"hak_fake_customer_{n}", "https://a.test/meter/"))

        assert delivery_circuit.circuit_count() <= delivery_circuit.MAX_CIRCUITS
        assert len(checks) <= 2 * delivery_circuit.MAX_CIRCUITS

    def test_scanning_the_buffer_makes_no_circuit_for_a_destination_that_has_none(self):
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=TenantReplayer(), replay_concurrency=16)
        for key in (KEY_A, KEY_B, KEY_C):
            buffer.push("ai", record(key, f"{key}-0"))

        batch = buffer._take_replay_batch(16, 8, set(), set(), buffer._register_build([]))

        assert len(batch.events) == 3
        assert delivery_circuit.circuit_count() == 0

    def test_scanning_the_buffer_does_not_count_as_using_a_destinations_circuit(self):
        scanned = delivery_circuit.get_circuit((KEY_A, URL))
        for n in range(delivery_circuit.MAX_CIRCUITS - 1):
            delivery_circuit.get_circuit((f"hak_fake_customer_{n}", URL))
        buffer = MeteringBuffer(max_size=1000, flush_interval=3600, replay_fn=TenantReplayer(), replay_concurrency=16)
        buffer.push("ai", record(KEY_A, "A-0"))
        buffer._take_replay_batch(16, 8, set(), set(), buffer._register_build([]))

        delivery_circuit.get_circuit(("hak_fake_customer_past_the_cap", URL))

        assert delivery_circuit.get_circuit((KEY_A, URL)) is not scanned


def failing_client(**identity):
    """A metering client with only the given ``api_key`` / ``base_url`` attributes, whose sends fail with a 503."""

    def create_completion(**kwargs):
        raise service_unavailable()

    return SimpleNamespace(ai=SimpleNamespace(create_completion=create_completion), **identity)


INCOMPLETE_IDENTITIES = {
    "no key or address": {},
    "key without an address attribute": {"api_key": KEY_A},
    "key with address None": {"api_key": KEY_A, "base_url": None},
    "key with an empty address": {"api_key": KEY_A, "base_url": ""},
    "address without a key": {"base_url": URL},
    "empty key": {"api_key": "", "base_url": URL},
    "key that is not a string": {"api_key": 42, "base_url": URL},
}


class TestDestinationIdentity:
    @pytest.mark.parametrize("identity", INCOMPLETE_IDENTITIES.values(), ids=INCOMPLETE_IDENTITIES.keys())
    def test_a_client_without_a_usable_key_and_address_has_no_destination_of_its_own(self, identity):
        assert delivery_circuit.destination_of(SimpleNamespace(**identity)) is None

    def test_no_client_has_no_destination(self):
        assert delivery_circuit.destination_of(None) is None

    def test_a_client_names_its_key_and_address_as_text(self):
        client = SimpleNamespace(api_key=KEY_A, base_url=httpx.URL(URL))

        assert delivery_circuit.destination_of(client) == (KEY_A, URL)

    def test_a_forked_child_names_its_parents_destination_while_it_rebuilds_the_client(self, monkeypatch):
        seen_while_building = []

        def new_client(api_key, base_url):
            seen_while_building.append(metering.process_destination())
            return SimpleNamespace(api_key=api_key, base_url=httpx.URL(base_url))

        monkeypatch.setattr(metering, "client", None)
        monkeypatch.setattr(metering, "_client_settings_from_parent", (KEY_C, PROCESS_URL))
        monkeypatch.setattr(metering, "_new_client", new_client)
        monkeypatch.setattr(metering, "_sync_client_reexports", lambda new: None)

        metering._rebuild_client_inherited_at_fork()

        assert seen_while_building == [(KEY_C, PROCESS_URL)]
        assert metering.process_destination() == (KEY_C, PROCESS_URL)
        assert metering._client_settings_from_parent is None

    @pytest.mark.parametrize(
        "identity, expected",
        [(identity, (KEY_C, PROCESS_URL)) for identity in INCOMPLETE_IDENTITIES.values()]
        + [({"api_key": KEY_A, "base_url": httpx.URL(URL)}, (KEY_A, URL))],
        ids=list(INCOMPLETE_IDENTITIES.keys()) + ["key and address"],
    )
    def test_a_live_failure_counts_against_its_destinations_circuit_or_else_the_process_wide_one(
        self, identity, expected, monkeypatch, isolated_metering
    ):
        monkeypatch.setattr(metering, "client", metering._new_client(KEY_C, PROCESS_URL))
        monkeypatch.setattr(metering_submission, "current_client", lambda: failing_client(**identity))

        submit_ai_event("completion", dict(COMPLETION_ARGS))

        assert delivery_circuit.get_circuit(expected)._consecutive_failures == 1

    def test_a_buffered_record_with_a_key_and_address_replays_in_their_lane(self, monkeypatch, isolated_metering):
        monkeypatch.setattr(metering, "client", metering._new_client(KEY_C, PROCESS_URL))
        monkeypatch.setattr(
            metering_submission, "current_client", lambda: failing_client(api_key=KEY_A, base_url=httpx.URL(URL))
        )

        submit_ai_event("completion", dict(COMPLETION_ARGS))

        [buffered] = isolated_metering._events
        assert metering_buffer._lane(buffered).destination == (KEY_A, URL)

    @pytest.mark.parametrize("identity", INCOMPLETE_IDENTITIES.values(), ids=INCOMPLETE_IDENTITIES.keys())
    def test_a_buffered_record_without_a_destination_is_discarded_unsent_not_sent_under_the_process_wide_key(
        self, identity, monkeypatch, meter, isolated_metering
    ):
        monkeypatch.setattr(metering, "client", metering._new_client(KEY_C, meter.meter_url))
        monkeypatch.setattr(metering_submission, "current_client", lambda: failing_client(**identity))
        submit_ai_event("completion", dict(COMPLETION_ARGS))

        result = isolated_metering.flush()

        assert result == {"sent": 0, "expired": 0, "discarded": 1, "remaining": 0}
        assert meter.attempts == []

    def test_a_record_without_a_destination_never_stands_as_the_probe_of_the_process_wide_lane(
        self, monkeypatch, meter, isolated_metering
    ):
        process = (KEY_C, meter.meter_url)
        monkeypatch.setattr(metering, "client", metering._new_client(*process))
        for _ in range(FAILURES_TO_OPEN):
            delivery_circuit.get_circuit(process).record_failure()
        isolated_metering.push("ai", frozen_record(SimpleNamespace(), "no-destination"))
        for n in range(3):
            isolated_metering.push("ai", frozen_record(metering.client, f"process-{n}"))

        result = isolated_metering.flush(deadline_seconds=5)

        assert result == {"sent": 3, "expired": 0, "discarded": 1, "remaining": 0}
        assert sorted(meter.accepted_for(KEY_C)) == [f"process-{n}" for n in range(3)]
        assert not delivery_circuit.get_circuit(process).is_open()

    def test_a_wrapped_default_replay_still_discards_a_record_without_a_destination_before_it_can_probe(
        self, monkeypatch, meter, isolated_metering
    ):
        process = (KEY_C, meter.meter_url)
        monkeypatch.setattr(metering, "client", metering._new_client(*process))
        open_circuit_of = delivery_circuit.get_circuit(process)
        for _ in range(FAILURES_TO_OPEN):
            open_circuit_of.record_failure()
        default_replay = isolated_metering._replay_fn
        isolated_metering._replay_fn = lambda event, timeout_seconds: default_replay(event, timeout_seconds)
        isolated_metering.push("ai", frozen_record(SimpleNamespace(), "no-destination"))
        isolated_metering.push("ai", frozen_record(metering.client, "process-0"))

        result = isolated_metering.flush(deadline_seconds=5)

        assert result == {"sent": 1, "expired": 0, "discarded": 1, "remaining": 0}
        assert not open_circuit_of.is_open()


def test_an_asyncio_service_meters_two_keys_concurrently_without_one_pausing_the_other(meter, isolated_metering):
    meter.status_by_key[KEY_A] = 503

    async def tenant(key, count):
        for _ in range(count):
            with revenium_middleware.metering_key(key, base_url=meter.meter_url):
                task = metering.run_async_in_thread(one_record())
            await asyncio.get_running_loop().run_in_executor(None, task.join, 15)

    async def both():
        await tenant(KEY_A, FAILURES_TO_OPEN)
        await asyncio.gather(tenant(KEY_A, 5), tenant(KEY_B, 10))

    asyncio.run(both())

    assert len(meter.accepted_for(KEY_B)) == 10
