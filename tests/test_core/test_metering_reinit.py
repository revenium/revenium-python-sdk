"""The metering client must be (re)initializable after import.

The client was a module-level singleton snapshotted from the environment once
at import time: env vars populated later (vault bootstraps, Django settings,
import-order accidents) were silently ignored forever, and there was no
programmatic configuration API at all.
"""
import logging
import threading
from collections import OrderedDict
from unittest.mock import MagicMock

import pytest
from leaked_key_parts import FAKE_KEY, SCOPED_FAKE_KEY, leaked_key_parts
from test_core.test_metering_address import DROPPED_PART_WARNING

import revenium_middleware
from revenium_middleware import _core
from revenium_middleware._core import config, metering, metering_pool, metering_submission
from revenium_middleware._metering import decorator as tool_metering


@pytest.fixture()
def unconfigured_client(monkeypatch):
    """Simulate a process whose import happened before env vars were set."""
    monkeypatch.delenv("REVENIUM_METERING_API_KEY", raising=False)
    monkeypatch.delenv("REVENIUM_METERING_BASE_URL", raising=False)
    for module in (metering, metering_submission, _core, revenium_middleware):
        if hasattr(module, "client"):
            monkeypatch.setattr(module, "client", None)
    monkeypatch.setattr(metering, "_last_failed_key", None)
    monkeypatch.setattr(metering, "_process_off", None, raising=False)
    monkeypatch.setattr(config, "_warned_malformed_keys", OrderedDict(), raising=False)
    return monkeypatch


def test_env_var_set_after_import_reaches_submit(unconfigured_client):
    """The audit repro: key exported after import must not disable metering forever."""
    assert metering_submission.submit_ai_event("completion", {}) is None

    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", "hak_set_after_import")

    fake_client = MagicMock()
    fake_client.ai.create_completion.return_value = "metered"
    unconfigured_client.setattr(
        metering, "_build_metering_client", lambda key, url: fake_client
    )

    assert metering_submission.submit_ai_event("completion", {}) == "metered"


def test_initialize_metering_builds_client_programmatically(unconfigured_client):
    fake_client = MagicMock()
    unconfigured_client.setattr(
        metering, "_build_metering_client", lambda key, url: fake_client
    )

    assert metering.initialize_metering(api_key="hak_program", base_url="https://example.test") is True
    assert metering.get_client() is fake_client
    # Dynamic attribute readers (e.g. anthropic's thread-safe lookup) see it too.
    assert revenium_middleware.client is fake_client


def test_initialize_metering_without_key_disables_metering(unconfigured_client):
    assert metering.initialize_metering() is False
    assert metering.get_client() is None
    assert metering_submission.submit_ai_event("completion", {}) is None


def test_get_client_does_not_rebuild_when_env_still_missing(unconfigured_client):
    calls = []

    def counting_build(key, url):
        calls.append(key)
        return None

    unconfigured_client.setattr(metering, "_build_metering_client", counting_build)

    assert metering.get_client() is None
    assert metering.get_client() is None
    # No key in the environment: nothing to (re)build from.
    assert calls == []


def test_initialize_metering_is_exported_publicly():
    assert "initialize_metering" in revenium_middleware.__all__
    assert callable(revenium_middleware.initialize_metering)


def test_missing_key_error_names_the_in_code_route(unconfigured_client, caplog):
    """BACK-4246: the startup error names the in-code alternative that meters AI calls, and not configure()."""
    caplog.set_level(logging.ERROR, logger="revenium_middleware")

    metering._build_metering_client(None, None)

    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert errors == [
        "REVENIUM_METERING_API_KEY environment variable is not set or is blank. "
        "Metering is disabled and no usage data will be sent to Revenium. "
        "Set it, or call revenium_middleware.initialize_metering(api_key=...) in code; "
        "configure() sets the key for tool events only."
    ]


# --- a malformed key switches recording off and never stops the app ---------------

NOT_RECORDED = "usage is not being recorded"
AI_RECORD = {
    "completion_start_time": "2026-01-01T00:00:00Z", "cost_type": "AI", "input_token_count": 3, "is_streamed": False,
    "model": "gpt-4o-mini", "output_token_count": 5, "provider": "OPENAI", "request_duration": 12,
    "request_time": "2026-01-01T00:00:00Z", "response_time": "2026-01-01T00:00:01Z", "stop_reason": "END",
    "total_token_count": 8, "transaction_id": "tx-malformed-key",
}


def malformed_key(tail="more"):
    return f"{SCOPED_FAKE_KEY}\n{tail}"


def not_recorded_warnings(log_lines):
    return sum(NOT_RECORDED in line for line in log_lines)


def record_one_ai_call_and_one_tool_event():
    async def send():
        metering_submission.submit_ai_event("completion", dict(AI_RECORD))

    metering.run_async_in_thread(send())
    revenium_middleware.report_tool_call(tool_id="lookup-tool", duration_ms=5)
    assert metering_pool.wait_until_idle(10)


@pytest.fixture()
def two_addresses(unconfigured_client, isolated_metering, recording_meters):
    """Address A is the one the tests set in code; the environment names address B."""
    unconfigured_client.setattr(tool_metering, "_api_key", None)
    unconfigured_client.setattr(tool_metering, "_metering_url", None)
    in_code, in_environment = recording_meters
    unconfigured_client.setenv("REVENIUM_METERING_BASE_URL", in_environment.meter_url)
    return in_code, in_environment


def request_counts(meters):
    return [len(meter.requests) for meter in meters]


def sent_only_under(meter, api_key):
    return all(request["headers"].get("x-api-key") == api_key for request in meter.requests)


@pytest.mark.parametrize("source", ["code", "environment"], ids=["code", "environment"])
@pytest.mark.parametrize("fault", ["stray-character", "wrong-prefix"], ids=["stray-character", "wrong-prefix"])
def test_a_malformed_key_returns_false_and_warns_once(unconfigured_client, sdk_log_lines, source, fault):
    key = malformed_key() if fault == "stray-character" else FAKE_KEY
    if source == "environment":
        unconfigured_client.setenv("REVENIUM_METERING_API_KEY", key)

    results = [metering.initialize_metering(api_key=key if source == "code" else None) for _ in range(2)]

    has_client = metering.get_client() is not None
    warnings = not_recorded_warnings(sdk_log_lines)
    code_point_named = any("U+000A" in line for line in sdk_log_lines)
    leaked = leaked_key_parts("\n".join(sdk_log_lines))
    assert results == [False, False]
    assert (has_client, warnings, leaked) == (False, 1, [])
    assert code_point_named is (fault == "stray-character")


@pytest.mark.parametrize("client_already_built", [True, False], ids=["client-from-environment", "no-client-yet"])
def test_a_malformed_key_in_code_is_never_replaced_by_the_environment_key(
    unconfigured_client, two_addresses, client_already_built
):
    in_code, _in_environment = two_addresses
    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", SCOPED_FAKE_KEY)
    if client_already_built:
        built = metering.process_client() is not None
        assert built

    metering.initialize_metering(api_key=malformed_key(), base_url=in_code.meter_url)
    record_one_ai_call_and_one_tool_event()
    counts_while_off = request_counts(two_addresses)

    metering.initialize_metering(api_key=SCOPED_FAKE_KEY, base_url=in_code.meter_url)
    record_one_ai_call_and_one_tool_event()

    assert counts_while_off == [0, 0]
    assert request_counts(two_addresses) == [2, 0]


def test_a_corrected_environment_key_records_at_the_address_set_in_code(unconfigured_client, two_addresses):
    in_code, _in_environment = two_addresses
    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", malformed_key())
    metering.initialize_metering(base_url=in_code.meter_url)

    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    under_the_corrected_key = sent_only_under(in_code, SCOPED_FAKE_KEY)
    assert request_counts(two_addresses) == [2, 0]
    assert under_the_corrected_key


def test_a_malformed_key_in_code_after_one_in_the_environment_stops_the_environment_retry(
    unconfigured_client, two_addresses
):
    in_code, _in_environment = two_addresses
    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", malformed_key())
    metering.initialize_metering(base_url=in_code.meter_url)
    metering.initialize_metering(api_key=malformed_key("other"))

    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    assert request_counts(two_addresses) == [0, 0]


def test_a_malformed_key_set_in_code_while_the_environment_retry_builds_wins(unconfigured_client):
    real_build = metering._build_metering_client
    results = []

    def build_while_another_thread_sets_a_key(key, url):
        unconfigured_client.setattr(metering, "_build_metering_client", real_build)
        results.append(metering.initialize_metering(api_key=malformed_key()))
        return MagicMock()

    unconfigured_client.setattr(metering, "_build_metering_client", build_while_another_thread_sets_a_key)
    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", SCOPED_FAKE_KEY)

    has_client = [metering.process_client() is not None for _event in range(2)]

    assert results == [False]
    assert has_client == [False, False]


@pytest.mark.parametrize("sequence, expected", [
    (["bad", "other-bad"], 2),
    (["bad"] * 100, 1),
    (["bad", "good", "bad"], 2),
    (["bad", "blank", "bad"], 1),
], ids=["two-keys-same-fault", "one-key-100-times", "bad-good-bad", "bad-blank-bad"])
def test_each_malformed_process_key_warns_once_until_a_good_key_is_set(
    unconfigured_client, sdk_log_lines, sequence, expected
):
    keys = {"bad": malformed_key(), "other-bad": malformed_key("other"), "good": SCOPED_FAKE_KEY, "blank": " "}

    for name in sequence:
        metering.initialize_metering(api_key=keys[name])

    assert not_recorded_warnings(sdk_log_lines) == expected


def test_at_most_256_malformed_keys_are_remembered(unconfigured_client, sdk_log_lines):
    for index in range(300):
        metering.initialize_metering(api_key=malformed_key(str(index)))

    assert len(config._warned_malformed_keys) == 256
    assert not_recorded_warnings(sdk_log_lines) == 300


def enter_and_leave_metering_key(key):
    with revenium_middleware.metering_key(key):
        pass


def test_the_same_malformed_key_warns_once_per_setting(unconfigured_client, two_addresses, sdk_log_lines):
    revenium_middleware.configure(api_key=malformed_key())
    enter_and_leave_metering_key(malformed_key())

    assert not_recorded_warnings(sdk_log_lines) == 2


def test_a_good_process_key_does_not_make_a_malformed_metering_key_warn_again(unconfigured_client, sdk_log_lines):
    enter_and_leave_metering_key(malformed_key())
    metering.initialize_metering(api_key=SCOPED_FAKE_KEY)
    enter_and_leave_metering_key(malformed_key())

    assert not_recorded_warnings(sdk_log_lines) == 1


def test_a_good_metering_key_does_not_make_a_malformed_one_warn_again(
    unconfigured_client, isolated_metering, sdk_log_lines
):
    for key in (malformed_key(), SCOPED_FAKE_KEY, malformed_key()):
        enter_and_leave_metering_key(key)

    warnings = not_recorded_warnings(sdk_log_lines)
    assert warnings == 1


def test_a_malformed_environment_key_read_while_the_retry_builds_wins(unconfigured_client):
    real_build = metering._build_metering_client

    def build_while_the_environment_changes(key, url):
        built = real_build(key, url)
        unconfigured_client.setenv("REVENIUM_METERING_API_KEY", malformed_key())
        metering.initialize_metering()
        return built

    unconfigured_client.setattr(metering, "_build_metering_client", build_while_the_environment_changes)
    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", SCOPED_FAKE_KEY)

    has_client = metering.process_client() is not None
    assert not has_client


# --- an address set in code is kept until a key arrives ---------------------------


@pytest.fixture()
def addresses_without_a_live_default(unconfigured_client, two_addresses):
    """Addresses A and B, with the SDK's default address replaced by A, so no fault can reach the live one."""
    in_code, _in_environment = two_addresses
    unconfigured_client.setattr(metering, "DEFAULT_METERING_BASE_URL", in_code.meter_url)
    return two_addresses


def key_appears_and_records(monkeypatch):
    monkeypatch.setenv("REVENIUM_METERING_API_KEY", SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()


@pytest.mark.parametrize("key_in_code", [None, "  "], ids=["no-api-key", "blank-api-key"])
def test_a_key_that_appears_later_records_at_the_address_set_in_code(
    unconfigured_client, addresses_without_a_live_default, key_in_code
):
    in_code, _in_environment = addresses_without_a_live_default

    enabled = metering.initialize_metering(api_key=key_in_code, base_url=in_code.meter_url)
    key_appears_and_records(unconfigured_client)

    under_the_key_that_appeared = sent_only_under(in_code, SCOPED_FAKE_KEY)
    assert enabled is False
    assert request_counts(addresses_without_a_live_default) == [2, 0]
    assert under_the_key_that_appeared


def test_a_later_address_replaces_the_one_kept_for_a_missing_key(
    unconfigured_client, addresses_without_a_live_default
):
    in_code, in_environment = addresses_without_a_live_default

    metering.initialize_metering(base_url=in_environment.meter_url)
    metering.initialize_metering(base_url=in_code.meter_url)
    key_appears_and_records(unconfigured_client)

    assert request_counts(addresses_without_a_live_default) == [2, 0]


@pytest.mark.parametrize(
    "setup", ["no-address", "not-http", "unreadable-port", "address-then-no-argument-call"],
    ids=["no-address", "not-http", "unreadable-port", "address-then-no-argument-call"],
)
def test_the_environment_address_is_used_when_no_usable_address_was_set_in_code(
    unconfigured_client, addresses_without_a_live_default, setup
):
    in_code, in_environment = addresses_without_a_live_default
    results = []

    if setup == "no-address":
        unconfigured_client.setenv("REVENIUM_METERING_BASE_URL", in_code.meter_url)
        results.append(metering.initialize_metering())
        unconfigured_client.setenv("REVENIUM_METERING_BASE_URL", in_environment.meter_url)
    elif setup == "not-http":
        results.append(metering.initialize_metering(base_url="localhost:9"))
    elif setup == "unreadable-port":
        results.append(metering.initialize_metering(base_url="http://127.0.0.1:not-a-port"))
    else:
        results.append(metering.initialize_metering(base_url=in_code.meter_url))
        results.append(metering.initialize_metering())
    key_appears_and_records(unconfigured_client)

    assert not any(results)
    assert request_counts(addresses_without_a_live_default) == [0, 2]


def test_a_malformed_key_that_appears_first_does_not_lose_the_address_set_in_code(
    unconfigured_client, addresses_without_a_live_default, sdk_log_lines
):
    in_code, _in_environment = addresses_without_a_live_default
    metering.initialize_metering(base_url=in_code.meter_url)

    unconfigured_client.setenv("REVENIUM_METERING_API_KEY", malformed_key())
    record_one_ai_call_and_one_tool_event()
    counts_while_malformed = request_counts(addresses_without_a_live_default)
    key_appears_and_records(unconfigured_client)

    warnings = not_recorded_warnings(sdk_log_lines)
    assert counts_while_malformed == [0, 0]
    assert request_counts(addresses_without_a_live_default) == [2, 0]
    assert warnings == 1


@pytest.mark.parametrize("middle", ["none", "blank-key", "malformed-key"],
                         ids=["none", "blank-key", "malformed-key"])
@pytest.mark.parametrize(
    "first", ["no-key", "malformed-key-in-code", "malformed-key-in-environment"],
    ids=["no-key", "malformed-key-in-code", "malformed-key-in-environment"],
)
def test_a_key_passed_later_without_an_address_records_at_the_address_set_in_code(
    unconfigured_client, addresses_without_a_live_default, first, middle
):
    in_code, _in_environment = addresses_without_a_live_default
    if first == "malformed-key-in-environment":
        unconfigured_client.setenv("REVENIUM_METERING_API_KEY", malformed_key())
    first_key = malformed_key() if first == "malformed-key-in-code" else None
    metering.initialize_metering(api_key=first_key, base_url=in_code.meter_url)
    if middle != "none":
        metering.initialize_metering(api_key="  " if middle == "blank-key" else malformed_key("other"))

    metering.initialize_metering(api_key=SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    under_the_good_key = sent_only_under(in_code, SCOPED_FAKE_KEY)
    assert request_counts(addresses_without_a_live_default) == [2, 0]
    assert under_the_good_key


def test_an_address_passed_with_the_key_replaces_the_kept_one(addresses_without_a_live_default):
    in_code, in_environment = addresses_without_a_live_default
    metering.initialize_metering(base_url=in_code.meter_url)

    metering.initialize_metering(api_key=SCOPED_FAKE_KEY, base_url=in_environment.meter_url)
    record_one_ai_call_and_one_tool_event()

    assert request_counts(addresses_without_a_live_default) == [0, 2]


@pytest.mark.parametrize("junk_address", [None, "localhost:9"], ids=["no-address", "junk-address"])
def test_an_address_that_did_not_come_from_code_is_never_kept(
    unconfigured_client, addresses_without_a_live_default, junk_address
):
    _in_code, in_environment = addresses_without_a_live_default
    unconfigured_client.delenv("REVENIUM_METERING_BASE_URL")
    metering.initialize_metering(api_key=malformed_key(), base_url=junk_address)

    unconfigured_client.setenv("REVENIUM_METERING_BASE_URL", in_environment.meter_url)
    metering.initialize_metering(api_key=SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    assert request_counts(addresses_without_a_live_default) == [0, 2]


@pytest.mark.parametrize("malformed_first", [False, True], ids=["no-key", "malformed-key-in-code"])
def test_a_query_dropped_from_the_address_set_in_code_is_warned_about_once(
    unconfigured_client, addresses_without_a_live_default, sdk_log_lines, malformed_first
):
    in_code, _in_environment = addresses_without_a_live_default
    metering.initialize_metering(
        api_key=malformed_key() if malformed_first else None, base_url=f"{in_code.meter_url}?tenant=1"
    )

    if malformed_first:
        metering.initialize_metering(api_key=SCOPED_FAKE_KEY)
    else:
        unconfigured_client.setenv("REVENIUM_METERING_API_KEY", SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    warnings = sum(DROPPED_PART_WARNING in line for line in sdk_log_lines)
    lines_with_the_query = sum("tenant" in line for line in sdk_log_lines)
    assert (warnings, lines_with_the_query) == (1, 0)
    assert request_counts(addresses_without_a_live_default) == [2, 0]


# --- another thread sets an address while a key is being set ----------------------


@pytest.fixture()
def four_addresses(unconfigured_client, addresses_without_a_live_default, more_recording_meters):
    """The address set in code, a newer one set in code, the environment's and the SDK's default."""
    in_code, in_environment = addresses_without_a_live_default
    newer_in_code, default = more_recording_meters
    unconfigured_client.setattr(metering, "DEFAULT_METERING_BASE_URL", default.meter_url)
    return in_code, newer_in_code, in_environment, default


def run_on_another_thread_during_the_next(monkeypatch, step, setup_call):
    """The next time ``metering.<step>`` is called, another thread first runs ``setup_call`` to its end."""
    real_step = getattr(metering, step)

    def step_with_a_setup_call_first(*args):
        monkeypatch.setattr(metering, step, real_step)
        other = threading.Thread(target=setup_call, daemon=True)
        other.start()
        other.join(10)
        assert not other.is_alive(), "the other thread waited for this one"
        return real_step(*args)

    monkeypatch.setattr(metering, step, step_with_a_setup_call_first)


@pytest.mark.parametrize("address_kept_before", [True, False], ids=["address-kept", "nothing-kept"])
def test_a_newer_address_set_in_code_while_a_key_is_being_set_wins(
    unconfigured_client, four_addresses, address_kept_before
):
    in_code, newer_in_code, _in_environment, _default = four_addresses
    if address_kept_before:
        metering.initialize_metering(base_url=in_code.meter_url)
    run_on_another_thread_during_the_next(
        unconfigured_client, "_build_metering_client",
        lambda: metering.initialize_metering(base_url=newer_in_code.meter_url),
    )

    enabled = metering.initialize_metering(api_key=SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    under_the_key = sent_only_under(newer_in_code, SCOPED_FAKE_KEY)
    assert enabled is True
    assert request_counts(four_addresses) == [0, 2, 0, 0]
    assert under_the_key


def test_an_environment_key_picked_up_while_a_key_is_being_set_does_not_lose_the_address_set_in_code(
    unconfigured_client, four_addresses
):
    in_code, _newer_in_code, _in_environment, _default = four_addresses
    metering.initialize_metering(base_url=in_code.meter_url)
    picked_up = []

    def first_ai_call_after_the_environment_key_appears():
        unconfigured_client.setenv("REVENIUM_METERING_API_KEY", f"{SCOPED_FAKE_KEY}_environment")
        picked_up.append(metering.process_client() is not None)

    run_on_another_thread_during_the_next(
        unconfigured_client, "_build_metering_client", first_ai_call_after_the_environment_key_appears
    )

    metering.initialize_metering(api_key=SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    under_the_key_in_code = sent_only_under(in_code, SCOPED_FAKE_KEY)
    assert picked_up == [True]
    assert request_counts(four_addresses) == [2, 0, 0, 0]
    assert under_the_key_in_code


def test_a_newer_address_set_in_code_while_a_malformed_key_is_checked_is_kept(unconfigured_client, four_addresses):
    _in_code, newer_in_code, _in_environment, _default = four_addresses
    run_on_another_thread_during_the_next(
        unconfigured_client, "key_is_usable",
        lambda: metering.initialize_metering(base_url=newer_in_code.meter_url),
    )

    enabled = metering.initialize_metering(api_key=malformed_key())
    metering.initialize_metering(api_key=SCOPED_FAKE_KEY)
    record_one_ai_call_and_one_tool_event()

    assert enabled is False
    assert request_counts(four_addresses) == [0, 2, 0, 0]
