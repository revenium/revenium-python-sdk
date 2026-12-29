"""The metering client must be (re)initializable after import.

The client was a module-level singleton snapshotted from the environment once
at import time: env vars populated later (vault bootstraps, Django settings,
import-order accidents) were silently ignored forever, and there was no
programmatic configuration API at all.
"""
import logging
from collections import OrderedDict
from unittest.mock import MagicMock

import pytest
from leaked_key_parts import FAKE_KEY, SCOPED_FAKE_KEY, leaked_key_parts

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
