"""Unit tests for the examples/agentic_outcomes runtime (common.py)."""
from __future__ import annotations

import importlib
import json
import logging
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from leaked_key_parts import FAKE_KEY, FAKE_KEY_PARTS, leaked_key_parts

from revenium_middleware import ReadableFormatter
from revenium_middleware.agentic_outcomes import AgenticOutcomeClient, AgenticOutcomeSettings

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "agentic_outcomes"


@pytest.fixture
def common(monkeypatch):
    """Import examples/agentic_outcomes/common.py with a stub client wired in."""
    monkeypatch.syspath_prepend(str(EXAMPLES_DIR))
    if "common" in sys.modules:
        importlib.reload(sys.modules["common"])
    module = importlib.import_module("common")
    module.reload_from_env()
    yield module
    sys.modules.pop("common", None)


# ---------------------------------------------------------------------------
# Fix #1: outcomeValue must NOT be truncated to int — fractional cents matter.
# ---------------------------------------------------------------------------
def test_report_outcome_preserves_fractional_value(common, monkeypatch):
    captured = {}

    class FakeClient:
        def report_outcome(self, job_id, payload):
            captured["payload"] = payload

        def emit_completion(self, payload): ...
        def emit_tool_event(self, payload): ...
        def create_job(self, *a, **kw): ...

    monkeypatch.setattr(common, "_client", lambda: FakeClient())
    outcome = common.Outcome("CONVERTED", 42.99, "DEAL-1", "SUCCESS", "won")
    common.report_outcome(
        outcome=outcome, value=42.99, reported_by="ai-pipe",
        agentic_job_id="job-1", metadata={"k": "v"}, timestamp=None, dry_run=False,
    )
    assert captured["payload"]["outcomeValue"] == pytest.approx(42.99)
    assert isinstance(captured["payload"]["outcomeValue"], float)


def test_report_outcome_preserves_sub_dollar_value(common, monkeypatch):
    captured = {}

    class FakeClient:
        def report_outcome(self, job_id, payload):
            captured["payload"] = payload

    monkeypatch.setattr(common, "_client", lambda: FakeClient())
    outcome = common.Outcome("CONVERTED", 0.50, "MICRO-1", "SUCCESS", "won")
    common.report_outcome(
        outcome=outcome, value=0.50, reported_by="ai-pipe",
        agentic_job_id="job-2", metadata=None, timestamp=None, dry_run=False,
    )
    # int(0.50) == 0 would lose this — must be preserved.
    assert captured["payload"]["outcomeValue"] == pytest.approx(0.50)


# ---------------------------------------------------------------------------
# outcomeReason is the prescribed home for a failure explanation — it must reach
# the payload as its own field, and stay absent when there is nothing to explain.
# ---------------------------------------------------------------------------
def test_report_outcome_sends_outcome_reason_as_its_own_field(common, monkeypatch):
    captured = {}

    class FakeClient:
        def report_outcome(self, job_id, payload):
            captured["payload"] = payload

    monkeypatch.setattr(common, "_client", lambda: FakeClient())
    outcome = common.Outcome("UNSUCCESSFUL", 0.0, "FAIL-1", "FAILED", "task_failed")
    common.report_outcome(
        outcome=outcome, value=0.0, reported_by="ai-pipe",
        agentic_job_id="job-fail", metadata=None, timestamp=None, dry_run=False,
        outcome_reason="task_failed",
    )
    assert captured["payload"]["outcomeReason"] == "task_failed"
    assert "metadata" not in captured["payload"]


def test_report_outcome_omits_outcome_reason_when_absent(common, monkeypatch):
    captured = {}

    class FakeClient:
        def report_outcome(self, job_id, payload):
            captured["payload"] = payload

    monkeypatch.setattr(common, "_client", lambda: FakeClient())
    outcome = common.Outcome("CONVERTED", 1.0, "DEAL-1", "SUCCESS", "deal_closed")
    common.report_outcome(
        outcome=outcome, value=1.0, reported_by="ai-pipe",
        agentic_job_id="job-ok", metadata=None, timestamp=None, dry_run=False,
    )
    assert "outcomeReason" not in captured["payload"]


# ---------------------------------------------------------------------------
# Fix #2: spec.build_summary must be invoked by run_example.
# ---------------------------------------------------------------------------
def test_run_example_invokes_spec_build_summary(common, monkeypatch, capsys):
    summary_called = {}

    def custom_summary(count, totals, elapsed):
        summary_called["count"] = count
        summary_called["totals"] = totals
        return ["CUSTOM-MARKER-LINE-XYZ"]

    spec = common.ExampleSpec(
        key="probe", description="probe", subscriber={"email": "x@y.z"},
        organization_name="Org", squad_name="sq", squad_id="sq-id",
        product_name="Prod", agent_base="agent",
        agentic_job_type="probe_agent", trace_type="probe",
        transaction_prefix="probe", reported_by="probe-pipe",
        job_label="Probe job", step_spacing_seconds=0, span_seconds=60,
        llm_steps=(), tool_steps=(),
        pick_outcome=lambda rng, sc, idx: common.Outcome("CONVERTED", 1.0, "ID", "SUCCESS"),
        build_summary=custom_summary,
    )

    class FakeClient:
        def emit_completion(self, p): ...
        def emit_tool_event(self, p): ...
        def report_outcome(self, jid, p): ...
        def create_job(self, *a, **kw): ...

    monkeypatch.setattr(common, "_client", lambda: FakeClient())
    monkeypatch.setattr(sys, "argv", ["probe", "--count", "2", "--dry-run", "--seed", "s"])

    common.run_example(spec)

    out = capsys.readouterr().out
    assert "CUSTOM-MARKER-LINE-XYZ" in out, "spec.build_summary was not invoked by run_example"
    assert summary_called["count"] == 2


# ---------------------------------------------------------------------------
# Fix #3: _run_one_job no longer wraps report_outcome in a redundant try/except.
# (Behavior test: a failure inside report_outcome is captured once in _OUTCOME_FAILURES.)
# ---------------------------------------------------------------------------
def test_outcome_failure_recorded_once(common, monkeypatch):
    common._OUTCOME_FAILURES.clear()

    class FakeClient:
        def report_outcome(self, job_id, payload):
            raise RuntimeError("server exploded")

    monkeypatch.setattr(common, "_client", lambda: FakeClient())
    outcome = common.Outcome("CONVERTED", 1.0, "ID", "SUCCESS", "won")
    common.report_outcome(
        outcome=outcome, value=1.0, reported_by="ai-pipe",
        agentic_job_id="job-fail", metadata=None, timestamp=None, dry_run=False,
    )
    assert len(common._OUTCOME_FAILURES) == 1
    assert common._OUTCOME_FAILURES[0]["job_id"] == "job-fail"


# ---------------------------------------------------------------------------
# --count 0 must be rejected, not cause a ZeroDivisionError in build_summary.
# ---------------------------------------------------------------------------
def test_run_example_rejects_zero_count(common, monkeypatch):
    spec = common.ExampleSpec(
        key="probe", description="probe", subscriber={"email": "x@y.z"},
        organization_name="Org", squad_name="sq", squad_id="sq-id",
        product_name="Prod", agent_base="agent",
        agentic_job_type="probe_agent", trace_type="probe",
        transaction_prefix="probe", reported_by="probe-pipe",
        job_label="Probe job", step_spacing_seconds=0, span_seconds=60,
        llm_steps=(), tool_steps=(),
    )
    monkeypatch.setattr(sys, "argv", ["probe", "--count", "0", "--dry-run"])
    with pytest.raises(SystemExit):
        common.run_example(spec)


# ---------------------------------------------------------------------------
# The coding and support examples: finished coding work is cost avoided, and
# each printed summary must match the payloads the script sends.
# ---------------------------------------------------------------------------
@pytest.fixture
def coding(common):
    """Import the coding example against the same common module the test patches."""
    sys.modules.pop("coding", None)
    module = importlib.import_module("coding")
    assert module.run_example is common.run_example
    yield module
    sys.modules.pop("coding", None)


@pytest.fixture
def example_run(common, monkeypatch, capsys):
    """Dry-run an example script and return its payloads by kind plus the printed text."""
    loaded = []

    def run(name, count, seed=None):
        sys.modules.pop(name, None)
        loaded.append(name)
        module = importlib.import_module(name)
        assert module.run_example is common.run_example

        payloads = []
        monkeypatch.setattr(
            common, "_print_dry_run", lambda url, payload: payloads.append(payload)
        )
        argv = [name, "--count", str(count), "--dry-run"]
        if seed is not None:
            argv += ["--seed", seed]
        monkeypatch.setattr(sys, "argv", argv)

        def _no_client():
            raise AssertionError("a dry run must not use the client")

        monkeypatch.setattr(common, "_client", _no_client)
        common.run_example(module.SPEC)

        return SimpleNamespace(
            module=module,
            outcomes=[p for p in payloads if "executionStatus" in p],
            completions=[p for p in payloads if "totalCost" in p],
            tool_events=[p for p in payloads if "costUsd" in p],
            printed=capsys.readouterr().out,
        )

    yield run
    for name in loaded:
        sys.modules.pop(name, None)


@pytest.fixture
def coding_run(example_run):
    return example_run("coding", 200, "coding-outcomes")


def _printed_dollars(printed, label):
    match = re.search(
        rf"^{re.escape(label)}:\s+\$\s*(-?[\d,]+\.\d{{2}})", printed, re.MULTILINE
    )
    assert match, f"no {label!r} line in the summary"
    return float(match.group(1).replace(",", ""))


def _printed_count(printed, label):
    match = re.search(rf"\b{label}: (\d+)", printed)
    assert match, f"no {label!r} count in the summary"
    return int(match.group(1))


def _assert_summary_matches_payloads(run, type_by_label, other_types):
    assert len(run.outcomes) == 200
    values = {
        outcome_type: [] for outcome_type in (*type_by_label.values(), *other_types)
    }
    for outcome in run.outcomes:
        values[outcome["outcomeType"]].append(outcome["outcomeValue"])

    for label, outcome_type in type_by_label.items():
        assert any(value > 0 for value in values[outcome_type]), outcome_type
        assert _printed_dollars(run.printed, label) == pytest.approx(
            sum(values[outcome_type]), abs=0.01
        ), label

    total_value = sum(outcome["outcomeValue"] for outcome in run.outcomes)
    total_cost = sum(p["totalCost"] for p in run.completions) + sum(
        p["costUsd"] for p in run.tool_events
    )
    assert _printed_dollars(run.printed, "Net value") == pytest.approx(
        total_value - total_cost, abs=0.01
    ), "Net value"

    for outcome_type, recorded in values.items():
        assert _printed_count(run.printed, outcome_type) == len(recorded)


def test_coding_example_reports_finished_work_as_deflected(coding_run):
    jobs = [
        (outcome, json.loads(outcome["metadata"])) for outcome in coding_run.outcomes
    ]
    finished = [
        outcome
        for outcome, metadata in jobs
        if metadata["outcome_reason"] == "task_completed_autonomously"
    ]
    assert finished
    assert {outcome["outcomeType"] for outcome in finished} == {"DEFLECTED"}
    assert "CONVERTED" not in {
        outcome["outcomeType"] for outcome in coding_run.outcomes
    }

    for outcome, metadata in jobs:
        is_finished = metadata["outcome_reason"] == "task_completed_autonomously"
        is_escalated = outcome["outcomeType"] == "ESCALATED"
        assert metadata["deflected_cost_usd"] == (
            outcome["outcomeValue"] if is_finished else 0
        )
        assert metadata["escalated_value_usd"] == (
            outcome["outcomeValue"] if is_escalated else 0
        )


def test_coding_example_summary_matches_what_it_sent(coding_run):
    _assert_summary_matches_payloads(
        coding_run,
        {"Total deflected": "DEFLECTED", "Total escalated": "ESCALATED"},
        other_types=("CUSTOM", "UNSUCCESSFUL"),
    )


def test_coding_example_summary_adds_up(coding):
    totals = {
        "ai": 1.25, "tool": 10.50,
        "DEFLECTED": 5.0, "ESCALATED": 2.0, "CUSTOM": 1.0, "UNSUCCESSFUL": 2.0,
        "deflected_cost_usd": 1000.10, "escalated_value_usd": 200.05,
    }
    lines = [" ".join(line.split()) for line in coding.build_summary(10, totals, 0.0)]

    assert "Jobs: 10 DEFLECTED: 5 ESCALATED: 2 CUSTOM: 1 UNSUCCESSFUL: 2" in lines
    # 5 of 10 jobs
    assert "Deflection rate: 50.0%" in lines
    # 1.25 + 10.50
    assert "Total agent cost: $ 11.75 (AI $1.25 + tools $10.50)" in lines
    # 1,000.10 + 200.05 - 11.75
    assert any(line.startswith("Net value: $ 1,188.40") for line in lines)


def test_support_example_summary_matches_what_it_sent(example_run):
    _assert_summary_matches_payloads(
        example_run("support", 200, "support-outcomes"),
        {
            "Total deflected": "DEFLECTED",
            "Total escalated": "ESCALATED",
            "Total upsell": "CONVERTED",
        },
        other_types=("UNSUCCESSFUL",),
    )


def test_support_example_records_each_value_under_its_own_outcome(example_run):
    run = example_run("support", 200, "support-outcomes")
    key_by_type = {
        "DEFLECTED": "deflected_human_cost_usd",
        "ESCALATED": "escalated_value_usd",
        "CONVERTED": "upsell_value_usd",
    }
    assert set(key_by_type) <= {outcome["outcomeType"] for outcome in run.outcomes}

    for outcome in run.outcomes:
        metadata = json.loads(outcome["metadata"])
        for outcome_type, key in key_by_type.items():
            is_own = outcome["outcomeType"] == outcome_type
            assert metadata[key] == (outcome["outcomeValue"] if is_own else 0), key
        for outcome_type, reasons in run.module.OUTCOME_REASONS.items():
            assert (metadata["outcome_reason"] in reasons) == (
                outcome["outcomeType"] == outcome_type
            ), metadata["outcome_reason"]
        if outcome["outcomeType"] == "ESCALATED":
            assert outcome["executionStatus"] == "SUCCESS"


def test_support_example_summary_adds_up(example_run):
    support = example_run("support", 1).module
    totals = {
        "ai": 1.25, "tool": 10.50,
        "DEFLECTED": 5.0, "ESCALATED": 2.0, "CONVERTED": 1.0, "UNSUCCESSFUL": 2.0,
        "deflected_human_cost_usd": 1000.10, "escalated_value_usd": 200.05, "upsell_value_usd": 30.20,
    }
    lines = [" ".join(line.split()) for line in support.build_summary(10, totals, 0.0)]

    assert "Tickets: 10 DEFLECTED: 5 ESCALATED: 2 CONVERTED: 1 UNSUCCESSFUL: 2" in lines
    # 5 of 10 tickets
    assert "Deflection rate: 50.0%" in lines
    # 1.25 + 10.50
    assert "Total agent cost: $ 11.75 (AI $1.25 + tools $10.50)" in lines
    assert "Total escalated: $ 200.05 (partial value delivered before human takeover)" in lines
    # 1,000.10 + 200.05 + 30.20 - 11.75
    assert any(line.startswith("Net value: $ 1,218.60") for line in lines)


# ---------------------------------------------------------------------------
# All three examples: a missed goal is a successful run with an unsuccessful
# outcome, and only a run that broke is FAILED.
# ---------------------------------------------------------------------------
def _outcome_reason(outcome):
    return json.loads(outcome["metadata"])["outcome_reason"]


@pytest.mark.parametrize(
    "name, missed_reasons",
    [
        ("sales", ("deal_unsuccessful", "deal_lost")),
        ("coding", ("task_unsuccessful",)),
        ("support", ("ticket_abandoned",)),
    ],
)
def test_examples_report_a_missed_goal_as_a_successful_run(
    example_run, name, missed_reasons
):
    outcomes = example_run(name, 200, "missed-goals").outcomes

    for reason in missed_reasons:
        missed = [o for o in outcomes if _outcome_reason(o) == reason]
        assert missed, f"no {reason} outcome"
        sent = {
            (o["executionStatus"], o.get("outcomeType"), o.get("outcomeReason"))
            for o in missed
        }
        assert sent == {("SUCCESS", "UNSUCCESSFUL", None)}, reason


@pytest.mark.parametrize(
    "name, count, broken_count, clean_count, broken_reason",
    [
        ("sales", 18, 3, 3, "enrichment_api_timeout"),
        ("coding", 28, 1, 2, "agent_runtime_error"),
        ("support", 28, 1, 2, "helpdesk_api_error"),
    ],
)
def test_examples_show_broken_runs_in_the_demo_load(
    example_run, name, count, broken_count, clean_count, broken_reason
):
    # The counts load-demo.sh runs, with no seed.
    outcomes = example_run(name, count).outcomes

    broken = [o for o in outcomes if o["executionStatus"] == "FAILED"]
    clean = [
        o
        for o in outcomes
        if o["executionStatus"] == "SUCCESS" and o.get("outcomeType") == "UNSUCCESSFUL"
    ]
    assert (len(broken), len(clean)) == (broken_count, clean_count)
    for outcome in broken:
        assert outcome.get("outcomeType") == "UNSUCCESSFUL"
        assert outcome.get("outcomeReason") == broken_reason


@pytest.mark.parametrize("name", ["sales", "coding", "support"])
def test_examples_send_no_value_without_an_outcome_type(example_run, name):
    outcomes = example_run(name, 100).outcomes

    assert len(outcomes) == 100
    untyped = [o for o in outcomes if "outcomeValue" in o and "outcomeType" not in o]
    assert not untyped, f"{len(untyped)} outcomes send a value without a type"


def test_sales_example_leaves_a_broken_run_open(example_run):
    outcomes = example_run("sales", 18).outcomes

    def stages(status, outcome_type):
        return [
            json.loads(o["metadata"])["opportunity_stage"]
            for o in outcomes
            if o["executionStatus"] == status and o.get("outcomeType") == outcome_type
        ]

    assert stages("FAILED", "UNSUCCESSFUL") == ["open"] * 3
    assert stages("SUCCESS", "UNSUCCESSFUL") == ["closed_lost"] * 3
    assert stages("SUCCESS", "CONVERTED") == ["closed_won"] * 12


# ---------------------------------------------------------------------------
# Sanity check: example scripts import without error.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["sales", "coding", "support"])
def test_example_script_imports(monkeypatch, name):
    monkeypatch.syspath_prepend(str(EXAMPLES_DIR))
    sys.modules.pop(name, None)
    sys.modules.pop("common", None)
    module = importlib.import_module(name)
    assert hasattr(module, "SPEC")
    sys.modules.pop(name, None)
    sys.modules.pop("common", None)


# ---------------------------------------------------------------------------
# People's time must reach ROI as Human, so its tool is registered as HUMAN before
# the first charge. An unknown tool is otherwise created as CUSTOM by that charge.
# ---------------------------------------------------------------------------
SCENARIO_NAMES = ("sales", "coding", "support")
TOOLS_PATH = "/profitstream/v2/api/tools"
HUMAN_TOOL_PATH = f"{TOOLS_PATH}/by-tool-id/human_escalation"
TEAMS_PATH = "/profitstream/v2/api/teams"
WRITE_KEY = "rev_sk_TENANT_write"


@pytest.fixture
def run_script(common, monkeypatch):
    """Run an example script against a fake Revenium API and record, in order, what it sends.

    ``answers`` maps (method, path) to a response, or to an exception to raise. Any other
    request gets an empty 200.
    A charge is recorded as ("CHARGE", tool id), a request as the httpx.Request itself.
    """
    for name in ("REVENIUM_API_KEY", "REVENIUM_METERING_API_KEY"):
        monkeypatch.setenv(name, "rev_sk_TENANT_usage")
    monkeypatch.setenv("REVENIUM_WRITE_API_KEY", WRITE_KEY)
    monkeypatch.setenv("REVENIUM_TEAM_ID", "team-1")
    monkeypatch.setattr("revenium_middleware._core.outcomes.time.sleep", lambda seconds: None)
    for name in SCENARIO_NAMES:
        sys.modules.pop(name, None)
    sent = []

    def run(name, *flags, answers=None):
        def handler(request):
            sent.append(request)
            answer = (answers or {}).get((request.method, request.url.path), httpx.Response(200, json={}))
            if isinstance(answer, Exception):
                raise answer
            return answer

        def fake_client():
            client = AgenticOutcomeClient(
                AgenticOutcomeSettings(**common._CLIENT_SETTINGS),
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            )
            client.emit_completion = lambda payload: sent.append(("CHARGE", payload["model"]))
            client.emit_tool_event = lambda payload: sent.append(("CHARGE", payload["toolId"]))
            return client

        monkeypatch.setattr(common, "_client", fake_client)
        monkeypatch.setattr(sys, "argv", [name, "--count", "20", "--seed", "s", *flags])
        common.run_example(importlib.import_module(name).SPEC)

    run.sent = sent
    yield run
    for name in SCENARIO_NAMES:
        sys.modules.pop(name, None)


def _error_line(printed):
    return next((line for line in printed.splitlines() if line.startswith("ERROR: ")), "")


def _tool_registry_requests(sent):
    return [item for item in sent if isinstance(item, httpx.Request) and item.url.path.startswith(TOOLS_PATH)]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_example_registers_people_time_as_human_before_any_charge(run_script, name):
    run_script(name, answers={("POST", TOOLS_PATH): httpx.Response(201, json={})})

    assert ("CHARGE", "human_escalation") in run_script.sent
    registrations = _tool_registry_requests(run_script.sent)
    assert len(registrations) == 1
    registration = registrations[0]
    assert run_script.sent[0] is registration
    assert (registration.method, registration.url.path) == ("POST", TOOLS_PATH)
    assert registration.headers["x-api-key"] == WRITE_KEY
    assert json.loads(registration.content) == {
        "teamId": "team-1", "toolId": "human_escalation", "name": "human_escalation",
        "toolType": "HUMAN", "enabled": True,
    }


@pytest.mark.parametrize("registered_type, warned", [("CUSTOM", True), ("HUMAN", False)])
def test_example_leaves_an_existing_tool_unchanged_and_warns_when_it_is_not_human(
    run_script, capsys, registered_type, warned
):
    run_script("sales", answers={
        ("POST", TOOLS_PATH): httpx.Response(409, json={"error": "exists"}),
        ("GET", HUMAN_TOOL_PATH): httpx.Response(200, json={"toolType": registered_type}),
    })

    lookups = _tool_registry_requests(run_script.sent)
    assert [(r.method, r.url.path) for r in lookups] == [("POST", TOOLS_PATH), ("GET", HUMAN_TOOL_PATH)]
    assert lookups[1].url.params["teamId"] == "team-1"
    after_summary = capsys.readouterr().out.split("Runtime:")[1]
    assert ("already has the tool 'human_escalation' as CUSTOM" in after_summary) is warned


@pytest.mark.parametrize("team_id, answers, reason", [
    ("team-1", {("POST", TOOLS_PATH): httpx.Response(503)}, "HTTP 503"),
    ("team-1", {("POST", TOOLS_PATH): httpx.Response(403)}, "HTTP 403"),
    ("team-1", {("POST", TOOLS_PATH): httpx.LocalProtocolError(f"Illegal header value b'{WRITE_KEY}'")},
     "LocalProtocolError"),
    ("", {("GET", TEAMS_PATH): httpx.Response(200, json={})}, "REVENIUM_TEAM_ID"),
    ("", {("GET", TEAMS_PATH): httpx.Response(503)}, "could not be looked up"),
    ("", {("GET", TEAMS_PATH): httpx.Response(403)}, "could not be looked up"),
], ids=["api-unavailable", "key-refused", "key-malformed", "no-team",
        "team-lookup-unavailable", "team-lookup-refused"])
def test_example_stops_before_any_charge_when_people_time_cannot_be_registered(
    run_script, monkeypatch, capsys, team_id, answers, reason
):
    monkeypatch.setenv("REVENIUM_TEAM_ID", team_id)

    with pytest.raises(SystemExit) as stopped:
        run_script("sales", answers=answers)

    refusal = _error_line(capsys.readouterr().out)
    says_nothing_was_sent = refusal.startswith("ERROR: Nothing was sent.")
    names_the_reason = reason in refusal
    quotes_the_key = WRITE_KEY in refusal
    assert (stopped.value.code, says_nothing_was_sent, names_the_reason, quotes_the_key) == (1, True, True, False)
    assert [item for item in run_script.sent if not isinstance(item, httpx.Request)] == []


def test_example_stops_before_any_charge_when_the_key_is_not_ascii(run_script, monkeypatch, capsys):
    monkeypatch.setenv("REVENIUM_WRITE_API_KEY", f"{FAKE_KEY}_accent\u00e9")

    with pytest.raises(SystemExit):
        run_script("sales")

    text = _error_line(capsys.readouterr().out)
    says_nothing_was_sent = text.startswith("ERROR: Nothing was sent.")
    assert says_nothing_was_sent
    assert [item for item in run_script.sent if not isinstance(item, httpx.Request)] == []
    leaked = leaked_key_parts(text, {**FAKE_KEY_PARTS, "escaped letter": "\\xe9"})
    assert leaked == []


def test_example_dry_run_prints_the_registration_and_sends_nothing(run_script, capsys):
    run_script("sales", "--dry-run")

    assert run_script.sent == []
    before_first_job = capsys.readouterr().out.split("traceId=")[0]
    assert '"toolType": "HUMAN"' in before_first_job


# ---------------------------------------------------------------------------
# load-demo.sh: its last line and exit status must tell a failed run from a good
# one, and no SDK log text may reach the terminal, because it can quote the key.
# The SDK logs to stderr and the scripts print to stdout, so the stubs do too.
# ---------------------------------------------------------------------------
NOWHERE = "http://127.0.0.1:9"
EXITS_CLEANLY = "exit 0"
EXITS_WITH_AN_ERROR = "exit 1"
HANGS = "exec /bin/sleep 60"
KILLED_FROM_OUTSIDE = "kill -9 $$"
# The loader's sleep stub takes 0.01 seconds, so this outlasts its default 10-second grace many times over.
SHUTDOWN_OUTLASTING_THE_DEFAULT_GRACE = "/bin/sleep 2"

PYTHON_STUB = """#!/bin/sh
[ "$1" = "-c" ] && exit 0
here="$(dirname "$0")/../.."
echo "$1" >> "$here/started"
[ -f "$here/$1.out" ] && cat "$here/$1.out"
[ -f "$here/$1.err" ] && cat "$here/$1.err" >&2
[ -f "$here/$1.then" ] && . "$here/$1.then"
exit 0
"""


def _write_executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def loader(tmp_path):
    """Run a copy of load-demo.sh whose Python and sleep are shell stubs.

    ``scripts`` maps an example name to (printed text, how the script ends), and ``logged``
    maps one to its text on stderr. ``real_python`` runs the real example scripts instead.
    Returns the exit status and the merged stdout and stderr.
    """
    shutil.copy(EXAMPLES_DIR / "load-demo.sh", tmp_path)
    _write_executable(tmp_path / ".venv" / "bin" / "python", PYTHON_STUB)
    _write_executable(tmp_path / "stubs" / "sleep", "#!/bin/sh\nexec /bin/sleep 0.01\n")

    def run(*arguments, scripts=None, logged=None, real_python=False, **environment):
        if real_python:
            for script in EXAMPLES_DIR.glob("*.py"):
                shutil.copy(script, tmp_path)
            _write_executable(tmp_path / ".venv" / "bin" / "python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        for name, (printed, ending) in (scripts or {}).items():
            (tmp_path / f"{name}.py.out").write_text(printed)
            (tmp_path / f"{name}.py.then").write_text(f"{ending}\n")
        for name, text in (logged or {}).items():
            (tmp_path / f"{name}.py.err").write_text(text)
        finished = subprocess.run(
            ["bash", str(tmp_path / "load-demo.sh"), *arguments],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
            env={"PATH": f"{tmp_path / 'stubs'}:/usr/bin:/bin", "REVENIUM_API_KEY": FAKE_KEY,
                 "REVENIUM_API_BASE_URL": NOWHERE, "REVENIUM_TEAM_ID": "team-1", **environment},
        )
        return finished.returncode, finished.stdout

    def started():
        record = tmp_path / "started"
        return record.read_text().split() if record.exists() else []

    run.started = started
    return run


REGISTERS = {("POST", TOOLS_PATH): httpx.Response(201, json={})}


@pytest.fixture
def complete_run_text(run_script, capsys):
    run_script("sales", answers=REGISTERS)
    return capsys.readouterr().out


def _refused_run(run_script, common, capsys):
    with pytest.raises(SystemExit):
        run_script("sales", answers={("POST", TOOLS_PATH): httpx.Response(503)})
    return capsys.readouterr().out, EXITS_WITH_AN_ERROR


def _run_hung_before_its_summary(run_script, common, capsys):
    run_script("sales", answers=REGISTERS)
    return capsys.readouterr().out.split("Runtime:")[0], HANGS


def _run_with_a_failed_outcome(run_script, common, capsys):
    common._OUTCOME_FAILURES.append({"job_id": "job-1", "error": "refused"})
    with pytest.raises(SystemExit):
        run_script("sales", answers=REGISTERS)
    common._OUTCOME_FAILURES.clear()
    return capsys.readouterr().out, HANGS


@pytest.mark.parametrize(
    "failed_sales_run",
    [_refused_run, _run_hung_before_its_summary, _run_with_a_failed_outcome],
    ids=["exits-with-an-error", "hangs-before-the-summary", "hangs-after-a-failed-outcome"],
)
def test_loader_reports_a_failed_script_and_exits_non_zero(
    loader, run_script, common, capsys, failed_sales_run
):
    status, output = loader(scripts={"sales": failed_sales_run(run_script, common, capsys)})

    names_sales_last = output.splitlines()[-1].startswith("FAILED: sales")
    printed_done = "DONE" in output
    assert (status, names_sales_last, printed_done) == (1, True, False)
    assert loader.started() == ["sales.py", "coding.py", "support.py"]


def test_loader_refuses_an_unknown_example_before_it_starts_any_script(loader):
    status, output = loader("sales", "misspelled")

    last_line_is_the_refusal = output.splitlines()[-1] == "FAILED: unknown example name."
    printed_done = "DONE" in output
    printed_the_typed_name = "misspelled" in output
    assert (status, last_line_is_the_refusal, printed_done, printed_the_typed_name) == (1, True, False, False)
    assert loader.started() == []


@pytest.mark.parametrize("sales_ending", [EXITS_CLEANLY, HANGS], ids=["ends-by-itself", "hangs-when-complete"])
def test_loader_prints_done_when_every_script_finished(loader, complete_run_text, sales_ending):
    status, output = loader(scripts={"sales": (complete_run_text, sales_ending)})

    printed_done = "DONE." in output
    printed_failed = "FAILED" in output
    assert (status, printed_done, printed_failed) == (0, True, False)


def _sdk_line(level, message):
    record = logging.LogRecord("revenium_middleware", level, __file__, 0, message, None, None)
    return ReadableFormatter().format(record)


@pytest.fixture
def made_up_key():
    """A key-shaped string built for this run, with the parts of it that a text can give away."""
    parts = {"tenant part": uuid.uuid4().hex, "secret part": uuid.uuid4().hex}
    return SimpleNamespace(text="_".join(["rev", "sk", *parts.values()]), parts=parts)


def _multi_line_message(key):
    """A message quoting ``key`` on lines that each start like a line the loader shows."""
    starts = ("WARNING:", "ERROR:", "Jobs:", "Tickets:", "Runtime:", "Emitted", "  - Job", "sales.py: error:")
    return "\n".join(["Illegal header value", *(f"{start} {key}" for start in starts), key])


def test_loader_counts_sdk_warnings_and_never_prints_them(loader, complete_run_text):
    team_warning = _sdk_line(logging.WARNING, f"Failed to resolve team ID: Illegal header value b'{FAKE_KEY}'")
    send_error = _sdk_line(logging.ERROR, f"Metering failed with ERROR: {FAKE_KEY}")

    _, output = loader(
        "sales", scripts={"sales": (complete_run_text, EXITS_CLEANLY)}, logged={"sales": f"{team_warning}\n{send_error}"}
    )

    says_how_many = "the SDK logged 2 warning(s) or error(s)" in output
    leaked = leaked_key_parts(output)
    assert says_how_many
    assert leaked == []


@pytest.mark.parametrize("ending", [EXITS_CLEANLY, EXITS_WITH_AN_ERROR], ids=["finished", "failed"])
@pytest.mark.parametrize("as_logged", [
    lambda message: _sdk_line(logging.WARNING, message),
    lambda message: f"Traceback (most recent call last):\nhttpx.LocalProtocolError: {message}",
], ids=["sdk-warning", "traceback"])
def test_loader_prints_no_line_of_a_multi_line_message(loader, complete_run_text, made_up_key, as_logged, ending):
    _, output = loader(
        "sales", scripts={"sales": (complete_run_text, ending)},
        logged={"sales": f"{as_logged(_multi_line_message(made_up_key.text))}\n"},
    )

    shows_the_summary = "Jobs: 20" in output
    leaked = leaked_key_parts(output, made_up_key.parts)
    assert shows_the_summary
    assert leaked == []


@pytest.mark.parametrize("make_error", [
    lambda message: httpx.LocalProtocolError(message),
    lambda message: RuntimeError(message),
    lambda message: json.JSONDecodeError(message, "", 0),
], ids=["transport-error", "runtime-error", "value-error-subclass"])
def test_a_failed_outcome_is_explained_without_the_error_text(run_script, capsys, monkeypatch, made_up_key, make_error):
    def refuse(self, job_id, payload):
        raise make_error(_multi_line_message(made_up_key.text))

    monkeypatch.setattr(AgenticOutcomeClient, "report_outcome", refuse)
    with pytest.raises(SystemExit):
        run_script("sales", answers=REGISTERS)

    printed = capsys.readouterr().out
    names_the_error = type(make_error("")).__name__ in printed
    leaked = leaked_key_parts(printed, made_up_key.parts)
    assert names_the_error
    assert leaked == []


def test_a_tool_type_that_is_not_one_word_is_not_printed(run_script, capsys, made_up_key):
    run_script("sales", answers={
        ("POST", TOOLS_PATH): httpx.Response(409, json={}),
        ("GET", HUMAN_TOOL_PATH): httpx.Response(200, json={"toolType": _multi_line_message(made_up_key.text)}),
    })

    printed = capsys.readouterr().out
    warned = "as an unknown type" in printed
    leaked = leaked_key_parts(printed, made_up_key.parts)
    assert warned
    assert leaked == []


def _warnings_on_the_last_line(output):
    found = re.search(r"SDK warnings and errors: (\d+)\.", output.splitlines()[-1])
    return found and int(found.group(1))


@pytest.mark.parametrize("ending, starts_with", [(EXITS_CLEANLY, "DONE."), (EXITS_WITH_AN_ERROR, "FAILED: sales")])
def test_loader_puts_the_warning_count_of_every_example_on_its_last_line(
    loader, complete_run_text, ending, starts_with
):
    warning = _sdk_line(logging.WARNING, "3 metering event(s) still queued") + "\n"

    _, output = loader(
        "sales", "coding", scripts={"sales": (complete_run_text, ending)}, logged={"sales": warning * 2, "coding": warning}
    )

    is_the_status = output.splitlines()[-1].startswith(starts_with)
    assert (is_the_status, _warnings_on_the_last_line(output)) == (True, 3)


@pytest.mark.parametrize("budget", ["600", "600.5", "6e2"])
def test_loader_waits_for_the_last_warning_of_a_shutdown_given_more_time(loader, complete_run_text, budget):
    warning = _sdk_line(logging.WARNING, "3 metering event(s) still queued")
    ending = f"{SHUTDOWN_OUTLASTING_THE_DEFAULT_GRACE}\necho '{warning}' >&2\nexit 0"

    status, output = loader(
        "sales", scripts={"sales": (complete_run_text, ending)}, REVENIUM_SHUTDOWN_TIMEOUT_SECONDS=budget
    )

    assert (status, _warnings_on_the_last_line(output)) == (0, 1)


@pytest.mark.parametrize("budget", ["", "abc", "-1", "0"])
def test_loader_still_stops_a_hung_shutdown_when_the_budget_is_small_or_unreadable(loader, complete_run_text, budget):
    status, output = loader(
        "sales", scripts={"sales": (complete_run_text, HANGS)}, REVENIUM_SHUTDOWN_TIMEOUT_SECONDS=budget
    )

    last_line = output.splitlines()[-1]
    says_the_count_may_be_short = "Stopped while shutting down: sales" in last_line
    assert (status, last_line.startswith("DONE."), says_the_count_may_be_short) == (0, True, True)


def _crashes_inside_the_run(run_script, common, capsys, monkeypatch, key):
    def crash(**step):
        raise KeyError(_multi_line_message(key))

    monkeypatch.setattr(common, "send_completion", crash)
    with pytest.raises(KeyError):
        run_script("sales", answers=REGISTERS)
    return capsys.readouterr().out, EXITS_WITH_AN_ERROR


def _refused_by_the_api(run_script, common, capsys, monkeypatch, key):
    return _refused_run(run_script, common, capsys)


def _outcome_refused(run_script, common, capsys, monkeypatch, key):
    return _run_with_a_failed_outcome(run_script, common, capsys)[0], EXITS_WITH_AN_ERROR


def _hangs_before_its_summary(run_script, common, capsys, monkeypatch, key):
    return _run_hung_before_its_summary(run_script, common, capsys)


def _ends_saying_nothing(run_script, common, capsys, monkeypatch, key):
    return "", "exit 7"


def _killed_before_its_summary(run_script, common, capsys, monkeypatch, key):
    return "", KILLED_FROM_OUTSIDE


@pytest.mark.parametrize("failed_run, cause", [
    (_crashes_inside_the_run, "KeyError"),
    (_refused_by_the_api, "HTTP 503"),
    (_outcome_refused, "1 outcome(s) could not be reported"),
    (_hangs_before_its_summary, "took too long"),
    (_ends_saying_nothing, "exit status 7"),
    (_killed_before_its_summary, "signal 9"),
], ids=["crash", "refused-by-the-api", "outcome-refused", "took-too-long", "silent-exit", "killed"])
def test_loader_names_the_cause_of_a_failure_without_the_key(
    loader, run_script, common, capsys, monkeypatch, made_up_key, failed_run, cause
):
    printed, ending = failed_run(run_script, common, capsys, monkeypatch, made_up_key.text)

    status, output = loader(
        "sales", scripts={"sales": (printed, ending)}, logged={"sales": _multi_line_message(made_up_key.text)}
    )

    last_line = output.splitlines()[-1]
    names_the_cause = last_line.startswith("FAILED: sales (") and cause in last_line
    leaked = leaked_key_parts(output, made_up_key.parts)
    assert (status, names_the_cause) == (1, True)
    assert leaked == []


@pytest.mark.parametrize("setting, cause", [
    ({"COUNT": "0"}, "COUNT must be a whole number"),
    ({"COUNT": "abc"}, "COUNT must be a whole number"),
    ({"accented": "key"}, "Nothing was sent"),
], ids=["count-zero", "count-not-a-number", "malformed-key"])
def test_loader_names_the_cause_when_the_real_script_refuses_to_start(loader, made_up_key, setting, cause):
    if "accented" in setting:
        setting = {"REVENIUM_API_KEY": f"{made_up_key.text}\u00e9"}

    status, output = loader("sales", real_python=True, **setting)

    last_line = output.splitlines()[-1]
    names_the_cause = last_line.startswith("FAILED: sales (") and cause in last_line
    leaked = leaked_key_parts(output, made_up_key.parts)
    assert (status, names_the_cause) == (1, True)
    assert leaked == []


def test_loader_lists_the_jobs_whose_outcome_failed(loader, run_script, common, capsys):
    printed, _ = _run_with_a_failed_outcome(run_script, common, capsys)

    _, output = loader("sales", scripts={"sales": (printed, EXITS_WITH_AN_ERROR)})

    lists_the_job = "- Job job-1: refused" in output
    assert lists_the_job


def test_loader_reports_a_run_killed_from_outside_during_its_shutdown(loader, complete_run_text):
    status, output = loader("sales", scripts={"sales": (complete_run_text, KILLED_FROM_OUTSIDE)})

    last_line = output.splitlines()[-1]
    says_not_finished = last_line.startswith("FAILED: sales (") and "before it finished" in last_line
    printed_done = "DONE" in output
    assert (status, says_not_finished, printed_done) == (1, True, False)


@pytest.mark.parametrize("line", ["Run finished. Not quite", "Not yet: Run finished.", "Run finished?"])
def test_loader_takes_only_the_exact_finished_line_as_a_finished_run(loader, complete_run_text, line):
    printed = complete_run_text.replace("Run finished.", line)

    status, output = loader("sales", scripts={"sales": (printed, HANGS)})

    printed_failed = output.splitlines()[-1].startswith("FAILED: sales")
    assert (status, printed_failed) == (1, True)
