"""A breached cap scoped to one job type blocks only calls of that job type (BACK-6909).

From API 2.29.0 a cost control can carry ``JOB_TYPE`` filter rows, which the
server's matcher (``EnforcementFilterMatcher``) judges against the call's
``agenticJobType``: ignoring letter case, with a call that carries no job type
inside an ``IS_NOT`` row only. The SDK did not know the dimension, so it kept
such a cap applying to every call, and a breached cap on one job type refused
the team's calls of every job type.

The job type is read the way the metering record reads it
(``extract_agentic_job_fields``): ``usage_metadata`` (``agentic_job_type``,
then ``agenticJobType``), then the job context, then
``REVENIUM_AGENTIC_JOB_TYPE``.
"""
import pytest

from revenium_middleware._core import enforcement
from revenium_middleware._core.context import _agentic_job_context, set_agentic_job_fields
from revenium_middleware._core.exceptions import BudgetExceededError

RULE_ID = 6909
JOB_TYPE_ENV = "REVENIUM_AGENTIC_JOB_TYPE"
NIGHTLY = "nightly-report"


def job_type_row(operator="IS", value=NIGHTLY, values=None):
    row = {"dimension": "JOB_TYPE", "operator": operator, "value": value}
    if values is not None:
        row["values"] = values
    return row


def breached_rule(*filters, **overrides):
    rule = {
        "ruleId": RULE_ID,
        "name": "Nightly report cap",
        "metricType": "TOTAL_COST",
        "threshold": 1.0,
        "currentValue": 2.5,
        "windowEnd": "2999-01-01T00:00:00Z",
        "action": "BLOCK",
        "breached": True,
        "shadowMode": False,
        "filters": list(filters),
    }
    rule.update(overrides)
    return rule


def blocked(metadata=None):
    try:
        enforcement.check_enforcement(metadata, model="gpt-4o-mini", provider="OPENAI")
    except BudgetExceededError as error:
        assert error.rule_id == RULE_ID
        return True
    return False


@pytest.fixture
def cap(department_cache, monkeypatch):
    """One rule as the whole cache, with no job type set outside the call."""
    monkeypatch.delenv(JOB_TYPE_ENV, raising=False)
    token = _agentic_job_context.set(None)

    def install(rule):
        department_cache([rule])

    yield install
    _agentic_job_context.reset(token)


def test_a_job_type_cap_blocks_its_job_type_and_lets_another_through(cap):
    cap(breached_rule(job_type_row()))

    assert blocked({"agentic_job_type": NIGHTLY})
    assert not blocked({"agentic_job_type": "chat"})


def test_the_camel_case_key_is_read_like_the_metering_record_reads_it(cap):
    cap(breached_rule(job_type_row()))

    assert blocked({"agenticJobType": NIGHTLY})
    assert not blocked({"agenticJobType": "chat"})


def test_the_environment_job_type_is_judged_when_the_call_sends_none(cap, monkeypatch):
    cap(breached_rule(job_type_row()))

    monkeypatch.setenv(JOB_TYPE_ENV, NIGHTLY)
    assert blocked({})
    assert blocked(None)

    monkeypatch.setenv(JOB_TYPE_ENV, "chat")
    assert not blocked({})


def test_the_calls_own_job_type_wins_over_the_environment(cap, monkeypatch):
    monkeypatch.setenv(JOB_TYPE_ENV, NIGHTLY)
    cap(breached_rule(job_type_row()))

    assert not blocked({"agentic_job_type": "chat"})


def test_the_job_context_type_is_judged_when_the_call_sends_none(cap):
    cap(breached_rule(job_type_row()))

    token = set_agentic_job_fields(job_id="job-1", type=NIGHTLY)
    try:
        assert blocked({})
    finally:
        _agentic_job_context.reset(token)
    assert not blocked({})


def test_a_call_without_a_job_type_is_outside_an_is_row_and_inside_an_is_not_row(cap):
    cap(breached_rule(job_type_row("IS")))
    assert not blocked({})
    assert not blocked({"agentic_job_type": ""})

    cap(breached_rule(job_type_row("IS_NOT")))
    assert blocked({})
    assert not blocked({"agentic_job_type": NIGHTLY})
    assert blocked({"agentic_job_type": "chat"})


@pytest.mark.parametrize("sent", ["Nightly-Report", "NIGHTLY-REPORT"])
def test_a_job_type_is_compared_ignoring_letter_case_as_the_server_compares_it(cap, sent):
    cap(breached_rule(job_type_row("IS")))
    assert blocked({"agentic_job_type": sent})

    cap(breached_rule(job_type_row("IS_NOT")))
    assert not blocked({"agentic_job_type": sent})


@pytest.mark.parametrize("operator, value, inside, outside", [
    ("CONTAINS", "Report", "weekly-report", "chat"),
    ("STARTS_WITH", "nightly", "Nightly-export", "weekly-report"),
    ("ENDS_WITH", "-REPORT", NIGHTLY, "report-builder"),
])
def test_substring_operators_judge_the_job_type(cap, operator, value, inside, outside):
    cap(breached_rule(job_type_row(operator, value)))

    assert blocked({"agentic_job_type": inside})
    assert not blocked({"agentic_job_type": outside})


def test_an_in_row_reads_its_values(cap):
    cap(breached_rule(job_type_row("IN", f"{NIGHTLY},backfill", [NIGHTLY, "backfill"])))

    assert blocked({"agentic_job_type": "backfill"})
    assert not blocked({"agentic_job_type": "chat"})


def test_a_job_type_that_is_not_text_keeps_the_cap_applying(cap):
    cap(breached_rule(job_type_row()))

    assert blocked({"agentic_job_type": 7})


def test_a_job_type_row_is_combined_with_the_other_rows(cap):
    cap(breached_rule(job_type_row(), {"dimension": "AGENT", "operator": "IS", "value": "reporter"}))

    assert blocked({"agentic_job_type": NIGHTLY, "agent": "reporter"})
    assert not blocked({"agentic_job_type": NIGHTLY, "agent": "chatbot"})
    assert not blocked({"agentic_job_type": "chat", "agent": "reporter"})


def test_a_job_type_warn_only_cap_lets_every_call_through(cap):
    cap(breached_rule(job_type_row(), action="WARN_ONLY"))

    assert not blocked({"agentic_job_type": NIGHTLY})
    assert not blocked({"agentic_job_type": "chat"})


def test_a_locked_job_type_cap_blocks_only_its_job_type(department_cache, monkeypatch):
    """A Member's locked rule keeps its JOB_TYPE row and is judged on it as well."""
    monkeypatch.delenv(JOB_TYPE_ENV, raising=False)
    department_cache([], locked_rules=[breached_rule(job_type_row())])

    assert blocked({"agentic_job_type": "Nightly-Report"})
    assert not blocked({"agentic_job_type": "chat"})


def blocked_with_job_type(job_type, metadata=None):
    try:
        enforcement.check_enforcement(metadata, model=None, provider="LITELLM", job_type=job_type)
    except BudgetExceededError as error:
        assert error.rule_id == RULE_ID
        return True
    return False


class TestACallerThatKnowsTheRecordsJobType:
    """A caller whose record takes the job type from the request alone passes it as ``job_type``.

    The LiteLLM gateway's own record carries the request's job type or none,
    never the job context or ``REVENIUM_AGENTIC_JOB_TYPE`` of the gateway
    process, so the cap must be judged on exactly that.
    """

    def test_no_job_type_is_judged_as_none_whatever_the_process_sets(self, cap, monkeypatch):
        cap(breached_rule(job_type_row()))
        monkeypatch.setenv(JOB_TYPE_ENV, NIGHTLY)
        token = set_agentic_job_fields(type=NIGHTLY)
        try:
            assert not blocked_with_job_type(None)
        finally:
            _agentic_job_context.reset(token)

    def test_the_job_type_passed_wins_over_the_metadata(self, cap):
        cap(breached_rule(job_type_row()))

        assert blocked_with_job_type(NIGHTLY, {"agentic_job_type": "chat"})
        assert not blocked_with_job_type("chat", {"agentic_job_type": NIGHTLY})

    def test_no_job_type_is_inside_an_is_not_row(self, cap):
        cap(breached_rule(job_type_row("IS_NOT")))

        assert blocked_with_job_type(None)

    @pytest.mark.parametrize("operator", ["IS", "IS_NOT", "CONTAINS"])
    def test_a_job_type_not_known_keeps_the_cap_applying(self, cap, operator):
        cap(breached_rule(job_type_row(operator)))

        assert blocked_with_job_type(enforcement.JOB_TYPE_NOT_KNOWN, {"agentic_job_type": "chat"})


class TestTheSentinelIsExportedBesideCheckEnforcement:
    """Compared by identity, so the package must hand out the very object ``check_enforcement`` compares with."""

    def test_the_core_package_exports_the_enforcement_sentinel_itself(self):
        import revenium_middleware._core as core

        assert core.JOB_TYPE_NOT_KNOWN is enforcement.JOB_TYPE_NOT_KNOWN
        assert "JOB_TYPE_NOT_KNOWN" in core.__all__

    def test_the_exported_sentinel_keeps_the_cap_applying(self, cap):
        from revenium_middleware._core import JOB_TYPE_NOT_KNOWN

        cap(breached_rule(job_type_row()))

        assert blocked_with_job_type(JOB_TYPE_NOT_KNOWN, {"agentic_job_type": "chat"})
