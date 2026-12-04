"""A guardrail on tool calls never refuses an AI call (BACK-6909).

From API 2.29.0 a cost control can count tool events (``metricType``
``TOOL_CALL_COUNT`` or ``TOOL_COST``). The API says such a guardrail applies to
tool events only and must never gate an AI call. The team-wide rules read
leaves them out unless ``include`` names ``tool``, but a ``ruleId`` read returns
one, so the SDK skips them by ``metricType`` rather than trusting the read's
shape: judged as a cost control, a breached tool guardrail (whose ``TOOL`` rows
the SDK cannot judge) would refuse every AI call the team makes.
"""
import pytest

from revenium_middleware._core import enforcement
from revenium_middleware._core.exceptions import BudgetExceededError

from .conftest import make_response, stub_get

TOOL_RULE_ID = 6910
AI_RULE_ID = 6911
TOOL_METRICS = ["TOOL_CALL_COUNT", "TOOL_COST"]


def breached_rule(rule_id, metric_type, **overrides):
    rule = {
        "ruleId": rule_id,
        "name": f"{metric_type} limit",
        "metricType": metric_type,
        "threshold": 1.0,
        "currentValue": 2.5,
        "windowEnd": "2999-01-01T00:00:00Z",
        "action": "BLOCK",
        "breached": True,
        "shadowMode": False,
        "filters": [{"dimension": "TOOL", "operator": "IS", "value": "web-search"}],
    }
    rule.update(overrides)
    return rule


def refusing_rule_id(metadata=None):
    try:
        enforcement.check_enforcement(metadata, model="gpt-4o-mini", provider="OPENAI")
    except BudgetExceededError as error:
        return error.rule_id
    return None


@pytest.mark.parametrize("metric_type", TOOL_METRICS)
def test_a_breached_tool_guardrail_in_rules_lets_an_ai_call_through(department_cache, metric_type):
    department_cache([breached_rule(TOOL_RULE_ID, metric_type)])

    assert refusing_rule_id({"agent": "researcher"}) is None


@pytest.mark.parametrize("metric_type", TOOL_METRICS)
def test_a_breached_tool_guardrail_in_locked_rules_lets_an_ai_call_through(department_cache, metric_type):
    department_cache([], locked_rules=[breached_rule(TOOL_RULE_ID, metric_type)])

    assert refusing_rule_id({}) is None


def test_a_tool_guardrail_whose_spend_is_unread_never_refuses_in_fail_closed_mode(department_cache, monkeypatch):
    department_cache([breached_rule(TOOL_RULE_ID, "TOOL_COST", breached=False, spendUnread=True)])
    monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", "closed")

    assert refusing_rule_id({}) is None


def test_a_cost_control_beside_a_tool_guardrail_still_blocks(department_cache):
    department_cache([
        breached_rule(TOOL_RULE_ID, "TOOL_CALL_COUNT"),
        breached_rule(AI_RULE_ID, "TOTAL_COST", filters=[]),
    ])

    assert refusing_rule_id({}) == AI_RULE_ID


@pytest.mark.parametrize("metric_type", [None, "TOTAL_COST", "tool_cost", ["TOOL_COST"], {"name": "TOOL_COST"}],
                         ids=["absent", "ai-metric", "other-spelling", "list", "object"])
def test_any_other_metric_type_is_judged_as_a_cost_control(department_cache, metric_type):
    """Only the two names the API sends exempt a rule; nothing else weakens a cap."""
    department_cache([breached_rule(AI_RULE_ID, metric_type, filters=[])])

    assert refusing_rule_id({}) == AI_RULE_ID


def test_a_rule_id_read_naming_a_tool_guardrail_returns_it(fetch_env):
    monkeypatch, _ = fetch_env
    tool_rule = breached_rule(TOOL_RULE_ID, "TOOL_CALL_COUNT")
    stub_get(monkeypatch, [make_response(200, json_body={"rules": [tool_rule]})])

    assert enforcement.fetch_enforcement_rule("tL9xQ2a") == tool_rule


DEPARTMENT_CALLER = "dana@acme.com"


@pytest.mark.parametrize("verdict", ["blocks", "candidates"])
def test_a_department_verdict_naming_a_tool_guardrail_is_still_followed(department_cache, verdict):
    """The department path follows the server's verdict whatever the named rule counts.

    hypercurrent release/v2.29.0 refuses a groupBy and a DEPARTMENT filter on a
    tool cost control (``CostControlService.validateToolRuleShape``), so no
    department verdict can name one; and should one ever do, the API's own
    evaluator (``EnforcementCallEvaluation.governingDepartment``) still lets it
    govern an AI call, setting department verdicts aside only for tool events.
    Skipping it here would let through a call the server refuses.
    """
    maps = {
        "blocks": {"blocks": {DEPARTMENT_CALLER: TOOL_RULE_ID}},
        "candidates": {"candidates": {DEPARTMENT_CALLER: [
            {"ruleId": TOOL_RULE_ID, "tier": "BLOCK", "departmentId": 20, "balance": 2.5}]}},
    }[verdict]
    department_cache([breached_rule(TOOL_RULE_ID, "TOOL_COST", filters=[])], **maps)

    assert refusing_rule_id({"subscriber": {"email": DEPARTMENT_CALLER}}) == TOOL_RULE_ID
