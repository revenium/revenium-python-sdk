"""Fail closed refuses a budget of each person's own number that has no per-person reading.

BACK-8435. From platform 2.31.0 a budget marked ``ownNumbersOnly`` arrives with
a null ``groupBreakdown`` while its per-person record is missing, and
``spendUnread`` is not set. The API documents that as no reading, not to be
treated as pooled or as within the limit. An empty list means nobody has spent
in the window, so it is never refused.
"""
import pytest

from revenium_middleware._core import enforcement
from revenium_middleware._core.exceptions import BudgetExceededError

RULE_ID = 5150
RULE_NAME = "Personal AI allowance"
RESETS_AT = "2026-12-31T00:00:00Z"
OPEN_WINDOW = "2999-01-31T23:59:59.999999999Z"
ENDED_WINDOW = "2000-01-31T23:59:59.999999999Z"
NAMED_CALLER = {"subscriber": {"email": "dev@example.test"}}
UNNAMED_CALLER = {}


def own_numbers_rule(**overrides):
    """An ``ownNumbersOnly`` budget as the API serves it, with no ``groupBreakdown`` key."""
    rule = {
        "ruleId": RULE_ID,
        "name": RULE_NAME,
        "metricType": "TOTAL_COST",
        "threshold": 0,
        "currentValue": 3400.0,
        "periodType": "MONTHLY",
        "windowEnd": OPEN_WINDOW,
        "resetsAt": RESETS_AT,
        "groupBy": "SUBSCRIBER",
        "breached": False,
        "shadowMode": False,
        "action": "BLOCK",
        "ownNumbersOnly": True,
    }
    rule.update(overrides)
    return rule


NO_READING = [
    pytest.param(own_numbers_rule(groupBreakdown=None), id="breakdown-null"),
    pytest.param(own_numbers_rule(), id="breakdown-left-out"),
]


@pytest.fixture()
def fail_closed(monkeypatch):
    monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", "closed")


@pytest.mark.parametrize("rule", NO_READING)
def test_fail_closed_refuses_a_named_caller_with_no_reading(department_cache, fail_closed, rule):
    department_cache([rule])

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(NAMED_CALLER)

    error = excinfo.value
    assert error.message == (
        f"Request blocked by Revenium enforcement rule: {RULE_NAME}. "
        "Its spend could not be read and REVENIUM_CB_FAIL_MODE=closed.")
    assert error.rule_id == RULE_ID
    assert error.resets_at == RESETS_AT
    assert error.threshold is None
    assert error.current_value is None
    assert error.spend_read_at is None


@pytest.mark.parametrize("rule", NO_READING)
def test_fail_open_lets_a_named_caller_with_no_reading_through(department_cache, rule):
    department_cache([rule])

    enforcement.check_enforcement(NAMED_CALLER)


@pytest.mark.parametrize("rule", NO_READING)
def test_fail_closed_never_refuses_a_call_that_names_nobody(department_cache, fail_closed, rule):
    department_cache([rule])

    enforcement.check_enforcement(UNNAMED_CALLER)


@pytest.mark.parametrize("caller", [NAMED_CALLER, UNNAMED_CALLER], ids=["named", "names-nobody"])
def test_fail_closed_still_refuses_every_call_when_the_budget_is_also_marked_unread(
        department_cache, fail_closed, caller):
    department_cache([own_numbers_rule(groupBreakdown=None, spendUnread=True)])

    with pytest.raises(BudgetExceededError):
        enforcement.check_enforcement(caller)


@pytest.mark.parametrize("rule", [
    pytest.param(own_numbers_rule(groupBreakdown=[]), id="nobody-has-spent"),
    pytest.param(own_numbers_rule(action="WARN_ONLY"), id="warn-only"),
    pytest.param(own_numbers_rule(shadowMode=True), id="shadow-mode"),
    pytest.param(own_numbers_rule(windowEnd=ENDED_WINDOW), id="window-ended"),
    pytest.param(own_numbers_rule(ownNumbersOnly=False, groupBreakdown=None), id="not-own-numbers"),
    pytest.param(own_numbers_rule(ownNumbersOnly=False, groupBreakdown=None, groupBy=None, threshold=5000),
                 id="pooled"),
])
def test_fail_closed_lets_a_named_caller_through_when_no_blocking_reading_is_missing(
        department_cache, fail_closed, rule):
    department_cache([rule])

    enforcement.check_enforcement(NAMED_CALLER)


def test_a_breached_locked_budget_of_own_numbers_blocks_and_reports_no_limit(department_cache):
    department_cache([], locked_rules=[own_numbers_rule(threshold=None, breached=True)])

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(UNNAMED_CALLER)

    assert excinfo.value.rule_id == RULE_ID
    assert excinfo.value.threshold is None
