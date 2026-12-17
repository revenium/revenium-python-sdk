"""A developer blocked or warned by a per-person budget is told their own limit.

BACK-7503. A per-person budget can give each person their own amount. The
server publishes it beside the verdict: as ``limit`` on the person's
``groupBreakdown`` entry, and as ``threshold`` on their
``departmentBudgetCandidates`` item. ``BudgetExceededError.threshold`` and the
warn-tier log line used to quote the rule-level ``threshold`` instead, and a
budget marked ``ownNumbersOnly`` (no shared amount at all) compiles that
rule-level figure as 0, so a blocked developer was told their limit was 0.

What is pinned here:

1. The caller's own figure, when the server publishes a finite one, is the
   reported limit, on the error and in the warning line.
2. Without one, an ordinary rule reports its rule-level limit exactly as
   before, and an ``ownNumbersOnly`` rule reports no limit (``None``, and the
   warning line's ``(X spent)`` form), never its placeholder 0.
3. Only the figures change: who is blocked or warned still follows the
   server's ``breached`` flag and the candidate's ``tier``.

Every payload goes through the real response parser and the real pre-call
check.
"""
import logging

import pytest

from revenium_middleware._core import enforcement
from revenium_middleware._core.exceptions import BudgetExceededError

from .conftest import make_response, stub_get

MIDDLEWARE_LOGGER = "revenium_middleware.extension"
EMAIL = "dev@example.test"
SUBSCRIBER_ID = "sub-dev"
WINDOW_STILL_OPEN = "2999-01-31T23:59:59.999999999Z"

GROUPED_RULE_ID = 4242
GROUPED_RULE_NAME = "Monthly subscriber cap"
RULE_LEVEL_THRESHOLD = 100.0
OWN_NUMBERS_RULE_ID = 5150
OWN_NUMBERS_RULE_NAME = "Personal AI allowance"
DEPARTMENT_RULE_ID = 7777
DEPARTMENT_RULE_NAME = "Engineering monthly budget"
DEPARTMENT_THRESHOLD = 10.0

# A JSON integer Python parses exactly but cannot turn into a float: ``float()`` raises OverflowError.
BEYOND_THE_FLOAT_RANGE = 10 ** 400

NOT_A_FINITE_FIGURE = [None, "NaN", "Infinity", "-Infinity", "not a number", True, [], {},
                       pytest.param(BEYOND_THE_FLOAT_RANGE, id="10**400")]


def group_entry(current_value, breached, **fields):
    entry = {
        "groupValue": SUBSCRIBER_ID,
        "displayName": SUBSCRIBER_ID,
        "currentValue": current_value,
        "breached": breached,
    }
    entry.update(fields)
    return entry


def grouped_rule(entry, **overrides):
    """An ordinary ``groupBy=SUBSCRIBER`` rule, whose ``threshold`` is a real limit."""
    rule = {
        "ruleId": GROUPED_RULE_ID,
        "name": GROUPED_RULE_NAME,
        "metricType": "TOTAL_COST",
        "threshold": RULE_LEVEL_THRESHOLD,
        "currentValue": 250.0,
        "periodType": "MONTHLY",
        "windowEnd": WINDOW_STILL_OPEN,
        "groupBy": "SUBSCRIBER",
        "breached": False,
        "shadowMode": False,
        "action": "BLOCK",
        "groupBreakdown": [entry],
    }
    rule.update(overrides)
    return rule


def own_numbers_rule(entries=None, **overrides):
    """A budget that gives each person their own number, as ``compileOwnNumbers`` publishes it.

    ``threshold`` is 0 and not a limit; ``warnThreshold`` and ``percentUsed``
    are absent and ``breached`` is false.
    """
    rule = {
        "ruleId": OWN_NUMBERS_RULE_ID,
        "name": OWN_NUMBERS_RULE_NAME,
        "metricType": "TOTAL_COST",
        "threshold": 0,
        "currentValue": 3400.0,
        "periodType": "MONTHLY",
        "windowEnd": WINDOW_STILL_OPEN,
        "groupBy": "SUBSCRIBER",
        "breached": False,
        "shadowMode": False,
        "action": "BLOCK",
        "ownNumbersOnly": True,
        "groupBreakdown": entries if entries is not None else [],
    }
    rule.update(overrides)
    return rule


def department_rule(**overrides):
    """A per-person cap scoped to one department, with a real rule-level limit."""
    rule = {
        "ruleId": DEPARTMENT_RULE_ID,
        "name": DEPARTMENT_RULE_NAME,
        "metricType": "TOTAL_COST",
        "threshold": DEPARTMENT_THRESHOLD,
        "currentValue": 40.0,
        "windowEnd": WINDOW_STILL_OPEN,
        "groupBy": "SUBSCRIBER",
        "departmentId": 7,
        "breached": True,
        "shadowMode": False,
        "action": "BLOCK",
    }
    rule.update(overrides)
    return rule


def candidate(rule_id, tier, balance, **fields):
    item = {"ruleId": rule_id, "tier": tier, "departmentId": None, "balance": balance}
    item.update(fields)
    return item


def by_id():
    return {"subscriber": {"id": SUBSCRIBER_ID}}


def by_email():
    return {"subscriber": {"email": EMAIL}}


@pytest.fixture
def served(department_cache, fetch_env):
    """Install one enforcement payload the way the poller does: fetched, then parsed."""
    monkeypatch, _ = fetch_env
    monkeypatch.delenv("REVENIUM_CACHE_DIR", raising=False)
    department_cache([])

    def serve(payload):
        stub_get(monkeypatch, [make_response(200, json_body=payload)])
        enforcement._refresh_cache()

    return serve


def refused(metadata):
    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(metadata)
    return excinfo.value


def warning_lines(caplog, metadata):
    with caplog.at_level(logging.WARNING, logger=MIDDLEWARE_LOGGER):
        enforcement.check_enforcement(metadata)
    return [r.getMessage() for r in caplog.records if "Approaching" in r.getMessage()]


class TestTheOwnLimitOnTheCallersEntry:

    def test_a_breached_entry_with_its_own_limit_reports_that_limit(self, served):
        served({"rules": [grouped_rule(group_entry(2140.0, True, limit=2010, warnThreshold=1608))]})

        error = refused(by_id())

        assert error.threshold == 2010.0
        assert error.current_value == 2140.0
        assert error.message == f"Request blocked by Revenium enforcement rule: {GROUPED_RULE_NAME}"

    def test_an_own_limit_sent_as_a_string_is_reported_as_a_number(self, served):
        served({"rules": [grouped_rule(group_entry(140.0, True, limit="120.5"))]})

        assert refused(by_id()).threshold == 120.5

    def test_an_own_limit_of_zero_is_reported_as_zero(self, served):
        """0 published as the person's own amount is a real limit: they may spend nothing."""
        served({"rules": [grouped_rule(group_entry(3.0, True, limit=0))]})

        assert refused(by_id()).threshold == 0.0

    def test_an_entry_without_a_limit_keeps_the_rule_level_limit(self, served):
        served({"rules": [grouped_rule(group_entry(140.0, True))]})

        error = refused(by_id())

        assert error.threshold == RULE_LEVEL_THRESHOLD
        assert error.current_value == 140.0

    @pytest.mark.parametrize("limit", NOT_A_FINITE_FIGURE, ids=repr)
    def test_an_unusable_limit_keeps_the_rule_level_limit(self, served, limit):
        served({"rules": [grouped_rule(group_entry(140.0, True, limit=limit))]})

        assert refused(by_id()).threshold == RULE_LEVEL_THRESHOLD

    def test_an_own_limit_below_the_spend_does_not_block_an_entry_the_server_did_not_breach(self, served):
        """The server judged ``breached`` against the person's own amount; the SDK does not re-judge it."""
        served({"rules": [grouped_rule(group_entry(140.0, False, limit=50))]})

        assert enforcement.check_enforcement(by_id()) is None


class TestAnOwnNumbersBudgetNeverReportsItsPlaceholderZero:

    def test_a_blocked_person_with_no_own_limit_is_told_no_limit(self, served):
        served({"rules": [own_numbers_rule([group_entry(812.5, True)])]})

        error = refused(by_id())

        assert error.threshold is None
        assert error.current_value == 812.5
        assert error.message == f"Request blocked by Revenium enforcement rule: {OWN_NUMBERS_RULE_NAME}"

    @pytest.mark.parametrize("limit", NOT_A_FINITE_FIGURE, ids=repr)
    def test_an_unusable_own_limit_is_no_limit_rather_than_zero(self, served, limit):
        served({"rules": [own_numbers_rule([group_entry(812.5, True, limit=limit)])]})

        assert refused(by_id()).threshold is None

    def test_an_own_limit_on_the_entry_is_reported(self, served):
        served({"rules": [own_numbers_rule([group_entry(812.5, True, limit=750)])]})

        assert refused(by_id()).threshold == 750.0

    def test_a_person_the_server_did_not_breach_is_not_blocked(self, served):
        served({"rules": [own_numbers_rule([group_entry(812.5, False)])]})

        assert enforcement.check_enforcement(by_id()) is None

    def test_a_block_candidate_with_no_own_threshold_reports_no_limit(self, served):
        served({
            "rules": [own_numbers_rule()],
            "departmentBudgetBlocks": {EMAIL: OWN_NUMBERS_RULE_ID},
            "departmentBudgetCandidates": {EMAIL: [candidate(OWN_NUMBERS_RULE_ID, "BLOCK", 812.5)]},
        })

        error = refused(by_email())

        assert error.threshold is None
        assert error.current_value == 812.5

    def test_the_single_slot_department_block_reports_no_limit(self, served):
        served({
            "rules": [own_numbers_rule()],
            "departmentBudgetBlocks": {EMAIL: OWN_NUMBERS_RULE_ID},
            "departmentBudgetBlockBalances": {EMAIL: 812.5},
        })

        error = refused(by_email())

        assert error.threshold is None
        assert error.current_value == 812.5

    def test_the_warning_line_quotes_the_spend_alone(self, served, caplog):
        served({
            "rules": [own_numbers_rule()],
            "departmentBudgetCandidates": {EMAIL: [candidate(OWN_NUMBERS_RULE_ID, "WARN", 12.0)]},
        })

        lines = warning_lines(caplog, by_email())

        assert lines == [
            f"Approaching the Revenium department budget enforced by rule {OWN_NUMBERS_RULE_NAME} "
            "(12.00 spent); calls are blocked once the threshold is crossed"
        ]
        assert "of 0.00" not in caplog.text

    def test_the_single_slot_warning_quotes_the_spend_alone(self, served, caplog):
        served({
            "rules": [own_numbers_rule()],
            "departmentBudgetWarnings": {EMAIL: OWN_NUMBERS_RULE_ID},
            "departmentBudgetBlockBalances": {EMAIL: 12.0},
        })

        lines = warning_lines(caplog, by_email())

        assert len(lines) == 1
        assert "(12.00 spent)" in lines[0]
        assert "of 0.00" not in caplog.text

    def test_a_refusal_for_unread_spend_reports_no_limit(self, served, monkeypatch):
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", "closed")
        served({"rules": [own_numbers_rule(spendUnread=True)]})

        error = refused(by_id())

        assert error.threshold is None
        assert error.current_value is None

    def test_a_breached_locked_rule_reports_no_limit(self, department_cache):
        department_cache([], locked_rules=[own_numbers_rule(breached=True)])

        error = refused(None)

        assert error.rule_id == OWN_NUMBERS_RULE_ID
        assert error.threshold is None


class TestTheOwnThresholdOnTheCallersCandidate:

    def test_a_block_candidate_reports_its_own_threshold(self, served):
        served({
            "rules": [department_rule()],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
            "departmentBudgetCandidates": {
                EMAIL: [candidate(DEPARTMENT_RULE_ID, "BLOCK", 1600, threshold=1500, warnThreshold=1200)]},
        })

        error = refused(by_email())

        assert error.threshold == 1500.0
        assert error.current_value == 1600.0

    def test_an_own_numbers_block_candidate_reports_its_own_threshold(self, served):
        """``compileOwnNumbers`` publishes the person's own amount on their candidate."""
        served({
            "rules": [own_numbers_rule([group_entry(1600.0, True)])],
            "departmentBudgetBlocks": {EMAIL: OWN_NUMBERS_RULE_ID},
            "departmentBudgetCandidates": {
                EMAIL: [candidate(OWN_NUMBERS_RULE_ID, "BLOCK", 1600, threshold="1500")]},
        })

        error = refused({"subscriber": {"id": SUBSCRIBER_ID, "email": EMAIL}})

        assert error.rule_id == OWN_NUMBERS_RULE_ID
        assert error.threshold == 1500.0

    def test_a_block_candidate_whose_rule_is_not_cached_still_reports_its_own_threshold(self, served):
        served({
            "rules": [],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
            "departmentBudgetCandidates": {
                EMAIL: [candidate(DEPARTMENT_RULE_ID, "BLOCK", 1600, threshold=1500)]},
        })

        error = refused(by_email())

        assert error.rule_id == DEPARTMENT_RULE_ID
        assert error.threshold == 1500.0

    def test_a_block_candidate_without_a_threshold_keeps_the_rule_level_limit(self, served):
        served({
            "rules": [department_rule()],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
            "departmentBudgetCandidates": {EMAIL: [candidate(DEPARTMENT_RULE_ID, "BLOCK", 16)]},
        })

        assert refused(by_email()).threshold == DEPARTMENT_THRESHOLD

    @pytest.mark.parametrize("threshold", NOT_A_FINITE_FIGURE, ids=repr)
    def test_an_unusable_threshold_keeps_the_rule_level_limit(self, served, threshold):
        served({
            "rules": [department_rule()],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
            "departmentBudgetCandidates": {
                EMAIL: [candidate(DEPARTMENT_RULE_ID, "BLOCK", 16, threshold=threshold)]},
        })

        assert refused(by_email()).threshold == DEPARTMENT_THRESHOLD

    def test_a_warn_candidate_quotes_its_own_threshold(self, served, caplog):
        served({
            "rules": [department_rule(breached=False)],
            "departmentBudgetCandidates": {
                EMAIL: [candidate(DEPARTMENT_RULE_ID, "WARN", 1250, threshold=1500, warnThreshold=1200)]},
        })

        lines = warning_lines(caplog, by_email())

        assert lines == [
            f"Approaching the Revenium department budget enforced by rule {DEPARTMENT_RULE_NAME} "
            "(1250.00 of 1500.00 spent); calls are blocked once the threshold is crossed"
        ]

    def test_a_warn_candidate_without_a_threshold_quotes_the_rule_level_limit(self, served, caplog):
        served({
            "rules": [department_rule(breached=False)],
            "departmentBudgetCandidates": {EMAIL: [candidate(DEPARTMENT_RULE_ID, "WARN", 8)]},
        })

        lines = warning_lines(caplog, by_email())

        assert len(lines) == 1
        assert "(8.00 of 10.00 spent)" in lines[0]

    def test_a_warn_candidate_is_still_not_blocked_by_its_own_threshold(self, served):
        """The tier is the verdict, even when the balance is past the own threshold."""
        served({
            "rules": [department_rule(breached=False)],
            "departmentBudgetCandidates": {EMAIL: [candidate(DEPARTMENT_RULE_ID, "WARN", 1600, threshold=1500)]},
        })

        assert enforcement.check_enforcement(by_email()) is None


class TestTheOwnThresholdSurvivesTheDiskSnapshot:

    @pytest.fixture
    def enforcing(self, department_snapshot_dir, monkeypatch):
        monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
        monkeypatch.delenv("REVENIUM_BYPASS", raising=False)
        monkeypatch.delenv("REVENIUM_CB_FAIL_MODE", raising=False)
        monkeypatch.setattr(enforcement, "_ensure_poller_running", lambda: None)
        return department_snapshot_dir

    def test_a_restarted_process_reports_the_same_own_threshold(self, enforcing, fetch_env):
        monkeypatch, _ = fetch_env
        monkeypatch.setenv("REVENIUM_TEAM_ID", "team-snapshot")
        stub_get(monkeypatch, [make_response(200, json_body={
            "rules": [department_rule()],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
            "departmentBudgetCandidates": {EMAIL: [candidate(DEPARTMENT_RULE_ID, "BLOCK", 1600, threshold=1500)]},
        })])
        enforcement._refresh_cache()
        monkeypatch.setattr(enforcement, "_cached_rules", [])
        monkeypatch.setattr(enforcement, "_cached_org_unit_blocks", {})
        monkeypatch.setattr(enforcement, "_cached_org_unit_candidates", {})
        monkeypatch.setattr(enforcement, "_cache_initialized", False)
        monkeypatch.setattr(enforcement, "_disk_load_attempted", False)

        error = refused(by_email())

        assert error.threshold == 1500.0
        assert error.current_value == 1600.0


class TestAFigureBeyondTheFloatRangeIsNotAFigure:
    """Figures the pre-call path read before own limits existed follow the same rule.

    An integer too large for a float is reported as no figure, the way a
    ``"NaN"`` is, and never raises out of the refresh or the pre-call check.
    """

    def test_a_breached_entry_with_such_a_balance_blocks_and_reports_no_balance(self, served):
        served({"rules": [grouped_rule(group_entry(BEYOND_THE_FLOAT_RANGE, True))]})

        error = refused(by_id())

        assert error.current_value is None
        assert error.threshold == RULE_LEVEL_THRESHOLD

    def test_a_breached_pooled_rule_with_such_a_spend_blocks_and_reports_no_spend(self, served):
        served({"rules": [grouped_rule(None, groupBy=None, groupBreakdown=None, breached=True,
                                       currentValue=BEYOND_THE_FLOAT_RANGE)]})

        error = refused(by_id())

        assert error.current_value is None
        assert error.threshold == RULE_LEVEL_THRESHOLD

    def test_a_breached_pooled_rule_with_such_a_limit_blocks_and_reports_no_limit(self, served):
        served({"rules": [grouped_rule(None, groupBy=None, groupBreakdown=None, breached=True,
                                       threshold=BEYOND_THE_FLOAT_RANGE)]})

        error = refused(by_id())

        assert error.threshold is None
        assert error.current_value == 250.0

    def test_a_department_block_with_such_a_balance_still_blocks_on_the_rules_spend(self, served):
        served({
            "rules": [department_rule()],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
            "departmentBudgetBlockBalances": {EMAIL: BEYOND_THE_FLOAT_RANGE},
        })

        error = refused(by_email())

        assert error.rule_id == DEPARTMENT_RULE_ID
        assert error.current_value == 40.0
        assert error.threshold == DEPARTMENT_THRESHOLD

    def test_a_block_candidate_with_such_a_balance_still_blocks_on_the_rules_spend(self, served):
        served({
            "rules": [department_rule()],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
            "departmentBudgetCandidates": {
                EMAIL: [candidate(DEPARTMENT_RULE_ID, "BLOCK", BEYOND_THE_FLOAT_RANGE, threshold=1500)]},
        })

        error = refused(by_email())

        assert error.current_value == 40.0
        assert error.threshold == 1500.0

    def test_a_warn_candidate_on_a_rule_with_such_a_limit_quotes_the_spend_alone(self, served, caplog):
        served({
            "rules": [department_rule(breached=False, threshold=BEYOND_THE_FLOAT_RANGE)],
            "departmentBudgetCandidates": {EMAIL: [candidate(DEPARTMENT_RULE_ID, "WARN", 8)]},
        })

        lines = warning_lines(caplog, by_email())

        assert len(lines) == 1
        assert "(8.00 spent)" in lines[0]


NOT_A_DOLLAR_FIGURE = ["NaN", "Infinity", "-Infinity", True, False]


class TestANonFiniteOrBooleanFigureIsNotAFigure:
    """A ``"NaN"``, an ``"Infinity"`` or a JSON boolean is reported as no figure, never as one.

    Such a value converts to a float (``inf``, or ``1.0`` for ``true``) without
    being a dollar figure, and a non-finite one cannot be rendered in the
    gateway's JSON 429 body. Who is blocked or warned still follows the
    server's ``breached`` flag and the candidate's ``tier``.
    """

    @pytest.mark.parametrize("current_value", NOT_A_DOLLAR_FIGURE, ids=repr)
    def test_a_breached_entry_with_such_a_balance_blocks_and_reports_no_balance(self, served, current_value):
        served({"rules": [grouped_rule(group_entry(current_value, True, limit=120))]})

        error = refused(by_id())

        assert error.current_value is None
        assert error.threshold == 120.0

    @pytest.mark.parametrize("current_value", NOT_A_DOLLAR_FIGURE, ids=repr)
    def test_an_entry_the_server_did_not_breach_is_not_blocked_by_such_a_balance(self, served, current_value):
        served({"rules": [grouped_rule(group_entry(current_value, False), breached=True)]})

        assert enforcement.check_enforcement(by_id()) is None

    def test_a_balance_sent_as_a_numeric_string_is_still_reported(self, served):
        served({"rules": [grouped_rule(group_entry("140.25", True))]})

        assert refused(by_id()).current_value == 140.25

    @pytest.mark.parametrize("current_value", NOT_A_DOLLAR_FIGURE, ids=repr)
    def test_a_breached_pooled_rule_with_such_a_spend_blocks_and_reports_no_spend(self, served, current_value):
        served({"rules": [grouped_rule(None, groupBy=None, groupBreakdown=None, breached=True,
                                       currentValue=current_value)]})

        error = refused(by_id())

        assert error.current_value is None
        assert error.threshold == RULE_LEVEL_THRESHOLD

    @pytest.mark.parametrize("current_value", NOT_A_DOLLAR_FIGURE, ids=repr)
    def test_a_pooled_rule_the_server_did_not_breach_is_not_blocked_by_such_a_spend(self, served, current_value):
        served({"rules": [grouped_rule(None, groupBy=None, groupBreakdown=None, breached=False,
                                       currentValue=current_value)]})

        assert enforcement.check_enforcement(by_id()) is None

    @pytest.mark.parametrize("threshold", NOT_A_DOLLAR_FIGURE, ids=repr)
    def test_a_breached_pooled_rule_with_such_a_limit_blocks_and_reports_no_limit(self, served, threshold):
        served({"rules": [grouped_rule(None, groupBy=None, groupBreakdown=None, breached=True,
                                       threshold=threshold)]})

        error = refused(by_id())

        assert error.threshold is None
        assert error.current_value == 250.0

    @pytest.mark.parametrize("current_value", NOT_A_DOLLAR_FIGURE, ids=repr)
    def test_a_department_block_without_a_balance_on_such_a_rule_spend_reports_no_spend(
            self, served, current_value):
        served({
            "rules": [department_rule(currentValue=current_value)],
            "departmentBudgetBlocks": {EMAIL: DEPARTMENT_RULE_ID},
        })

        error = refused(by_email())

        assert error.rule_id == DEPARTMENT_RULE_ID
        assert error.current_value is None
        assert error.threshold == DEPARTMENT_THRESHOLD

    @pytest.mark.parametrize("threshold", NOT_A_DOLLAR_FIGURE, ids=repr)
    def test_a_warn_candidate_on_a_rule_with_such_a_limit_quotes_the_spend_alone(self, served, caplog, threshold):
        served({
            "rules": [department_rule(breached=False, threshold=threshold)],
            "departmentBudgetCandidates": {EMAIL: [candidate(DEPARTMENT_RULE_ID, "WARN", 8)]},
        })

        lines = warning_lines(caplog, by_email())

        assert len(lines) == 1
        assert "(8.00 spent)" in lines[0]
