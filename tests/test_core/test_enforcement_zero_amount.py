"""A person whose own amount is 0 stays blocked past the period end while rules reads fail.

A cached block is dropped once its budget period ends, because a new period
brings new money. It brings none to a person whose own amount is 0, so their
block is held until a rules read succeeds and no longer has them at 0.
"""
import logging

import pytest

from revenium_middleware._core import enforcement
from revenium_middleware._core.exceptions import BudgetExceededError

from .conftest import make_response, stale_cache_timestamp, stub_get

EMAIL = "alice@example.com"
SUBSCRIBER_ID = "sub-alice"
RULE_ID = 1
OTHER_RULE_ID = 2
PERIOD_OPEN = "2999-01-01T00:00:00Z"
PERIOD_ENDED = "2000-01-01T00:00:00Z"

BOTH_FAIL_MODES = pytest.mark.parametrize("fail_mode", ["open", "closed"])


def refused_by(metadata=None, **keywords):
    """The error the pre-call check raised, or ``None`` when it let the call through."""
    try:
        enforcement.check_enforcement(metadata, **keywords)
    except BudgetExceededError as error:
        return error
    return None


def alice():
    return {"subscriber": {"email": EMAIL}}


def department_rule(rule_id=RULE_ID, filters=None, **overrides):
    """A breached department cap with a shared limit, its period ended."""
    rule = {
        "ruleId": rule_id,
        "name": f"Department cap {rule_id}",
        "metricType": "TOTAL_COST",
        "threshold": 100.0,
        "currentValue": 140.0,
        "windowEnd": PERIOD_ENDED,
        "breached": True,
        "shadowMode": False,
        "action": "BLOCK",
        "filters": [{"dimension": "DEPARTMENT", "operator": "IS", "value": "7", "values": []}]
        + (filters or []),
        "groupBy": "SUBSCRIBER",
        "departmentId": 7,
    }
    rule.update(overrides)
    return rule


def named_people_rule():
    """A cap that gives each named person their own number; the breakdown row carries no limit."""
    rule = department_rule(
        ownNumbersOnly=True, threshold=0, departmentId=None,
        groupBreakdown=[{"groupValue": SUBSCRIBER_ID, "email": EMAIL,
                         "currentValue": 3.0, "breached": True}],
    )
    rule["filters"] = []
    return rule


def candidate(rule_id=RULE_ID, threshold=0, department_id=7):
    item = {"ruleId": rule_id, "tier": "BLOCK", "departmentId": department_id, "balance": 3.0}
    if threshold is not None:
        item["threshold"] = threshold
    return item


def payload(rules, *candidates):
    body = {"rules": rules, "departmentBudgetBlocks": {EMAIL: rules[0]["ruleId"]}}
    if candidates:
        body["departmentBudgetCandidates"] = {EMAIL: list(candidates)}
    return body


def seed(department_cache, rules, *candidates):
    department_cache(rules, {EMAIL: rules[0]["ruleId"]}, {}, {},
                     {EMAIL: list(candidates)} if candidates else {})


ENDED_QUIET_CASES = pytest.mark.parametrize("tier, quiet", [
    ("WARN", {}),
    ("BLOCK", {"action": "WARN_ONLY"}),
    ("BLOCK", {"shadowMode": True}),
], ids=["warn_tier", "block_tier_on_warn_only_rule", "shadow"])


def department_case(threshold=0):
    return department_rule(), candidate(threshold=threshold)


def named_people_case(threshold=0):
    return named_people_rule(), candidate(threshold=threshold, department_id=None)


class TestAPersonAtZeroStaysBlocked:

    @BOTH_FAIL_MODES
    def test_a_department_cap_holds_after_its_period_ends(self, fail_mode, department_cache, monkeypatch):
        rule, person = department_case()
        seed(department_cache, [rule], person)
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", fail_mode)

        error = refused_by(alice())

        assert error is not None, "the call went through"
        assert error.threshold == 0.0
        assert error.rule_id == RULE_ID

    @BOTH_FAIL_MODES
    def test_a_named_people_cap_holds_after_its_period_ends(self, fail_mode, department_cache, monkeypatch):
        rule, person = named_people_case()
        seed(department_cache, [rule], person)
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", fail_mode)

        error = refused_by(alice())

        assert error is not None, "the call went through"
        assert error.threshold == 0.0

    @BOTH_FAIL_MODES
    def test_the_block_holds_after_a_restart(self, fail_mode, department_snapshot_dir, fetch_env):
        monkeypatch, _ = fetch_env
        monkeypatch.setenv("REVENIUM_TEAM_ID", "team-snapshot")
        monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
        monkeypatch.delenv("REVENIUM_BYPASS", raising=False)
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", fail_mode)
        monkeypatch.setattr(enforcement, "_ensure_poller_running", lambda: None)
        rule, person = department_case()
        stub_get(monkeypatch, [make_response(200, json_body=payload([rule], person))])
        enforcement._refresh_cache()
        for name, empty in (("_cached_rules", []), ("_cached_org_unit_blocks", {}),
                            ("_cached_org_unit_block_balances", {}), ("_cached_org_unit_candidates", {}),
                            ("_cache_initialized", False), ("_disk_load_attempted", False)):
            monkeypatch.setattr(enforcement, name, empty)

        error = refused_by(alice())

        assert error is not None, "the call went through"
        assert error.rule_id == RULE_ID

    @BOTH_FAIL_MODES
    @pytest.mark.parametrize("recovery", ["amount_raised", "person_not_listed", "no_rules"])
    def test_the_block_lasts_until_a_read_succeeds(self, fail_mode, recovery, department_cache, fetch_env):
        monkeypatch, _ = fetch_env
        monkeypatch.delenv("REVENIUM_CACHE_DIR", raising=False)
        department_cache([])
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", fail_mode)
        rule, person = department_case()
        success = {
            "amount_raised": make_response(200, json_body=payload([rule], candidate(threshold=50))),
            "person_not_listed": make_response(200, json_body={"rules": [rule]}),
            "no_rules": make_response(204),
        }[recovery]
        stub = stub_get(monkeypatch, [
            make_response(200, json_body=payload([rule], person)), make_response(403), success])

        def read():
            monkeypatch.setattr(enforcement, "_refresh_cooldown_until", 0.0)
            enforcement._refresh_cache()

        read()
        read()
        assert stub.calls == 2
        assert refused_by(alice()) is not None, "the call went through after the failed read"

        read()
        assert stub.calls == 3
        assert refused_by(alice()) is None

    @BOTH_FAIL_MODES
    @pytest.mark.parametrize("cache_age", ["fresh", "stale"])
    def test_every_call_is_refused_without_a_request(self, fail_mode, cache_age, department_cache, fetch_env):
        monkeypatch, _ = fetch_env
        rule, person = department_case()
        seed(department_cache, [rule], person)
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", fail_mode)
        if cache_age == "stale":
            monkeypatch.setattr(enforcement, "_cache_timestamp", stale_cache_timestamp())
        stub = stub_get(monkeypatch, [make_response(200)])

        for _ in range(3):
            assert refused_by(alice()) is not None, "the call went through"

        assert stub.calls == 0

    def test_an_ended_cap_at_zero_is_chosen_over_an_ended_one_with_money(self, department_cache):
        seed(department_cache, [department_rule(), department_rule(OTHER_RULE_ID)],
             candidate(threshold=50), candidate(OTHER_RULE_ID, threshold=0))

        error = refused_by(alice())

        assert error is not None, "the call went through"
        assert error.rule_id == OTHER_RULE_ID


class TestWhatStillGoesThrough:

    @BOTH_FAIL_MODES
    @pytest.mark.parametrize("case", [department_case, named_people_case])
    def test_a_person_with_an_amount_above_zero_is_released(self, fail_mode, case, department_cache, monkeypatch):
        rule, person = case(threshold=50)
        seed(department_cache, [rule], person)
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", fail_mode)

        assert refused_by(alice()) is None

    def test_an_open_period_still_blocks(self, department_cache):
        seed(department_cache, [department_rule(windowEnd=PERIOD_OPEN)], candidate())

        assert refused_by(alice()) is not None

    @pytest.mark.parametrize("candidates", [[candidate(threshold=None)], []],
                             ids=["candidate_without_amount", "block_map_only"])
    def test_a_shared_limit_of_zero_is_not_a_person_at_zero(self, candidates, department_cache):
        seed(department_cache, [department_rule(threshold=0)], *candidates)

        assert refused_by(alice()) is None

    def test_a_cap_on_another_provider_does_not_block(self, department_cache):
        only_openai = [{"dimension": "PROVIDER", "operator": "IS", "value": "openai", "values": []}]
        seed(department_cache, [department_rule(filters=only_openai)], candidate())

        assert refused_by(alice(), model="claude-sonnet-4-5", provider="anthropic") is None

    @pytest.mark.parametrize("quiet", [{"shadowMode": True}, {"action": "WARN_ONLY"}],
                             ids=["shadow", "warn_only"])
    def test_an_ended_quiet_cap_at_zero_does_not_stand_before_a_live_block(self, quiet, department_cache):
        seed(department_cache,
             [department_rule(windowEnd=PERIOD_OPEN), department_rule(OTHER_RULE_ID, **quiet)],
             candidate(OTHER_RULE_ID), candidate(threshold=50))

        error = refused_by(alice())

        assert error is not None, "the call went through"
        assert error.rule_id == RULE_ID

    @pytest.mark.parametrize("quiet", [{"shadowMode": True}, {"action": "WARN_ONLY"}],
                             ids=["shadow", "warn_only"])
    def test_an_ended_quiet_cap_at_zero_alone_does_not_block(self, quiet, department_cache):
        seed(department_cache, [department_rule(**quiet)], candidate())

        assert refused_by(alice()) is None

    def test_a_person_named_only_by_subscriber_id_is_released(self, department_cache):
        """A known limit: the person's own amount is listed by email, so without one it is not found."""
        rule, person = named_people_case()
        seed(department_cache, [rule], person)

        assert refused_by({"subscriber": {"id": SUBSCRIBER_ID}}) is None


class TestAnEndedQuietCapAtZeroLogsNothing:
    """A $0 cap that would not block is passed over once its period ends, like any other ended cap."""

    @ENDED_QUIET_CASES
    def test_nothing_is_logged(self, tier, quiet, department_cache, caplog):
        seed(department_cache, [department_rule(**quiet)], dict(candidate(), tier=tier))
        caplog.set_level(logging.DEBUG, logger=enforcement.logger.name)

        refusals = [refused_by(alice()) for _ in range(3)]

        assert refusals == [None, None, None]
        assert [record.getMessage() for record in caplog.records] == []

    @ENDED_QUIET_CASES
    def test_the_next_caps_live_warning_is_still_logged(self, tier, quiet, department_cache, caplog):
        ended = department_rule(**quiet)
        live = department_rule(OTHER_RULE_ID, windowEnd=PERIOD_OPEN, breached=False)
        seed(department_cache, [ended, live], dict(candidate(), tier=tier),
             dict(candidate(OTHER_RULE_ID, threshold=100), tier="WARN", balance=90.0))
        caplog.set_level(logging.DEBUG, logger=enforcement.logger.name)

        assert refused_by(alice()) is None
        assert [record.getMessage() for record in caplog.records] == [
            "Approaching the Revenium department budget enforced by rule Department cap 2 "
            "(90.00 of 100.00 spent); calls are blocked once the threshold is crossed"
        ]
