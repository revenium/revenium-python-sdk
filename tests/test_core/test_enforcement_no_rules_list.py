"""A successful rules reply that holds no list of rules counts as a failed refresh."""

import pytest

from no_list_replies import NO_LIST_REPLIES, OVER_LIMIT
from revenium_middleware._core import enforcement
from revenium_middleware._core.exceptions import BudgetExceededError

from .conftest import make_response, stub_get

BOB = {"subscriber": {"email": "bob@example.com"}}
MAPS_ONLY = {"departmentBudgetBlocks": {"bob@example.com": 99}}
UNREAD_LIMIT = {**OVER_LIMIT, "breached": False, "spendUnread": True}

every_no_list_reply = pytest.mark.parametrize(
    "body", NO_LIST_REPLIES.values(), ids=NO_LIST_REPLIES.keys()
)
every_no_list_reply_and_maps_only = pytest.mark.parametrize(
    "body", [*NO_LIST_REPLIES.values(), MAPS_ONLY], ids=[*NO_LIST_REPLIES, "maps-only"]
)


class _WakeupThatNeverWaits:
    """Lets the poller run ``rounds`` refreshes back to back, each free of the last one's backoff."""

    def __init__(self, rounds):
        self._rounds_left = rounds

    def wait(self, _seconds):
        enforcement._refresh_cooldown_until = 0.0
        self._rounds_left -= 1
        if self._rounds_left == 0:
            enforcement._stop_event.set()

    def set(self):
        pass

    def clear(self):
        pass


@every_no_list_reply_and_maps_only
def test_the_loaded_limits_and_the_saved_copy_stay(
    refresh_rules, department_snapshot_dir, revenium_warnings, caplog, body
):
    refresh_rules({"rules": [OVER_LIMIT]})
    saved = {path.name: path.read_bytes() for path in department_snapshot_dir.iterdir()}

    refresh_rules(body)

    with pytest.raises(BudgetExceededError) as refusal:
        enforcement.check_enforcement(BOB)
    assert refusal.value.rule_name == "limit-1"
    assert saved
    assert {
        path.name: path.read_bytes() for path in department_snapshot_dir.iterdir()
    } == saved
    assert enforcement._refresh_is_on_cooldown()
    assert len(revenium_warnings("holds no list of rules")) == 1
    assert len(revenium_warnings("could not be refreshed")) == 1
    assert [
        record.rules_type
        for record in caplog.records
        if "holds no list of rules" in record.getMessage()
    ] == [type(body.get("rules")).__name__]


@every_no_list_reply_and_maps_only
def test_nothing_loaded_lets_calls_through_by_default(refresh_rules, body):
    refresh_rules(body)

    enforcement.check_enforcement(BOB)


@every_no_list_reply_and_maps_only
def test_nothing_loaded_refuses_calls_when_failing_closed(
    refresh_rules, monkeypatch, body
):
    monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", "closed")
    refresh_rules(body)

    with pytest.raises(BudgetExceededError, match="cache is uninitialized"):
        enforcement.check_enforcement(BOB)


def test_a_valid_empty_list_still_clears_the_limits(refresh_rules, revenium_warnings):
    refresh_rules({"rules": [OVER_LIMIT]}, {"rules": []})

    enforcement.check_enforcement(BOB)
    assert revenium_warnings() == []


@every_no_list_reply
def test_a_limit_whose_spend_is_unread_keeps_refusing_when_failing_closed(
    refresh_rules, monkeypatch, body
):
    monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", "closed")
    refresh_rules({"rules": [UNREAD_LIMIT]}, body)

    with pytest.raises(BudgetExceededError, match="Its spend could not be read"):
        enforcement.check_enforcement(BOB)


def test_the_poller_survives_the_reply_and_installs_the_next_good_one(
    refresh_rules, monkeypatch
):
    stub = stub_get(
        monkeypatch,
        [
            make_response(200, json_body={"rules": None}),
            make_response(200, json_body={"rules": [OVER_LIMIT]}),
        ],
    )
    monkeypatch.setattr(enforcement, "_poll_wakeup", _WakeupThatNeverWaits(rounds=2))

    enforcement._poll_loop()

    assert stub.calls == 2
    with pytest.raises(BudgetExceededError):
        enforcement.check_enforcement(BOB)


@every_no_list_reply
def test_an_inspection_read_says_it_could_not_be_completed(
    refresh_rules, monkeypatch, body
):
    stub_get(monkeypatch, [make_response(200, json_body=body)])

    assert enforcement.fetch_enforcement_rule("7") is None
    assert enforcement.fetch_advisory_budgets() is None
