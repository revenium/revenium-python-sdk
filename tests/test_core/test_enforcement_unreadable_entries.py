"""An entry of a rules reply the SDK cannot read gets a warning and changes no verdict."""

import logging
import threading

import pytest

from no_list_replies import OVER_LIMIT
from revenium_middleware._core import enforcement, enforcement_readability
from revenium_middleware._core.exceptions import BudgetExceededError

BOB = {"subscriber": {"email": "bob@example.com"}}
AMY = {"subscriber": {"email": "amy@example.com"}}
LEFT_OUT = "<left out>"
UNREADABLE = "cannot read its"

READABLE_FIELDS = [
    {"action": "BLOCK"},
    {"action": " block "},
    {"action": None},
    {"action": LEFT_OUT},
    {"action": "WARN_ONLY"},
    {"action": "warn_only"},
    {"action": "THROTTLE"},
    {"action": "NOTIFY"},
    {"shadowMode": True},
    {"shadowMode": False},
    {"shadowMode": None},
    {"shadowMode": LEFT_OUT},
    {"shadowMode": 0},
    {"shadowMode": ""},
]
UNREADABLE_FIELDS = [
    ({"action": "PAUSE"}, "action"),
    ({"action": ""}, "action"),
    ({"action": 7}, "action"),
    ({"action": ["BLOCK"]}, "action"),
    ({"shadowMode": "false"}, "shadowMode"),
    ({"shadowMode": 1}, "shadowMode"),
]


def limit(rule_id, **overrides):
    """A limit nobody has crossed; ``LEFT_OUT`` as a value leaves the field out."""
    built = {
        **OVER_LIMIT,
        "ruleId": rule_id,
        "name": f"limit-{rule_id}",
        "breached": False,
        **overrides,
    }
    return {field: value for field, value in built.items() if value != LEFT_OUT}


def warning_for(name, rule_id, position, part, listed_in="rules"):
    return (
        f"Revenium enforcement rule {name} (id {rule_id}, entry {position} of {listed_in}): "
        f"this SDK version cannot read its {part}, so the SDK does not itself refuse calls by it. "
        "In some cases a department block Revenium reports for it still applies. "
        "Check for a newer revenium-python-sdk"
    )


def test_each_entry_is_named_once_across_refreshes_and_the_readable_limit_blocks(
    refresh_rules, revenium_warnings, caplog
):
    reply = {
        "rules": [
            OVER_LIMIT,
            "private text",
            limit(3, action="PAUSE"),
            limit(4, action=["BLOCK"]),
            limit(5, shadowMode="false"),
        ],
        "lockedRules": [limit(6, action="PAUSE")],
    }

    refresh_rules(reply, reply, reply)

    assert revenium_warnings(UNREADABLE) == [
        warning_for("unnamed", None, 2, "entry"),
        warning_for("limit-3", 3, 3, "action"),
        warning_for("limit-4", 4, 4, "action"),
        warning_for("limit-5", 5, 5, "shadowMode"),
        warning_for("limit-6", 6, 1, "action", listed_in="lockedRules"),
    ]
    assert [
        (record.listed_in, record.entry_position, record.unreadable_part)
        for record in caplog.records
        if "cannot read its" in record.getMessage()
    ] == [
        ("rules", 2, "entry"),
        ("rules", 3, "action"),
        ("rules", 4, "action"),
        ("rules", 5, "shadowMode"),
        ("lockedRules", 1, "action"),
    ]
    with pytest.raises(BudgetExceededError) as refusal:
        enforcement.check_enforcement({})
    assert refusal.value.rule_name == "limit-1"


@pytest.mark.parametrize("fields", READABLE_FIELDS, ids=repr)
def test_a_readable_limit_is_not_named(refresh_rules, revenium_warnings, fields):
    refresh_rules({"rules": [limit(3, **fields)]})

    assert revenium_warnings(UNREADABLE) == []


@pytest.mark.parametrize("fields, part", UNREADABLE_FIELDS, ids=repr)
def test_an_unreadable_limit_is_named_and_lets_the_call_through(
    refresh_rules, revenium_warnings, fields, part
):
    refresh_rules({"rules": [limit(3, breached=True, **fields)]})

    enforcement.check_enforcement({})
    assert revenium_warnings(UNREADABLE) == [warning_for("limit-3", 3, 1, part)]


def test_an_id_and_an_action_of_any_type_never_stop_the_refresh(
    refresh_rules, department_snapshot_dir, revenium_warnings
):
    reply = {"rules": [limit({"a": 1}, name="odd", action=["BLOCK"]), OVER_LIMIT]}

    refresh_rules(reply, reply)

    assert len(revenium_warnings(UNREADABLE)) == 1
    assert "entry 1 of rules" in revenium_warnings(UNREADABLE)[0]
    assert list(department_snapshot_dir.iterdir())
    with pytest.raises(BudgetExceededError) as refusal:
        enforcement.check_enforcement({})
    assert refusal.value.rule_name == "limit-1"


def test_a_guardrail_on_tool_calls_is_not_named(refresh_rules, revenium_warnings):
    refresh_rules({"rules": [limit(3, metricType="TOOL_COST", action="PAUSE")]})

    assert revenium_warnings(UNREADABLE) == []


def test_a_department_block_naming_an_unknown_action_still_lets_the_call_through(
    refresh_rules, revenium_warnings
):
    refresh_rules(
        {
            "rules": [limit(3, groupBy="DEPARTMENT", action="PAUSE", breached=True)],
            "departmentBudgetBlocks": {"bob@example.com": 3},
        }
    )

    enforcement.check_enforcement(BOB)

    assert enforcement._cached_org_unit_blocks == {"bob@example.com": 3}
    assert revenium_warnings(UNREADABLE) == [warning_for("limit-3", 3, 1, "action")]


def test_a_department_block_for_an_unreadable_locked_limit_still_refuses(
    refresh_rules, revenium_warnings
):
    refresh_rules(
        {
            "rules": [],
            "lockedRules": [limit(3, action="PAUSE")],
            "departmentBudgetBlocks": {"bob@example.com": 3},
        }
    )

    with pytest.raises(BudgetExceededError):
        enforcement.check_enforcement(BOB)
    assert revenium_warnings(UNREADABLE) == [
        warning_for("limit-3", 3, 1, "action", listed_in="lockedRules")
    ]


def test_an_entry_is_named_only_after_the_cache_lock_is_released(
    refresh_rules, monkeypatch
):
    lock_held = []
    logger = logging.getLogger("revenium_middleware._core.enforcement_readability")
    monkeypatch.setattr(
        logger,
        "filters",
        [lambda _record: lock_held.append(enforcement._cache_lock.locked()) or True],
    )

    refresh_rules({"rules": [limit(3, action="PAUSE")]})

    assert lock_held == [False]


def test_a_forked_child_is_not_left_a_warning_lock_its_parent_held(
    refresh_rules, revenium_warnings, monkeypatch
):
    held_by_a_parent_thread = threading.Lock()
    held_by_a_parent_thread.acquire()
    monkeypatch.setattr(
        enforcement_readability, "_warned_lock", held_by_a_parent_thread
    )

    enforcement_readability._forget_parent_warning_lock()

    assert not enforcement_readability._warned_lock.locked()
    refresh_rules({"rules": [limit(3, action="PAUSE")]})
    assert revenium_warnings(UNREADABLE) == [warning_for("limit-3", 3, 1, "action")]


def test_a_per_person_limit_is_judged_by_its_rows_whatever_its_own_flag_holds(
    refresh_rules, revenium_warnings
):
    rows = [
        {"groupValue": "bob@example.com", "currentValue": 2.5, "breached": True},
        {"groupValue": "amy@example.com", "currentValue": 0.5, "breached": False},
    ]
    refresh_rules(
        {
            "rules": [
                limit(3, groupBy="SUBSCRIBER", groupBreakdown=rows, breached="false")
            ]
        }
    )

    enforcement.check_enforcement(AMY)
    with pytest.raises(BudgetExceededError):
        enforcement.check_enforcement(BOB)
    assert revenium_warnings(UNREADABLE) == []


@pytest.mark.parametrize("listed_in", ["rules", "lockedRules"])
@pytest.mark.parametrize("flag", ["false", 1])
def test_a_crossed_flag_that_is_not_true_or_false_still_refuses(
    refresh_rules, revenium_warnings, listed_in, flag
):
    refresh_rules({"rules": [], listed_in: [limit(3, breached=flag)]})

    with pytest.raises(BudgetExceededError):
        enforcement.check_enforcement({})
    assert revenium_warnings(UNREADABLE) == []


def test_an_entry_is_named_again_once_it_has_been_readable(
    refresh_rules, revenium_warnings
):
    unknown = {"rules": [limit(3, action="PAUSE")]}

    refresh_rules(unknown, {"rules": [limit(3)]}, unknown)

    assert revenium_warnings(UNREADABLE) == [warning_for("limit-3", 3, 1, "action")] * 2


def test_a_restart_names_it_from_the_saved_copy_and_the_next_refresh_does_not_repeat_it(
    refresh_rules, department_snapshot_dir, revenium_warnings, caplog
):
    reply = {"rules": [limit(3, action="PAUSE")]}
    refresh_rules(reply)
    caplog.clear()
    with enforcement._cache_lock:
        enforcement._forget_cached_answer()

    enforcement.check_enforcement({})
    refresh_rules(reply)

    assert revenium_warnings(UNREADABLE) == [warning_for("limit-3", 3, 1, "action")]
