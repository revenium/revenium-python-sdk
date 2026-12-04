"""A limit whose spend Revenium could not read is judged by the mark the server puts on it.

BACK-6693. When the platform cannot read a rule's spend it keeps serving the
rule with ``spendUnread: true`` and, when it still holds an earlier figure,
``spendReadAt``: the time that figure was read. ``currentValue`` and
``breached`` are then the held figure judged against the current limit, or
``0`` and ``false`` when there is no figure at all. During the first two
minutes of a failed read, and whenever the platform's mark is switched off, the
rule carries ``spendReadAt`` alone and is judged exactly as before.

What is pinned here:

1. A marked limit whose last-read figure is over the limit still blocks, in
   either fail mode, with the usual message, and ``spend_read_at`` says when
   that figure was read. An unmarked block has ``spend_read_at`` ``None``.
2. A per-person limit's rows are read afresh on every request, so a caller's
   own figure is current: a block on it has ``spend_read_at`` ``None``, and
   while the limit holds a figure a caller whose own row is under the limit is
   never refused as unread. With no figure at all the rows may have been
   counted under another scope, so they settle nothing.
3. With ``REVENIUM_CB_FAIL_MODE=closed`` a marked BLOCK limit that covers the
   call and is not known to be over refuses it, with its own message, no
   balance and no deny message. A per-person limit refuses only a call that
   names a subscriber, and only when it has no rows or no figure at all.
4. In the default fail-open mode the same calls go through.
5. The mark is the ``spendUnread: true`` flag alone. Under fail closed nothing
   it does not make unknown is refused: the grace shape, a warn-only or
   shadow-mode limit, an ended window, a limit whose filters leave the call
   out, and a department budget, whose caller the SDK cannot place.
6. A limit known to be over, in ``rules`` or in ``lockedRules``, is reported
   before any unread refusal.
"""
import pytest

from revenium_middleware._core import enforcement
from revenium_middleware._core.exceptions import BudgetExceededError

RULE_ID = 5120
RULE_NAME = "Team monthly cap"
OTHER_RULE_ID = 5121
OTHER_RULE_NAME = "Agent daily cap"
LOCKED_RULE_ID = 5122
LOCKED_RULE_NAME = "Mobile team daily limit"
DEPARTMENT_RULE_ID = 5123
DEPARTMENT_RULE_NAME = "Engineering monthly budget"
THRESHOLD = 1000.0
READ_AT = "2026-11-28T14:05:00Z"
RESETS_AT = "2026-12-01T00:00:00Z"
DENY_TEXT = "Ask finance for more budget."
CALLER_EMAIL = "caller@example.test"
OPEN_WINDOW = "2999-01-31T23:59:59.999999999Z"
ENDED_WINDOW = "2000-01-31T23:59:59.999999999Z"

UNREAD_REFUSAL = (
    f"Request blocked by Revenium enforcement rule: {RULE_NAME}. "
    "Its spend could not be read and REVENIUM_CB_FAIL_MODE=closed."
)
_ABSENT = object()


def rule(current_value=400.0, breached=False, spend_unread=True, spend_read_at=READ_AT, **overrides):
    """A pooled BLOCK limit with an open window, marked unread unless told otherwise."""
    built = {
        "ruleId": RULE_ID,
        "name": RULE_NAME,
        "metricType": "TOTAL_COST",
        "threshold": THRESHOLD,
        "currentValue": current_value,
        "percentUsed": None,
        "periodType": "MONTHLY",
        "windowEnd": OPEN_WINDOW,
        "resetsAt": RESETS_AT,
        "action": "BLOCK",
        "breached": breached,
        "shadowMode": False,
        "denyMessage": DENY_TEXT,
    }
    if spend_unread is not _ABSENT:
        built["spendUnread"] = spend_unread
    if spend_read_at is not _ABSENT:
        built["spendReadAt"] = spend_read_at
    built.update(overrides)
    return built


def no_figure_rule(**overrides):
    """A marked limit the platform holds no earlier figure for."""
    return rule(current_value=0.0, spend_read_at=_ABSENT, **overrides)


def unmarked_rule(**overrides):
    return rule(spend_unread=_ABSENT, spend_read_at=_ABSENT, **overrides)


def entry(current_value, breached, group_value=CALLER_EMAIL):
    return {
        "groupValue": group_value,
        "displayName": group_value,
        "currentValue": current_value,
        "usagePercent": current_value / THRESHOLD,
        "breached": breached,
    }


def per_person_rule(entries, **overrides):
    """A ``groupBy=SUBSCRIBER`` limit whose rows judge each person."""
    return rule(groupBy="SUBSCRIBER", groupBreakdown=entries, **overrides)


def department_rule(**overrides):
    shape = {"ruleId": DEPARTMENT_RULE_ID, "name": DEPARTMENT_RULE_NAME, "groupBy": "DEPARTMENT"}
    shape.update(overrides)
    return rule(**shape)


def locked_rule(**overrides):
    """A breached ``LockedEnforcementRule``: no figure and no mark, as the scoped read sends it."""
    built = {
        "ruleId": LOCKED_RULE_ID,
        "name": LOCKED_RULE_NAME,
        "metricType": "TOTAL_COST",
        "threshold": 750.0,
        "periodType": "DAILY",
        "windowEnd": OPEN_WINDOW,
        "action": "BLOCK",
        "shadowMode": False,
        "groupBy": "SUBSCRIBER",
        "filters": [],
        "departmentId": 20,
        "breached": True,
        "warnBreached": False,
    }
    built.update(overrides)
    return built


def named_caller():
    return {"subscriber": {"email": CALLER_EMAIL}}


def unnamed_caller():
    return {}


@pytest.fixture()
def fail_closed(monkeypatch):
    monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", "closed")


def _set_fail_mode(monkeypatch, mode):
    if mode == "closed":
        monkeypatch.setenv("REVENIUM_CB_FAIL_MODE", "closed")
    else:
        monkeypatch.delenv("REVENIUM_CB_FAIL_MODE", raising=False)


_HELD_OVER_BLOCKS = [
    pytest.param(rule(current_value=1200.0, breached=True), named_caller(), READ_AT,
                 id="pooled-held-over"),
    pytest.param(per_person_rule([entry(1200.0, True)]), named_caller(), None,
                 id="per-person-own-row-over"),
    pytest.param(unmarked_rule(current_value=1200.0, breached=True), named_caller(), None,
                 id="unmarked-over"),
    pytest.param(rule(current_value=1200.0, breached=True, spend_unread=_ABSENT), named_caller(), None,
                 id="grace-over"),
]


@pytest.mark.parametrize("mode", ["open", "closed"])
@pytest.mark.parametrize("cached_rule, metadata, expected_read_at", _HELD_OVER_BLOCKS)
def test_a_limit_known_to_be_over_blocks_and_says_when_its_figure_was_read(
        department_cache, monkeypatch, mode, cached_rule, metadata, expected_read_at):
    department_cache([cached_rule])
    _set_fail_mode(monkeypatch, mode)

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(metadata)

    error = excinfo.value
    assert error.message == f"Request blocked by Revenium enforcement rule: {RULE_NAME}. {DENY_TEXT}"
    assert error.current_value == 1200.0
    assert error.spend_read_at == expected_read_at


_UNREAD_NOT_KNOWN_OVER = [
    pytest.param(no_figure_rule(), named_caller(), None, id="pooled-no-figure"),
    pytest.param(rule(current_value=400.0), named_caller(), READ_AT, id="pooled-held-under"),
    pytest.param(per_person_rule([]), named_caller(), None, id="per-person-no-rows-caller-named"),
    pytest.param(per_person_rule([entry(400.0, False)], spend_read_at=_ABSENT, currentValue=0.0),
                 named_caller(), None, id="per-person-no-figure-caller-named"),
]


@pytest.mark.parametrize("cached_rule, metadata, expected_read_at", _UNREAD_NOT_KNOWN_OVER)
def test_fail_closed_refuses_a_marked_limit_not_known_to_be_over(
        department_cache, monkeypatch, cached_rule, metadata, expected_read_at):
    department_cache([cached_rule])
    _set_fail_mode(monkeypatch, "closed")

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(metadata)

    error = excinfo.value
    assert error.message == UNREAD_REFUSAL
    assert error.rule_name == RULE_NAME
    assert error.rule_id == RULE_ID
    assert error.threshold == THRESHOLD
    assert error.resets_at == RESETS_AT
    assert error.current_value is None
    assert error.deny_message is None
    assert error.spend_read_at == expected_read_at


@pytest.mark.parametrize("cached_rule, metadata, expected_read_at", _UNREAD_NOT_KNOWN_OVER)
def test_fail_open_lets_a_marked_limit_not_known_to_be_over_through(
        department_cache, cached_rule, metadata, expected_read_at):
    department_cache([cached_rule])

    enforcement.check_enforcement(metadata)


_NEVER_REFUSED_AS_UNREAD = [
    pytest.param(rule(spend_unread=_ABSENT), named_caller(), {}, id="grace-shape"),
    pytest.param(rule(spend_unread=False), named_caller(), {}, id="mark-false"),
    pytest.param(rule(spend_unread="true"), named_caller(), {}, id="mark-not-a-boolean"),
    pytest.param(rule(action="WARN_ONLY"), named_caller(), {}, id="warn-only"),
    pytest.param(rule(shadowMode=True), named_caller(), {}, id="shadow-mode"),
    pytest.param(rule(windowEnd=ENDED_WINDOW), named_caller(), {}, id="window-ended"),
    pytest.param(rule(filters=[{"dimension": "MODEL", "operator": "IS", "value": "gpt-4o"}]),
                 named_caller(), {"model": "claude-sonnet"}, id="filters-leave-the-call-out"),
    pytest.param(department_rule(), named_caller(), {}, id="department-budget"),
    pytest.param(department_rule(groupBy=None, departmentId=20), named_caller(), {},
                 id="department-scoped-cap"),
    pytest.param(per_person_rule([entry(400.0, False)]), named_caller(), {},
                 id="per-person-held-own-row-under"),
    pytest.param(per_person_rule([]), unnamed_caller(), {}, id="per-person-no-rows-call-names-nobody"),
    pytest.param(no_figure_rule(groupBy="SUBSCRIBER", groupBreakdown=[]), unnamed_caller(), {},
                 id="per-person-no-figure-call-names-nobody"),
]


@pytest.mark.parametrize("cached_rule, metadata, call", _NEVER_REFUSED_AS_UNREAD)
def test_fail_closed_never_refuses_a_call_the_mark_leaves_judged(
        department_cache, fail_closed, cached_rule, metadata, call):
    department_cache([cached_rule])

    enforcement.check_enforcement(metadata, **call)


def test_a_limit_known_to_be_over_is_reported_before_an_unread_refusal(department_cache, fail_closed):
    over = unmarked_rule(ruleId=OTHER_RULE_ID, name=OTHER_RULE_NAME, current_value=1200.0, breached=True)
    department_cache([rule(), over])

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(named_caller())

    assert excinfo.value.rule_id == OTHER_RULE_ID
    assert excinfo.value.message == (
        f"Request blocked by Revenium enforcement rule: {OTHER_RULE_NAME}. {DENY_TEXT}")


def test_a_breached_locked_rule_is_reported_before_an_unread_refusal(department_cache, fail_closed):
    department_cache([rule()], locked_rules=[locked_rule()])

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(unnamed_caller())

    assert excinfo.value.rule_id == LOCKED_RULE_ID
    assert excinfo.value.spend_read_at is None


def test_a_department_block_on_a_marked_rule_says_when_its_figure_was_read(department_cache):
    """Pins the SDK side ahead of the platform marking department budgets.

    The platform does not mark a department budget yet. Once it does, a
    department block on a marked rule must say how old the rule's figure is.
    """
    department_cache(
        [department_rule(current_value=1450.0, breached=True)],
        blocks={CALLER_EMAIL: DEPARTMENT_RULE_ID},
        balances={CALLER_EMAIL: 1450.0},
    )

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(named_caller())

    assert excinfo.value.rule_id == DEPARTMENT_RULE_ID
    assert excinfo.value.spend_read_at == READ_AT


def test_an_unmarked_department_block_has_no_read_time(department_cache):
    department_cache(
        [department_rule(current_value=1450.0, breached=True, spendUnread=None, spendReadAt=None)],
        blocks={CALLER_EMAIL: DEPARTMENT_RULE_ID},
        balances={CALLER_EMAIL: 1450.0},
    )

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(named_caller())

    assert excinfo.value.spend_read_at is None


def test_a_block_raised_by_hand_has_no_read_time():
    assert BudgetExceededError("blocked").spend_read_at is None


@pytest.mark.parametrize("raw, expected", [
    pytest.param("  2026-11-28T14:05:00Z ", READ_AT, id="trimmed"),
    pytest.param("   ", None, id="blank"),
    pytest.param(1764338700, None, id="not-text"),
])
def test_the_read_time_is_reported_as_the_server_wrote_it_or_not_at_all(
        department_cache, raw, expected):
    department_cache([rule(current_value=1200.0, breached=True, spend_read_at=raw)])

    with pytest.raises(BudgetExceededError) as excinfo:
        enforcement.check_enforcement(named_caller())

    assert excinfo.value.spend_read_at == expected

