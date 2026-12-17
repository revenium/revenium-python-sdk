"""A 429 on the rule fetch must not be retried earlier than the server allowed.

The enforcement fetch used to hand ``Retry-After`` to the same constant that
caps its own exponential backoff, so a server asking for 30 s was truncated to
8 s and retried at 8 s -- the one thing a 429 asks a client not to do. The
bound is now a give-up threshold, not a ``min()`` on the wait, and it has three
parts:

* a ``Retry-After`` that fits the remaining budget is waited out in full, then
  retried;
* the bound is a budget for the whole ``_fetch_rules`` call, so a server
  repeating an in-bound interval cannot park a reader for a multiple of it;
* a ``Retry-After`` that does not fit is neither waited out nor retried. The
  fetch records a cooldown for the interval instead -- capped by a sanity
  ceiling so one absurd header cannot suppress refreshes for hours -- so the
  server's request is still honoured, and fails open on the cached rules: one
  control-plane request while throttled, not one per customer request.

The bound follows the path shape. The rules refresh runs only on the poller
thread (BACK-3917), where a wait parks nobody, so it gets the metering
clients' 60 s; the inspection reads still run on their caller's thread and
keep 20 s. See ``docs/conventions/retry-after.md`` for the numbers in every
SDK.
"""
import datetime
import threading
from email.utils import format_datetime

import pytest

from revenium_middleware._core import enforcement

from .conftest import FakeClock, make_response, stale_cache_timestamp, stub_get, stub_get_and_post


def throttled(retry_after):
    """A 429 asking for ``retry_after`` seconds."""
    return make_response(429, headers={"Retry-After": str(retry_after)})


class TestHonoursTheFullIntervalWithinTheBound:
    """Within the bound the server's number is used as sent, never truncated."""

    def test_retry_after_5s_waits_the_full_5s_then_retries(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [
            throttled(5),
            make_response(200, json_body={"rules": [{"ruleId": 1}]}),
        ])

        fetched = enforcement._fetch_rules()

        assert sleeps == [5.0]
        assert stub.calls == 2
        assert fetched.rules == [{"ruleId": 1}]

    def test_a_wait_longer_than_the_backoff_cap_is_still_honoured_in_full(self, fetch_env):
        """The regression itself: 15 s used to be truncated to the 8 s backoff cap."""
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(15), make_response(200)])

        enforcement._fetch_rules()

        assert sleeps == [15.0]
        assert stub.calls == 2

    def test_the_bound_itself_is_honoured_not_given_up_on(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        bound = enforcement._REFRESH_RETRY_AFTER_GIVE_UP_SECONDS
        stub_get(monkeypatch, [throttled(int(bound)), make_response(200)])

        enforcement._fetch_rules()

        assert sleeps == [bound]


class TestTheBoundIsABudgetForTheWholeCall:
    """The bound limits the total wait per fetch, not each response separately."""

    def test_four_in_bound_intervals_do_not_park_the_reader_for_four_bounds(self, fetch_env):
        """A per-response threshold let ``Retry-After: 20`` x4 sleep 80 s."""
        monkeypatch, sleeps = fetch_env
        bound = enforcement._REFRESH_RETRY_AFTER_GIVE_UP_SECONDS
        stub = stub_get(monkeypatch, [throttled(int(bound))] * 10)

        assert enforcement._fetch_rules() is None
        assert sum(sleeps) <= bound
        assert sleeps == [bound]  # the first is affordable, the second is not
        assert stub.calls == 2

    def test_the_budget_is_spent_across_attempts_then_gives_up(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(25)] * 10)

        assert enforcement._fetch_rules() is None
        # 25 + 25 fits in 60; the third 25 does not fit the remaining 10, and
        # is not truncated to 10 either -- the fetch gives up instead.
        assert sleeps == [25.0, 25.0]
        assert sum(sleeps) <= enforcement._REFRESH_RETRY_AFTER_GIVE_UP_SECONDS
        assert stub.calls == 3

    def test_our_own_backoff_does_not_spend_the_servers_budget(self, fetch_env):
        """A 503 with no header costs us backoff, not the caller's Retry-After allowance."""
        monkeypatch, sleeps = fetch_env
        stub_get(monkeypatch, [make_response(503), make_response(503), throttled(20),
                               make_response(200)])

        enforcement._fetch_rules()

        # Two backoff waits, then the full 20 s the server asked for.
        assert sleeps[-1] == 20.0
        assert len(sleeps) == 3


class TestGivesUpBeyondTheBound:
    """Beyond the bound: no wait, no retry, previous cache left in force."""

    def test_retry_after_120s_produces_no_sleep_and_no_retry(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(120)] * 10)

        fetched = enforcement._fetch_rules()

        assert sleeps == []
        assert stub.calls == 1
        assert fetched is None  # fail open: the caller keeps the previous cache

    def test_an_http_date_beyond_the_bound_also_gives_up(self, fetch_env):
        """Both RFC 9110 forms are parsed, so both reach the give-up threshold."""
        monkeypatch, sleeps = fetch_env
        when = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=300)
        stub = stub_get(monkeypatch, [
            make_response(429, headers={"Retry-After": format_datetime(when, usegmt=True)}),
        ] * 10)

        assert enforcement._fetch_rules() is None
        assert sleeps == []
        assert stub.calls == 1

    def test_giving_up_leaves_the_cached_rules_untouched(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [throttled(120)] * 10)
        monkeypatch.setattr(enforcement, "_cached_rules", [{"ruleId": 7777}])
        monkeypatch.setattr(enforcement, "_cached_org_unit_blocks", {"keep@me.test": 7777})

        enforcement._refresh_cache()

        assert enforcement._cached_rules == [{"ruleId": 7777}]
        assert enforcement._cached_org_unit_blocks == {"keep@me.test": 7777}


class TestGivingUpStartsACooldown:
    """Declining to wait is only half of honouring the header.

    Without a cooldown the cache is still stale on the next customer request,
    which wakes the poller into another refresh and another control-plane
    request -- one per customer request for as long as the throttling lasts.
    """

    @pytest.fixture()
    def clocked(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        clock = FakeClock()
        monkeypatch.setattr(enforcement, "time", clock)
        monkeypatch.setattr(enforcement, "_cached_rules", [{"ruleId": 1, "breached": False}])
        monkeypatch.setattr(enforcement, "_cached_org_unit_blocks", {})
        monkeypatch.setattr(enforcement, "_cache_initialized", True)
        monkeypatch.setattr(enforcement, "_cache_timestamp", stale_cache_timestamp())
        return monkeypatch, sleeps, clock

    def test_fifty_customer_requests_inside_the_window_make_one_control_plane_request(self, clocked):
        monkeypatch, sleeps, clock = clocked
        stub = stub_get(monkeypatch, [throttled(120), make_response(200, json_body={"rules": []})])
        enforcement._refresh_cache()
        enforcement._poll_wakeup.clear()

        for _ in range(50):
            cached = enforcement._get_rules()
            assert cached.rules == [{"ruleId": 1, "breached": False}]  # cached rules serve every one
            assert cached.initialized is True
            assert not enforcement._poll_wakeup.is_set(), "a request asked for a refresh inside the window"
            enforcement._refresh_cache()

        assert stub.calls == 1, "the cooldown did not suppress the refresh"
        assert sleeps == [], "the fetch waited on a 429 it could not honour"

    def test_the_next_request_after_the_deadline_refreshes(self, clocked):
        monkeypatch, sleeps, clock = clocked
        stub = stub_get(monkeypatch, [
            throttled(120),
            make_response(200, json_body={"rules": [{"ruleId": 2}]}),
        ])

        enforcement._refresh_cache()
        assert stub.calls == 1

        clock.advance(119)
        enforcement._refresh_cache()
        assert stub.calls == 1, "refreshed before the interval the server asked for"

        clock.advance(2)  # now past now+120
        enforcement._refresh_cache()
        rules = enforcement._get_rules().rules

        assert stub.calls == 2
        assert rules == [{"ruleId": 2}]
        assert sleeps == []

    def test_the_background_poller_also_waits_out_the_interval(self, clocked):
        """The poll interval is shorter than a long Retry-After; it must not race it."""
        monkeypatch, _sleeps, clock = clocked
        stub = stub_get(monkeypatch, [throttled(120), make_response(200)])

        enforcement._refresh_cache()
        assert stub.calls == 1

        clock.advance(60)  # one poll interval
        enforcement._refresh_cache()

        assert stub.calls == 1

    def test_an_absurd_retry_after_cannot_suppress_refreshes_for_hours(self, clocked):
        """The ceiling bounds the cooldown, and nothing waits inside the window.

        ``Retry-After: 999999`` is malformed in practice. Honouring it literally
        would leave the cached limits unrefreshed for eleven days on the
        strength of one response, so the cooldown is clamped -- which is not
        the forbidden ``min()`` on a wait: the fetch has already given up, so
        no caller is parked and no request goes out early.
        """
        monkeypatch, sleeps, clock = clocked
        ceiling = enforcement._REFRESH_COOLDOWN_CEILING_SECONDS
        stub = stub_get(monkeypatch, [
            throttled(999999),
            make_response(200, json_body={"rules": [{"ruleId": 3}]}),
        ])

        enforcement._refresh_cache()
        assert stub.calls == 1
        assert sleeps == []

        clock.advance(ceiling - 1)
        enforcement._refresh_cache()
        assert stub.calls == 1, "refreshed before the ceiling elapsed"

        clock.advance(2)
        enforcement._refresh_cache()
        rules = enforcement._get_rules().rules

        assert stub.calls == 2, "the ceiling did not release the cooldown"
        assert rules == [{"ruleId": 3}]
        assert sleeps == [], "the ceiling must bound a cooldown, never park a caller"

    def test_a_longer_cooldown_is_not_shortened_by_a_later_one(self, clocked):
        monkeypatch, _sleeps, clock = clocked
        monkeypatch.setattr(enforcement, "_refresh_cooldown_until", clock.monotonic() + 300)
        stub = stub_get(monkeypatch, [throttled(30), make_response(200)])

        clock.advance(60)
        enforcement._refresh_cache()

        assert stub.calls == 0, "a shorter Retry-After cut a longer cooldown short"


class TestPathShapeAndBound:
    """One test pinning both halves of the decision, for each path.

    Shape: BACKGROUND for the rules refresh. ``_get_rules`` never refreshes on
    the caller's thread; it wakes the poller, which refreshes on its own
    (BACK-3917). A Retry-After wait there parks nobody, so the refresh gets the
    60 s the metering clients use. The inspection reads still run on their
    caller's thread and keep 20 s.

    If the refresh ever moves back onto a caller's thread, this is the test
    that has to change, and ``docs/conventions/retry-after.md`` with it.
    """

    def test_refresh_bound_is_60s_because_the_refresh_runs_on_the_poller(self, fetch_env):
        monkeypatch, _ = fetch_env

        assert enforcement._REFRESH_RETRY_AFTER_GIVE_UP_SECONDS == 60.0
        assert enforcement._INSPECTION_RETRY_AFTER_GIVE_UP_SECONDS == 20.0
        # A server-supplied give-up threshold and a cap on the backoff we chose
        # ourselves are two different decisions, so they stay two constants.
        assert enforcement._REFRESH_RETRY_AFTER_GIVE_UP_SECONDS != enforcement._FETCH_BACKOFF_CAP

        caller = threading.current_thread()
        refreshed_on = []
        refreshed = threading.Event()

        def record_refresh():
            refreshed_on.append(threading.current_thread())
            refreshed.set()

        monkeypatch.setattr(enforcement, "_refresh_cache", record_refresh)
        monkeypatch.setattr(enforcement, "_cache_timestamp", stale_cache_timestamp())

        enforcement._get_rules()
        assert refreshed_on == [], "the refresh ran on the caller's thread"

        enforcement._ensure_poller_running()
        assert refreshed.wait(2)
        assert caller not in refreshed_on
        assert refreshed_on[0].name == "revenium-enforcement-poll"


class TestNoCustomerRequestIsHarmedWhenTheFetchGivesUp:
    """Giving up is a fail-open, and the cached verdict stays authoritative."""

    @pytest.fixture(autouse=True)
    def seeded_cache(self, fetch_env):
        monkeypatch, _ = fetch_env
        monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
        monkeypatch.delenv("REVENIUM_BYPASS", raising=False)
        monkeypatch.delenv("REVENIUM_CB_FAIL_MODE", raising=False)
        # Keep the seeded cache: no disk snapshot load, and no background
        # poller racing the assertions.
        monkeypatch.setattr(enforcement, "_disk_load_attempted", True)
        monkeypatch.setattr(enforcement, "_ensure_poller_running", lambda: None)
        monkeypatch.setattr(enforcement, "_cached_org_unit_blocks", {})
        monkeypatch.setattr(enforcement, "_cache_initialized", True)
        monkeypatch.setattr(enforcement, "_cache_timestamp", stale_cache_timestamp())
        return monkeypatch

    def test_a_stale_cache_and_a_120s_retry_after_still_lets_the_request_through(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(120)] * 10)
        monkeypatch.setattr(enforcement, "_cached_rules", [{"ruleId": 1, "breached": False}])

        enforcement._refresh_cache()
        enforcement.check_enforcement({"organizationName": "AcmeCorp"})  # must not raise

        assert sleeps == [], "a customer request was parked waiting on a 429"
        assert stub.calls == 1, "the fetch retried past a Retry-After it could not honour"

    def test_a_tripped_cached_rule_still_blocks_after_the_fetch_gives_up(self, fetch_env):
        """Failing open means keeping the cached rules, not stopping enforcement."""
        monkeypatch, sleeps = fetch_env
        stub_get(monkeypatch, [throttled(120)] * 10)
        monkeypatch.setattr(enforcement, "_cached_rules", [{
            "ruleId": 1, "name": "Monthly cap", "breached": True, "currentValue": 120.0,
        }])

        enforcement._refresh_cache()
        with pytest.raises(enforcement.BudgetExceededError):
            enforcement.check_enforcement({"organizationName": "AcmeCorp"})

        assert sleeps == []

    def test_fifty_requests_while_throttled_stay_unblocked_and_unretried(self, fetch_env):
        """The cooldown must not turn into a fail-closed or a stalled caller."""
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(120)] * 10)
        monkeypatch.setattr(enforcement, "_cached_rules", [{"ruleId": 1, "breached": False}])

        for _ in range(50):
            enforcement.check_enforcement({"organizationName": "AcmeCorp"})  # must not raise
            enforcement._refresh_cache()

        assert stub.calls == 1
        assert sleeps == []


class TestTheRosterReadRidesTheSameRules:
    """BACK-3360: the roster is a second GET on the same origin, under the same rules.

    A bare ``httpx.get`` here would reintroduce exactly what FRONT-1682 fixed:
    an unguarded request against an origin that has already said how long to
    wait. The roster read therefore shares ``_get_enforcement`` with the rule
    fetch, so the give-up logic and the fail-open are one implementation
    rather than two that can drift. Its budget and its cooldown are the
    inspection ones, because it runs on its caller's thread.
    """

    def test_a_retry_after_inside_the_bound_is_waited_out_in_full(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [
            throttled(15),
            make_response(200, json_body={"rows": []}),
        ])

        roster = enforcement.fetch_enforcement_rule_roster("mN3xpQz")

        assert sleeps == [15.0]
        assert stub.calls == 2
        assert roster == {"rows": []}

    def test_a_retry_after_beyond_the_bound_neither_waits_nor_retries(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(120)] * 10)

        assert enforcement.fetch_enforcement_rule_roster("mN3xpQz") is None
        assert sleeps == []
        assert stub.calls == 1

    def test_the_budget_is_spent_across_the_whole_roster_read(self, fetch_env):
        """A server repeating an in-bound interval cannot park a reader per attempt."""
        monkeypatch, sleeps = fetch_env
        stub_get(monkeypatch, [throttled(8)] * 10)

        enforcement.fetch_enforcement_rule_roster("mN3xpQz")

        assert sum(sleeps) <= enforcement._INSPECTION_RETRY_AFTER_GIVE_UP_SECONDS

    def test_transient_failures_are_retried_then_fail_open_on_none(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub = stub_get(monkeypatch, [make_response(503)] * 10)

        assert enforcement.fetch_enforcement_rule_roster("mN3xpQz") is None
        assert stub.calls == enforcement._FETCH_MAX_ATTEMPTS


INSPECTION_READS = {
    "rule": lambda: enforcement.fetch_enforcement_rule("mN3xpQz"),
    "roster": lambda: enforcement.fetch_enforcement_rule_roster("mN3xpQz"),
    "coverage": lambda: enforcement.fetch_enforcement_coverage("tomas@acme.com"),
    "advisory": lambda: enforcement.fetch_advisory_budgets(),
    "blocked-people": lambda: enforcement.fetch_blocked_people(),
    "blocked-people-search": lambda: enforcement.search_blocked_people("dev"),
}
INSPECTED = {"rules": [{"ruleId": 3}]}


@pytest.mark.parametrize("read", list(INSPECTION_READS.values()), ids=list(INSPECTION_READS))
class TestAThrottledInspectionReadPausesInspectionReadsOnly:
    """An integrator's throttled read must not leave AI calls judged on stale rules (BACK-6908).

    Each inspection read that declines a Retry-After starts a cooldown of its
    own: later inspection reads wait it out, so a script looping over people
    cannot hammer a throttling server, while the rules refresh keeps its own
    schedule. Were the refresh paused instead, a cap raised meanwhile would
    keep refusing calls and a cap newly breached would not refuse them, for up
    to ``_REFRESH_COOLDOWN_CEILING_SECONDS``.
    """

    @pytest.fixture()
    def clocked(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        clock = FakeClock()
        monkeypatch.setattr(enforcement, "time", clock)
        monkeypatch.setattr(enforcement, "_cached_rules", [{"ruleId": 1, "breached": False}])
        monkeypatch.setattr(enforcement, "_cache_initialized", True)
        monkeypatch.setattr(enforcement, "_cache_timestamp", stale_cache_timestamp())
        return monkeypatch, sleeps, clock

    def test_the_rules_refresh_still_reads_the_rules(self, clocked, read):
        monkeypatch, sleeps, _ = clocked
        stub = stub_get_and_post(monkeypatch, [throttled(120), make_response(200, json_body=INSPECTED)])

        assert read() is None
        enforcement._refresh_cache()

        assert sleeps == []
        assert stub.calls == 2
        assert enforcement._refresh_is_on_cooldown() is False
        assert enforcement._get_rules().rules == INSPECTED["rules"]

    def test_the_next_inspection_read_inside_the_interval_sends_nothing(self, clocked, read):
        monkeypatch, _, clock = clocked
        stub = stub_get_and_post(monkeypatch, [throttled(120), make_response(200, json_body=INSPECTED)])
        read()

        clock.advance(119)
        assert read() is None
        assert stub.calls == 1

        clock.advance(2)
        read()
        assert stub.calls == 2

    def test_an_absurd_retry_after_pauses_inspection_reads_for_the_ceiling_only(self, clocked, read):
        monkeypatch, _, clock = clocked
        stub = stub_get_and_post(monkeypatch, [throttled(999999), make_response(200, json_body=INSPECTED)])
        read()

        clock.advance(enforcement._REFRESH_COOLDOWN_CEILING_SECONDS + 1)
        read()

        assert stub.calls == 2

    def test_a_rules_refresh_cooldown_does_not_pause_an_inspection_read(self, clocked, read):
        monkeypatch, _, clock = clocked
        monkeypatch.setattr(enforcement, "_refresh_cooldown_until", clock.monotonic() + 300)
        stub = stub_get_and_post(monkeypatch, [make_response(200, json_body=INSPECTED)])

        read()

        assert stub.calls == 1

    def test_another_team_is_not_paused_by_this_teams_interval(self, clocked, read):
        monkeypatch, _, _ = clocked
        stub = stub_get_and_post(monkeypatch, [throttled(120), make_response(200, json_body=INSPECTED)])
        read()

        monkeypatch.setenv("REVENIUM_TEAM_ID", "team-2")
        read()

        assert stub.calls == 2
