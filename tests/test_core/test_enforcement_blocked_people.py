"""Who a budget is blocking right now, read on demand (BACK-7502).

API 2.30.0 serves two blocked-people reads under the roster read's access rule
(``BlockedPeopleController.list`` and ``.search``):

* ``GET /v2/api/ai/enforcement-rules/{teamId}/blocked-people`` pages everyone
  blocked now, across the team or one department;
* ``POST /v2/api/ai/enforcement-rules/{teamId}/blocked-people/search`` says
  whether the people matching a name, email or subscriber id are blocked. The
  term travels in the JSON body, never in the address, and the server answers
  400 when the address carries a parameter.

``fetch_blocked_people`` and ``search_blocked_people`` are inspection reads like
``fetch_enforcement_coverage``: they run on the caller's thread under the
inspection Retry-After budget and the inspection reads' own cooldown, retry
once at the sibling address on a 404, are never cached, and return the
server's JSON as-is, or ``None`` for any other answer. The search term names a
person, so it never reaches a URL, a log line or an exception message.
"""
import logging

import httpx
import pytest

from revenium_middleware._core import enforcement, fetch_blocked_people, search_blocked_people

from .conftest import make_response, stub_get, stub_post
from .enforcement_stub_server import HEALTHY, EnforcementStub, point_enforcement_at

TERM = "tomas@acme.com"
BLOCKED_PEOPLE = {
    "status": "COMPUTED",
    "asOf": "2026-12-15T10:00:00Z",
    "covers": "TEAM",
    "blockingEveryone": [],
    "uncountedBudgets": [],
    "count": 1,
    "limit": 25,
    "offset": 0,
    "nextOffset": None,
    "people": [{"key": "p-1", "label": "Tomas", "email": TERM, "inDirectory": True, "blockedBy": []}],
}
SEARCH_ANSWER = {
    "status": "COMPUTED",
    "blockingEveryone": [],
    "people": [{"key": "p-1", "label": "Tomas", "email": TERM, "blocked": True, "blockedBy": []}],
    "hasMore": False,
    "exact": None,
}


def team_url():
    return enforcement._fetch_target().team_url


def answered(status, json_body=None, url=None, method="GET", headers=None):
    """A response whose request is the read that was sent, so a logged address is the real one."""
    request = httpx.Request(method, url or f"{team_url()}/blocked-people")
    if json_body is None:
        return httpx.Response(status, headers=headers or {}, request=request)
    return httpx.Response(status, headers=headers or {}, json=json_body, request=request)


def search_answered(status, json_body=None, headers=None):
    return answered(status, json_body, f"{team_url()}/blocked-people/search", "POST", headers)


def throttled(retry_after, read=answered):
    return read(429, headers={"Retry-After": str(retry_after)})


@pytest.fixture
def stub_at(monkeypatch):
    stubs = []

    def start(mode, **answer):
        stub = EnforcementStub(mode, **answer)
        stubs.append(stub)
        point_enforcement_at(monkeypatch, stub)
        return stub

    yield start
    for stub in stubs:
        stub.close()


@pytest.fixture
def debug_log(caplog):
    caplog.set_level(logging.DEBUG, logger=enforcement.logger.name)
    caplog.set_level(logging.DEBUG, logger="httpx")
    return caplog


class TestTheListRequest:

    def test_the_whole_team_is_read_with_no_query_and_the_api_key(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub = stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])

        fetch_blocked_people()

        url, sent = stub.requests[0]
        assert url == f"{team_url()}/blocked-people"
        assert sent["params"] == {}
        assert sent["headers"] == {"x-api-key": enforcement._process_api_key()}

    def test_only_the_values_given_are_sent(self, stub_at):
        stub = stub_at(HEALTHY)

        fetch_blocked_people(173, offset=25, sort="used", direction="desc")

        assert stub.paths == ["/v2/api/ai/enforcement-rules/team-stub/blocked-people"]
        assert stub.queries == [{"departmentId": ["173"], "offset": ["25"], "sort": ["used"], "direction": ["desc"]}]

    @pytest.mark.parametrize("department_id", ["173", 173, " 173 "])
    def test_a_department_id_is_sent_as_its_digits(self, fetch_env, department_id):
        monkeypatch, _ = fetch_env
        stub = stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])

        fetch_blocked_people(department_id)

        assert stub.last_params == {"departmentId": "173"}

    def test_a_zero_offset_is_sent(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub = stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])

        fetch_blocked_people(offset=0)

        assert stub.last_params == {"offset": "0"}

    def test_an_unconfigured_team_makes_no_request(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub = stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])
        monkeypatch.delenv("REVENIUM_TEAM_ID")

        assert fetch_blocked_people() is None
        assert stub.calls == 0


class TestTheListRefusesWhatTheApiWouldRefuse:

    @pytest.mark.parametrize("arguments", [
        {"offset": -1},
        {"offset": True},
        {"offset": "25"},
        {"offset": 2.0},
        {"department_id": "abc"},
        {"department_id": "-5"},
        {"department_id": -5},
        {"department_id": "1.5"},
        {"department_id": ""},
        {"department_id": True},
        {"sort": "cost"},
        {"sort": "USED"},
        {"direction": "up"},
        {"direction": "DESC"},
    ], ids=repr)
    def test_nothing_is_sent(self, fetch_env, arguments):
        monkeypatch, _ = fetch_env
        stub = stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])

        with pytest.raises(ValueError):
            fetch_blocked_people(**arguments)

        assert stub.calls == 0

    @pytest.mark.parametrize("sort", ["person", "department", "budget", "used", "limit", "resets"])
    def test_every_documented_sort_is_sent(self, fetch_env, sort):
        monkeypatch, _ = fetch_env
        stub = stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])

        fetch_blocked_people(sort=sort, direction="asc")

        assert stub.last_params == {"sort": sort, "direction": "asc"}


class TestTheListAnswer:

    def test_the_server_json_is_returned_as_is(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])

        assert fetch_blocked_people() == BLOCKED_PEOPLE

    @pytest.mark.parametrize("status", [204, 400, 401, 403, 409, 422, 500])
    def test_any_other_answer_is_none(self, fetch_env, status):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [answered(status, {"error": "no"} if status != 204 else None)])

        assert fetch_blocked_people() is None

    def test_a_department_not_found_is_none(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [answered(404, {"error": "not found"})])

        assert fetch_blocked_people("999") is None

    def test_a_body_that_is_not_an_object_is_none(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [answered(200, ["not", "an", "object"])])

        assert fetch_blocked_people() is None

    def test_the_rule_cache_is_left_alone(self, fetch_env):
        monkeypatch, _ = fetch_env
        monkeypatch.setattr(enforcement, "_cached_rules", [{"ruleId": 7}])
        stub = stub_get(monkeypatch, [answered(200, BLOCKED_PEOPLE)])

        fetch_blocked_people()
        fetch_blocked_people()

        assert stub.calls == 2
        assert enforcement._cached_rules == [{"ruleId": 7}]


class TestTheSearchRequest:

    def test_the_term_is_posted_in_the_body_to_an_address_with_no_query(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub = stub_post(monkeypatch, [search_answered(200, SEARCH_ANSWER)])

        search_blocked_people(TERM)

        url, sent = stub.requests[0]
        assert url == f"{team_url()}/blocked-people/search"
        assert "?" not in url
        assert sent["json"] == {"query": TERM}
        assert "params" not in sent
        assert sent["headers"] == {"x-api-key": enforcement._process_api_key()}
        assert sent["timeout"] == 10

    def test_the_term_is_sent_trimmed(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub = stub_post(monkeypatch, [search_answered(200, SEARCH_ANSWER)])

        search_blocked_people(f"  {TERM}\t")

        assert stub.requests[0][1]["json"] == {"query": TERM}

    @pytest.mark.parametrize("query", ["ab", "x" * 320, "\U0001F600", "\U0001F600" * 160],
                             ids=["2", "320", "one emoji", "160 emoji"])
    def test_the_shortest_and_longest_terms_are_sent(self, fetch_env, query):
        """The API counts a character outside the Basic Multilingual Plane, such as an emoji, as two."""
        monkeypatch, _ = fetch_env
        stub = stub_post(monkeypatch, [search_answered(200, SEARCH_ANSWER)])

        search_blocked_people(query)

        assert stub.calls == 1

    def test_an_unconfigured_team_makes_no_request(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub = stub_post(monkeypatch, [search_answered(200, SEARCH_ANSWER)])
        monkeypatch.delenv("REVENIUM_TEAM_ID")

        assert search_blocked_people(TERM) is None
        assert stub.calls == 0


class TestTheSearchRefusesWhatTheApiWouldRefuse:

    @pytest.mark.parametrize("query", [
        "",
        "a",
        "  a  ",
        "x" * 321,
        "\U0001F600" * 161,
        "tom\x00as",
        "tom\nas",
        "tom\x7fas",
        "tom\x85as",
        "tom\ud800as",
        None,
        42,
    ], ids=repr)
    def test_nothing_is_sent(self, fetch_env, query):
        monkeypatch, _ = fetch_env
        stub = stub_post(monkeypatch, [search_answered(200, SEARCH_ANSWER)])

        with pytest.raises(ValueError):
            search_blocked_people(query)

        assert stub.calls == 0

    @pytest.mark.parametrize(
        "query",
        ["tomas.secret@acme.com" * 20, "tomas.secret\x00@acme.com", "tomas.secret\ud800@acme.com"],
        ids=["long", "control", "unpaired surrogate"],
    )
    def test_the_error_does_not_repeat_the_term(self, fetch_env, query):
        with pytest.raises(ValueError) as excinfo:
            search_blocked_people(query)

        assert "tomas.secret" not in str(excinfo.value)

    @pytest.mark.parametrize("query", ["a", "x" * 321, "\U0001F600" * 161], ids=["1", "321", "161 emoji"])
    def test_a_term_of_the_wrong_length_is_told_how_it_is_measured(self, fetch_env, query):
        with pytest.raises(ValueError) as excinfo:
            search_blocked_people(query)

        assert str(excinfo.value) == ("query must be 2 to 320 characters after trimming, where a character "
                                      "outside the Basic Multilingual Plane, such as most emoji, counts as two")


class TestTheSearchAnswer:

    def test_the_server_json_is_returned_as_is(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [search_answered(200, SEARCH_ANSWER)])

        assert search_blocked_people(TERM) == SEARCH_ANSWER

    @pytest.mark.parametrize("status", [204, 400, 401, 403, 409, 422, 500])
    def test_any_other_answer_is_none(self, fetch_env, status):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [search_answered(status, {"error": "no"} if status != 204 else None)])

        assert search_blocked_people(TERM) is None

    def test_a_body_that_is_not_an_object_is_none(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [search_answered(200, [SEARCH_ANSWER])])

        assert search_blocked_people(TERM) is None


class TestTheSearchTermIsNeverLogged:
    """The term names a person: no SDK line on any failure path may carry it."""

    def assert_term_absent(self, caplog):
        assert caplog.records, "the failure path logged nothing to check"
        for record in caplog.records:
            assert "tomas" not in record.getMessage()
            assert "tomas" not in (record.exc_text or "")

    def test_a_refused_search(self, fetch_env, debug_log):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [search_answered(403, {"error": "forbidden"})])

        assert search_blocked_people(TERM) is None

        self.assert_term_absent(debug_log)
        assert "HTTP 403" in debug_log.text
        assert "/blocked-people/search" in debug_log.text

    def test_a_throttled_search_that_gives_up(self, fetch_env, debug_log):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [throttled(120, search_answered)])

        assert search_blocked_people(TERM) is None

        self.assert_term_absent(debug_log)

    def test_a_search_that_exhausts_its_attempts(self, fetch_env, debug_log):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [search_answered(503)] * 10)

        assert search_blocked_people(TERM) is None

        self.assert_term_absent(debug_log)

    def test_a_search_the_network_keeps_failing(self, fetch_env, debug_log):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [httpx.ConnectError("connection refused")] * 10)

        assert search_blocked_people(TERM) is None

        self.assert_term_absent(debug_log)

    def test_a_search_answered_with_a_body_that_is_not_json(self, fetch_env, debug_log):
        monkeypatch, _ = fetch_env
        request = httpx.Request("POST", f"{team_url()}/blocked-people/search")
        stub_post(monkeypatch, [httpx.Response(200, content=b"<html>", request=request)])

        assert search_blocked_people(TERM) is None

        self.assert_term_absent(debug_log)

    def test_a_search_answered_with_a_body_of_another_shape(self, fetch_env, debug_log):
        monkeypatch, _ = fetch_env
        stub_post(monkeypatch, [search_answered(200, [TERM])])

        assert search_blocked_people(TERM) is None

        self.assert_term_absent(debug_log)


class TestASearchAtTheWrongAddressIsAskedOnceMoreAtTheSibling:

    def test_the_same_body_is_posted_at_the_address_that_serves_the_rules(self, fetch_env):
        monkeypatch, _ = fetch_env
        target = enforcement._fetch_target()
        sibling_team_url = enforcement._team_rules_url(
            enforcement._sibling_enforcement_address(target.address), target.owner.team_id)
        posts = stub_post(monkeypatch, [search_answered(404), search_answered(200, SEARCH_ANSWER)])
        gets = stub_get(monkeypatch, [make_response(200, json_body={"rules": []})])

        assert search_blocked_people(TERM) == SEARCH_ANSWER

        assert [url for url, _ in posts.requests] == [
            f"{target.team_url}/blocked-people/search", f"{sibling_team_url}/blocked-people/search"]
        assert [sent["json"] for _, sent in posts.requests] == [{"query": TERM}, {"query": TERM}]
        assert gets.requests[0][0] == sibling_team_url
        assert gets.requests[0][1]["params"] is None

    def test_a_404_where_the_sibling_serves_no_rules_is_none(self, fetch_env):
        monkeypatch, _ = fetch_env
        posts = stub_post(monkeypatch, [search_answered(404)])
        stub_get(monkeypatch, [make_response(404)])

        assert search_blocked_people(TERM) is None
        assert posts.calls == 1

    def test_the_list_read_is_asked_once_more_at_the_sibling_with_its_query(self, fetch_env):
        monkeypatch, _ = fetch_env
        gets = stub_get(monkeypatch, [
            answered(404), make_response(200, json_body={"rules": []}), answered(200, BLOCKED_PEOPLE)])

        assert fetch_blocked_people("173") == BLOCKED_PEOPLE
        assert gets.requests[2][0].endswith("/blocked-people")
        assert gets.requests[2][1]["params"] == {"departmentId": "173"}


class TestRetryAfter:
    """Both reads spend the inspection budget and the inspection cooldown, not the refresh's (FRONT-1682)."""

    def test_a_search_retry_after_inside_the_bound_is_waited_out_then_read(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        posts = stub_post(monkeypatch, [throttled(15, search_answered), search_answered(200, SEARCH_ANSWER)])

        assert search_blocked_people(TERM) == SEARCH_ANSWER
        assert sleeps == [15.0]
        assert posts.calls == 2

    def test_the_search_budget_is_spent_across_the_whole_read(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub_post(monkeypatch, [throttled(8, search_answered)] * 10)

        assert search_blocked_people(TERM) is None
        assert sum(sleeps) <= enforcement._INSPECTION_RETRY_AFTER_GIVE_UP_SECONDS

    def test_a_throttled_search_pauses_inspection_reads_and_not_the_rules_refresh(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        posts = stub_post(monkeypatch, [throttled(120, search_answered), search_answered(200, SEARCH_ANSWER)])
        gets = stub_get(monkeypatch, [make_response(200, json_body={"rules": []})])

        assert search_blocked_people(TERM) is None
        assert search_blocked_people(TERM) is None
        assert fetch_blocked_people() is None
        assert posts.calls == 1
        assert gets.calls == 0

        enforcement._refresh_cache()

        assert sleeps == []
        assert gets.calls == 1
        assert enforcement._refresh_is_on_cooldown() is False

    def test_a_throttled_list_read_spends_the_inspection_cooldown_not_the_refreshs(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub_get(monkeypatch, [throttled(120)])
        posts = stub_post(monkeypatch, [search_answered(200, SEARCH_ANSWER)])

        assert fetch_blocked_people() is None

        assert sleeps == []
        assert enforcement._inspection_cooldown_remaining(enforcement._current_owner()) > 0
        assert enforcement._refresh_is_on_cooldown() is False
        assert search_blocked_people(TERM) is None
        assert posts.calls == 0
