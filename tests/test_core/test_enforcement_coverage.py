"""Which limits apply to one person or one department, read on demand (BACK-6908).

``GET /v2/api/ai/enforcement-rules/{teamId}/coverage`` (API 2.29.0,
``EnforcementCoverageController.getEnforcementCoverage``) answers, for exactly
one ``subscriber`` or ``departmentId``, every rule that applies, why, the
verdict, recent events and who can change the rules. It carries the same
authorisation as the rules read the SDK already makes.

``fetch_enforcement_coverage`` is an inspection read like
``fetch_enforcement_rule_roster``: it runs on its caller's thread under the
inspection Retry-After budget and the inspection reads' own cooldown, is never
cached, and returns the server's JSON as-is, or ``None`` for any other answer.
An API that predates the read answers 404, which is ``None`` too.
"""
import logging

import pytest

from revenium_middleware._core import enforcement, fetch_enforcement_coverage

from .conftest import make_response, stub_get
from .enforcement_stub_server import FORBIDDEN, HEALTHY, EnforcementStub, point_enforcement_at

COVERAGE_PATH = "/v2/api/ai/enforcement-rules/team-stub/coverage"
COVERAGE = {
    "subject": {"query": "tomas@acme.com", "notes": []},
    "verdict": {"state": "NOTHING_BLOCKS"},
    "stack": [],
    "foldedCounts": {},
    "recentEvents": None,
    "recentChanges": [],
    "whoCanHelp": {"names": ["Ada"]},
}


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


def throttled(retry_after):
    return make_response(429, headers={"Retry-After": str(retry_after)})


class TestTheRequest:

    def test_a_person_is_asked_about_by_subscriber_with_the_api_key(self, stub_at):
        stub = stub_at(HEALTHY)

        fetch_enforcement_coverage("tomas@acme.com")

        assert stub.paths == [COVERAGE_PATH]
        assert stub.queries == [{"subscriber": ["tomas@acme.com"]}]
        assert stub.api_keys == [enforcement._process_api_key()]
        assert stub.api_keys[0]

    def test_a_department_is_asked_about_by_its_id_and_blocked_now_offset(self, stub_at):
        stub = stub_at(HEALTHY)

        fetch_enforcement_coverage(department_id="173", blocked_now_offset=25)

        assert stub.paths == [COVERAGE_PATH]
        assert stub.queries == [{"departmentId": ["173"], "blockedNowOffset": ["25"]}]

    def test_a_numeric_department_id_and_a_zero_offset_are_sent(self, stub_at):
        stub = stub_at(HEALTHY)

        fetch_enforcement_coverage(department_id=173, blocked_now_offset=0)

        assert stub.queries == [{"departmentId": ["173"], "blockedNowOffset": ["0"]}]

    def test_the_rule_a_block_link_names_is_sent_as_rule(self, stub_at):
        stub = stub_at(HEALTHY)

        fetch_enforcement_coverage("tomas@acme.com", rule="mN3xpQz")

        assert stub.queries == [{"subscriber": ["tomas@acme.com"], "rule": ["mN3xpQz"]}]

    def test_an_unconfigured_team_makes_no_request(self, stub_at, monkeypatch):
        stub = stub_at(HEALTHY)
        monkeypatch.delenv("REVENIUM_TEAM_ID")

        assert fetch_enforcement_coverage("tomas@acme.com") is None
        assert stub.hits == 0


class TestTheSubjectIsChecked:

    @pytest.mark.parametrize("subscriber, department_id", [
        (None, None),
        ("tomas@acme.com", "173"),
        ("  ", None),
        (None, ""),
    ], ids=["neither", "both", "blank-subscriber", "blank-department"])
    def test_exactly_one_subject_is_required(self, stub_at, subscriber, department_id):
        stub = stub_at(HEALTHY)

        with pytest.raises(ValueError):
            fetch_enforcement_coverage(subscriber, department_id)

        assert stub.hits == 0

    def test_blocked_now_offset_is_refused_for_a_person(self, stub_at):
        stub = stub_at(HEALTHY)

        with pytest.raises(ValueError):
            fetch_enforcement_coverage("tomas@acme.com", blocked_now_offset=25)

        assert stub.hits == 0


class TestTheAnswer:

    def test_the_server_json_is_returned_as_is(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [make_response(200, json_body=COVERAGE)])

        assert fetch_enforcement_coverage("tomas@acme.com") == COVERAGE

    def test_the_body_the_endpoint_serves_is_returned(self, stub_at):
        stub_at(HEALTHY, rules=[{"ruleId": 1}])

        assert fetch_enforcement_coverage("tomas@acme.com") == {"rules": [{"ruleId": 1}]}

    def test_a_forbidden_read_is_none(self, stub_at):
        stub_at(FORBIDDEN)

        assert fetch_enforcement_coverage("tomas@acme.com") is None

    def test_a_department_of_another_team_is_none(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [make_response(404)])

        assert fetch_enforcement_coverage(department_id="999") is None

    @pytest.mark.parametrize("status", [204, 400, 401, 422, 500])
    def test_any_other_answer_is_none(self, fetch_env, status):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [make_response(status)])

        assert fetch_enforcement_coverage("tomas@acme.com") is None

    def test_a_body_that_is_not_an_object_is_none(self, fetch_env):
        monkeypatch, _ = fetch_env
        stub_get(monkeypatch, [make_response(200, json_body=["not", "an", "object"])])

        assert fetch_enforcement_coverage("tomas@acme.com") is None

    def test_two_reads_make_two_requests_and_leave_the_rule_cache_alone(self, fetch_env):
        monkeypatch, _ = fetch_env
        monkeypatch.setattr(enforcement, "_cached_rules", [{"ruleId": 7}])
        stub = stub_get(monkeypatch, [make_response(200, json_body=COVERAGE)])

        fetch_enforcement_coverage("tomas@acme.com")
        fetch_enforcement_coverage("tomas@acme.com")

        assert stub.calls == 2
        assert enforcement._cached_rules == [{"ruleId": 7}]


class TestARefusalIsLoggedWithoutWhoWasAskedAbout:
    """The query names a person; a refused read's log line names the address and status only."""

    @pytest.fixture
    def debug_log(self, caplog):
        caplog.set_level(logging.DEBUG, logger=enforcement.logger.name)
        return caplog

    def test_a_refused_coverage_read_logs_neither_the_email_nor_the_query(self, stub_at, debug_log):
        stub_at(FORBIDDEN)

        assert fetch_enforcement_coverage("tomas@acme.com", rule="mN3xpQz") is None

        assert "tomas" not in debug_log.text
        assert "subscriber=" not in debug_log.text
        assert "mN3xpQz" not in debug_log.text
        assert "HTTP 403" in debug_log.text
        assert COVERAGE_PATH in debug_log.text

    def test_a_refused_roster_read_logs_no_search_text(self, stub_at, debug_log):
        stub_at(FORBIDDEN)

        assert enforcement.fetch_enforcement_rule_roster("mN3xpQz", search="tomas@acme.com") is None

        assert "tomas" not in debug_log.text
        assert "search=" not in debug_log.text
        assert "HTTP 403" in debug_log.text

    def test_an_httpx_request_log_still_shows_the_url_with_who_was_asked_about(self, stub_at, caplog):
        """What the CHANGELOG may claim: the SDK's own lines leave the subject out, httpx's request line does not."""
        stub_at(FORBIDDEN)
        caplog.set_level(logging.INFO, logger="httpx")
        caplog.set_level(logging.DEBUG, logger=enforcement.logger.name)

        fetch_enforcement_coverage("tomas@acme.com")

        sdk_lines = [r.getMessage() for r in caplog.records if r.name.startswith("revenium_middleware")]
        httpx_lines = [r.getMessage() for r in caplog.records if r.name == "httpx"]
        assert sdk_lines and not any("tomas" in line for line in sdk_lines)
        assert any("subscriber=tomas%40acme.com" in line for line in httpx_lines)


class TestRetryAfter:
    """The coverage read spends the inspection budget and the inspection cooldown (FRONT-1682)."""

    def test_a_retry_after_inside_the_bound_is_waited_out_then_read(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(15), make_response(200, json_body=COVERAGE)])

        assert fetch_enforcement_coverage("tomas@acme.com") == COVERAGE
        assert sleeps == [15.0]
        assert stub.calls == 2

    def test_a_retry_after_beyond_the_bound_gives_up_and_pauses_inspection_reads_only(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub = stub_get(monkeypatch, [throttled(120), make_response(200, json_body={"rules": []})])

        assert fetch_enforcement_coverage("tomas@acme.com") is None
        assert fetch_enforcement_coverage("tomas@acme.com") is None
        assert stub.calls == 1

        enforcement._refresh_cache()

        assert sleeps == []
        assert stub.calls == 2
        assert enforcement._refresh_is_on_cooldown() is False

    def test_the_budget_is_spent_across_the_whole_read(self, fetch_env):
        monkeypatch, sleeps = fetch_env
        stub_get(monkeypatch, [throttled(8)] * 10)

        assert fetch_enforcement_coverage("tomas@acme.com") is None
        assert sum(sleeps) <= enforcement._INSPECTION_RETRY_AFTER_GIVE_UP_SECONDS
