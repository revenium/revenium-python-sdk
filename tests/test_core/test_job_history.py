"""get_outcome_history (BACK-777 Phase 3, addendum §C)."""
import logging
import os
import warnings
from datetime import datetime
from unittest.mock import patch

import httpx
import pytest

import revenium_middleware
import revenium_middleware.job_history as job_history
from revenium_middleware import JobOutcomeAmendment, get_outcome_history
from revenium_middleware._core import outcomes
from revenium_middleware._core.config import Config
from revenium_middleware._core.exceptions import OutcomeAmendConflictError, OutcomeReportingError

BASE = "https://api.revenium.example"
WRITE_KEY = "rev_sk_TENANT_write"
LEGACY_KEY = "rev_sk_TENANT_legacy"
EXPLICIT_KEY = "rev_sk_TENANT_explicit"
METERING_KEY = "rev_mk_TENANT_metering"
ENV = {Config.ENV_REVENIUM_WRITE_API_KEY: WRITE_KEY, "REVENIUM_TEAM_ID": "team-1"}

HISTORY = [
    {
        "sequence": 2,
        "executionStatus": "SUCCESS",
        "outcomeType": "CONVERTED",
        "outcomeValue": 750.0,
        "outcomeCurrency": "USD",
        "outcomeMetadata": "{\"expansion_event\": \"upsell_q2\"}",
        "reportedBy": "orchestrator",
        "reportedAt": "2026-07-01T10:00:00Z",
        "reason": "Customer expanded contract",
    },
    {
        "sequence": 1,
        "executionStatus": "SUCCESS",
        "outcomeType": "CONVERTED",
        "outcomeValue": 500.0,
        "outcomeCurrency": "USD",
        "outcomeMetadata": None,
        "reportedBy": "orchestrator",
        "reportedAt": "2026-06-01T10:00:00Z",
        "reason": None,
    },
]


def _client(body, status=200):
    seen = {"requests": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["requests"] += 1
        seen["method"] = req.method
        seen["path"] = req.url.path
        seen["team"] = req.url.params.get("teamId")
        seen["headers"] = dict(req.headers)
        seen["query"] = dict(req.url.params)
        seen["raw_path"] = req.url.raw_path.decode().split("?", 1)[0]
        seen["url"] = str(req.url)
        seen["body"] = req.content.decode()
        return httpx.Response(status, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


class TestGetOutcomeHistory:
    def test_write_env_used_without_deprecation_warning(self):
        http, seen = _client(HISTORY)
        with patch.dict(os.environ, ENV, clear=True):
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)

        assert seen["headers"]["x-api-key"] == WRITE_KEY
        assert [
            warning for warning in recorded if issubclass(warning.category, DeprecationWarning)
        ] == []

    def test_outcome_env_still_works_but_warns(self):
        http, seen = _client(HISTORY)
        env = {
            Config.ENV_REVENIUM_OUTCOME_API_KEY: LEGACY_KEY,
            "REVENIUM_TEAM_ID": "team-1",
        }

        with patch.dict(os.environ, env, clear=True):
            with pytest.warns(DeprecationWarning, match="REVENIUM_WRITE_API_KEY"):
                get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)

        assert seen["headers"]["x-api-key"] == LEGACY_KEY

    def test_write_env_wins_over_outcome_env_without_deprecation_warning(self):
        http, seen = _client(HISTORY)
        env = {
            Config.ENV_REVENIUM_WRITE_API_KEY: WRITE_KEY,
            Config.ENV_REVENIUM_OUTCOME_API_KEY: LEGACY_KEY,
            "REVENIUM_TEAM_ID": "team-1",
        }

        with patch.dict(os.environ, env, clear=True):
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)

        assert seen["headers"]["x-api-key"] == WRITE_KEY
        assert [
            warning for warning in recorded if issubclass(warning.category, DeprecationWarning)
        ] == []

    def test_explicit_api_key_wins_over_env_vars_without_deprecation_warning(self):
        http, seen = _client(HISTORY)
        env = {
            Config.ENV_REVENIUM_WRITE_API_KEY: WRITE_KEY,
            Config.ENV_REVENIUM_OUTCOME_API_KEY: LEGACY_KEY,
            "REVENIUM_TEAM_ID": "team-1",
        }

        with patch.dict(os.environ, env, clear=True):
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                get_outcome_history(
                    "job-1",
                    api_key=EXPLICIT_KEY,
                    profitstream_base_url=BASE,
                    http_client=http,
                )

        assert seen["headers"]["x-api-key"] == EXPLICIT_KEY
        assert [
            warning for warning in recorded if issubclass(warning.category, DeprecationWarning)
        ] == []

    def test_metering_env_fallback_still_fails_fast(self):
        http, seen = _client(HISTORY)
        env = {Config.ENV_REVENIUM_API_KEY: METERING_KEY, "REVENIUM_TEAM_ID": "team-1"}

        with patch.dict(os.environ, env, clear=True):
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                with pytest.raises(ValueError, match="write-scope"):
                    get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)

        assert "method" not in seen
        assert [
            warning for warning in recorded if issubclass(warning.category, DeprecationWarning)
        ] == []

    def test_returns_ordered_dataclasses(self):
        http, seen = _client(HISTORY)
        with patch.dict(os.environ, ENV):
            history = get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)
        assert seen["method"] == "GET"
        assert seen["path"].endswith("/profitstream/v2/api/jobs/job-1/outcome/history")
        assert seen["team"] == "team-1"
        assert [a.amendment_sequence for a in history] == [1, 2]  # defensive ASC sort
        first = history[0]
        assert isinstance(first, JobOutcomeAmendment)
        assert first.reason is None and first.outcome_value == 500.0
        assert first.reported_at == datetime.fromisoformat("2026-06-01T10:00:00+00:00")
        assert history[1].reason == "Customer expanded contract"

    def test_embedded_list_shape_also_parsed(self):
        # HAL-style wrapper, mirroring the teams API response shape
        body = {"_embedded": {"jobOutcomeRevisionResourceList": HISTORY}}
        http, _ = _client(body)
        with patch.dict(os.environ, ENV):
            history = get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)
        assert len(history) == 2

    def test_unknown_embedded_relation_yields_empty(self):
        body = {"_embedded": {"someOtherResourceList": HISTORY}}
        http, _ = _client(body)
        with patch.dict(os.environ, ENV):
            assert get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http) == []

    def test_retry_knobs_reach_transport(self):
        counter = {"n": 0}

        def handler(req: httpx.Request) -> httpx.Response:
            counter["n"] += 1
            return httpx.Response(503, json={})

        http = httpx.Client(transport=httpx.MockTransport(handler))
        with patch.dict(os.environ, ENV):
            with pytest.raises(httpx.HTTPStatusError):
                get_outcome_history(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                    retry_attempts=2, retry_initial_seconds=0.01, retry_max_seconds=0.02,
                )
        assert counter["n"] == 2  # not the 10-attempt default schedule

    def test_outcome_reason_mapped_and_distinct_from_amendment_reason(self):
        rows = [
            {
                "sequence": 1,
                "executionStatus": "FAILED",
                "reason": None,
                "outcomeReason": "Applicant withdrew before underwriting",
            },
            {
                "sequence": 2,
                "executionStatus": "CANCELLED",
                "reason": "Corrected after manual review",
                "outcomeReason": "",
            },
        ]
        http, _ = _client(rows)
        with patch.dict(os.environ, ENV):
            history = get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)
        assert history[0].outcome_reason == "Applicant withdrew before underwriting"
        assert history[0].reason is None
        assert history[1].outcome_reason == ""  # cleared by the amendment
        assert history[1].reason == "Corrected after manual review"

    def test_row_without_outcome_reason_maps_to_none(self):
        http, _ = _client(HISTORY)
        with patch.dict(os.environ, ENV):
            history = get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)
        assert all(a.outcome_reason is None for a in history)

    def test_positional_construction_still_works(self):
        # outcome_reason is appended last and defaulted, so user code that builds
        # rows positionally keeps compiling.
        row = JobOutcomeAmendment(
            2, "SUCCESS", "CONVERTED", 750.0, "USD", None, "orchestrator", None, "expanded",
        )
        assert row.reason == "expanded"
        assert row.outcome_reason is None

    def test_metering_key_fails_fast(self):
        http, seen = _client(HISTORY)
        env = {Config.ENV_REVENIUM_WRITE_API_KEY: "rev_mk_TENANT_abc", "REVENIUM_TEAM_ID": "team-1"}
        with patch.dict(os.environ, env):
            with pytest.raises(ValueError, match="write-scope"):
                get_outcome_history("job-1", profitstream_base_url=BASE, http_client=http)
        assert "method" not in seen


def test_history_goes_to_the_usage_address_when_only_that_is_set(monkeypatch):
    monkeypatch.delenv("REVENIUM_PROFITSTREAM_BASE_URL", raising=False)
    monkeypatch.setenv("REVENIUM_METERING_BASE_URL", "https://usage.example.test/meter")
    monkeypatch.setenv(Config.ENV_REVENIUM_WRITE_API_KEY, WRITE_KEY)
    monkeypatch.setenv("REVENIUM_TEAM_ID", "team-1")
    urls = []

    def handler(req: httpx.Request) -> httpx.Response:
        urls.append(str(req.url))
        return httpx.Response(200, json=HISTORY)

    get_outcome_history("job-1", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    assert urls == [
        "https://usage.example.test/profitstream/v2/api/jobs/job-1/outcome/history?teamId=team-1"
    ]


JOBS = "/profitstream/v2/api/jobs"
JOB_READS = [
    "list_jobs", "get_job", "get_job_types", "get_job_roi",
    "get_job_transactions", "get_conversion_funnel",
]
JOB = {
    "id": "j1", "agenticJobId": "job-1", "name": "Loan 1", "type": "loan_processing",
    "environment": "production", "executionStatus": "SUCCESS", "outcomeType": "CONVERTED",
    "outcomeValue": 500.0, "hasOutcome": True, "entityVersion": 3,
    "_links": {"self": {"href": "https://api.revenium.example/jobs/job-1"}},
}
PAGE = {"size": 20, "totalElements": 1, "totalPages": 1, "number": 0}


def _read(name):
    fn = getattr(job_history, name, None)
    assert callable(fn), f"revenium_middleware.job_history has no {name}"
    return fn


def _args_for(name):
    return ("job-1",) if name in ("get_job", "get_job_roi", "get_job_transactions") else ()


class TestJobReads:
    @pytest.mark.parametrize("name", JOB_READS)
    def test_job_reads_are_public(self, name):
        assert callable(getattr(revenium_middleware, name, None))
        assert name in revenium_middleware.__all__

    @pytest.mark.parametrize(
        "name, args, path",
        [
            ("list_jobs", (), JOBS),
            ("get_job", ("job-1",), JOBS + "/job-1"),
            ("get_job_types", (), JOBS + "/types"),
            ("get_job_roi", ("job-1",), JOBS + "/job-1/roi"),
            ("get_job_transactions", ("job-1",), JOBS + "/job-1/transactions"),
            ("get_conversion_funnel", (), JOBS + "/conversion-funnel"),
        ],
        ids=JOB_READS,
    )
    def test_each_job_read_sends_one_get_to_its_endpoint(self, name, args, path):
        body = {"transactions": [], "hasMore": False, "cursor": None} if name == "get_job_transactions" else {}
        http, seen = _client(body)
        with patch.dict(os.environ, ENV, clear=True):
            _read(name)(*args, profitstream_base_url=BASE, http_client=http)
        assert seen["method"] == "GET"
        assert seen["raw_path"] == path
        assert seen["query"] == {"teamId": "team-1"}
        assert seen["headers"]["x-api-key"] == WRITE_KEY
        assert seen["requests"] == 1

    def test_list_jobs_sends_only_the_filters_given(self):
        list_jobs = _read("list_jobs")
        http, seen = _client({"content": [], "page": PAGE})
        with patch.dict(os.environ, ENV, clear=True):
            list_jobs(
                job_type="loan_processing", execution_status="SUCCESS",
                outcome_type="CONVERTED", environment="production",
                start_date="2026-09-01T00:00:00Z", end_date="2026-09-30T23:59:59Z",
                page=2, size=50, sort="created,desc",
                profitstream_base_url=BASE, http_client=http,
            )
            assert seen["query"] == {
                "teamId": "team-1", "type": "loan_processing", "executionStatus": "SUCCESS",
                "outcomeType": "CONVERTED", "environment": "production",
                "startDate": "2026-09-01T00:00:00Z", "endDate": "2026-09-30T23:59:59Z",
                "page": "2", "size": "50", "sort": "created,desc",
            }
            list_jobs(size=5, profitstream_base_url=BASE, http_client=http)
            assert seen["query"] == {"teamId": "team-1", "size": "5"}
            list_jobs(page=0, profitstream_base_url=BASE, http_client=http)
            assert seen["query"] == {"teamId": "team-1", "page": "0"}

    def test_list_jobs_reads_the_hal_page(self):
        body = {"_embedded": {"jobResourceList": [JOB]}, "_links": {}, "page": PAGE}
        http, _ = _client(body)
        with patch.dict(os.environ, ENV, clear=True):
            result = _read("list_jobs")(profitstream_base_url=BASE, http_client=http)
        assert result == {"content": [JOB], "page": PAGE}

    def test_list_jobs_reads_a_plain_content_page(self):
        http, _ = _client({"content": [JOB], "page": PAGE})
        with patch.dict(os.environ, ENV, clear=True):
            result = _read("list_jobs")(profitstream_base_url=BASE, http_client=http)
        assert result == {"content": [JOB], "page": PAGE}

    def test_list_jobs_keeps_paging_details_beside_a_plain_content_page(self):
        paging = {"size": 20, "totalElements": 200, "totalPages": 10, "number": 1}
        http, _ = _client({"content": [JOB], **paging})
        with patch.dict(os.environ, ENV, clear=True):
            result = _read("list_jobs")(profitstream_base_url=BASE, http_client=http)
        assert result == {"content": [JOB], "page": paging}

    def test_job_reads_follow_the_usage_address_when_no_outcome_address_is_set(self):
        http, seen = _client({})
        env = dict(ENV, REVENIUM_METERING_BASE_URL="https://usage.example.test")
        with patch.dict(os.environ, env, clear=True):
            _read("list_jobs")(http_client=http)
        assert seen["url"].startswith("https://usage.example.test/profitstream/v2/api/jobs")

    def test_list_jobs_empty_page_has_no_embedded_key(self):
        empty_page = {"size": 20, "totalElements": 0, "totalPages": 0, "number": 0}
        http, _ = _client({"_links": {}, "page": empty_page})
        with patch.dict(os.environ, ENV, clear=True):
            result = _read("list_jobs")(profitstream_base_url=BASE, http_client=http)
        assert result == {"content": [], "page": empty_page}

    def test_get_job_returns_the_entity_version(self):
        http, _ = _client(JOB)
        with patch.dict(os.environ, ENV, clear=True):
            job = _read("get_job")("job-1", profitstream_base_url=BASE, http_client=http)
        assert job["entityVersion"] == 3
        assert job == JOB

    @pytest.mark.parametrize(
        "name, body",
        [
            ("get_job_roi", {"agenticJobId": "job-1", "roi": 4.5, "totalCost": 0.12}),
            (
                "get_job_transactions",
                {"transactions": [{"transactionId": "t1", "cost": 0.12}], "hasMore": False, "cursor": None},
            ),
            ("get_job_types", ["claims", "loan_processing"]),
            (
                "get_conversion_funnel",
                {"totalJobs": 10, "convertedJobs": 4, "deflectedJobs": 2, "conversionRate": 0.4},
            ),
        ],
        ids=["roi", "transactions", "types", "funnel"],
    )
    def test_roi_transactions_types_and_funnel_return_the_api_json(self, name, body):
        http, _ = _client(body)
        with patch.dict(os.environ, ENV, clear=True):
            result = _read(name)(*_args_for(name), profitstream_base_url=BASE, http_client=http)
        assert result == body

    def test_get_job_types_on_a_non_list_reply_is_empty(self):
        http, _ = _client({})
        with patch.dict(os.environ, ENV, clear=True):
            assert _read("get_job_types")(profitstream_base_url=BASE, http_client=http) == []

    def test_get_conversion_funnel_sends_its_filters(self):
        http, seen = _client({})
        with patch.dict(os.environ, ENV, clear=True):
            _read("get_conversion_funnel")(
                start_date="2026-09-01T00:00:00Z", end_date="2026-09-30T23:59:59Z",
                job_type="loan_processing", environment="production",
                profitstream_base_url=BASE, http_client=http,
            )
        assert seen["query"] == {
            "teamId": "team-1", "startDate": "2026-09-01T00:00:00Z",
            "endDate": "2026-09-30T23:59:59Z", "jobType": "loan_processing",
            "environment": "production",
        }

    def test_job_id_is_escaped_into_one_path_segment(self):
        http, seen = _client({})
        with patch.dict(os.environ, ENV, clear=True):
            _read("get_job_roi")("loan/42 a", profitstream_base_url=BASE, http_client=http)
        assert seen["raw_path"] == JOBS + "/loan%2F42%20a/roi"

    @pytest.mark.parametrize("job_id", ["", "   "], ids=["empty", "blank"])
    @pytest.mark.parametrize("name", ["get_job", "get_job_roi", "get_job_transactions"])
    def test_blank_job_id_is_rejected_before_any_request(self, name, job_id):
        fn = _read(name)
        http, seen = _client({})
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(ValueError, match="job_id"):
                fn(job_id, profitstream_base_url=BASE, http_client=http)
        assert seen["requests"] == 0

    @pytest.mark.parametrize("name", JOB_READS)
    def test_job_reads_reject_a_metering_key_before_any_request(self, name):
        fn = _read(name)
        http, seen = _client({})
        env = {Config.ENV_REVENIUM_WRITE_API_KEY: METERING_KEY, "REVENIUM_TEAM_ID": "team-1"}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="write-scope"):
                fn(*_args_for(name), profitstream_base_url=BASE, http_client=http)
        assert seen["requests"] == 0

    def test_job_reads_raise_when_no_team_resolves(self):
        list_jobs = _read("list_jobs")
        paths = []

        def handler(req: httpx.Request) -> httpx.Response:
            paths.append(req.url.path)
            if req.url.path == "/profitstream/v2/api/teams":
                return httpx.Response(200, json={"_embedded": {"teamResourceList": []}})
            return httpx.Response(200, json={})

        http = httpx.Client(transport=httpx.MockTransport(handler))
        env = {Config.ENV_REVENIUM_WRITE_API_KEY: WRITE_KEY}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(OutcomeReportingError, match="team_id"):
                list_jobs(profitstream_base_url=BASE, http_client=http)
        assert paths == ["/profitstream/v2/api/teams"]

    def test_list_jobs_on_a_two_team_account_warns_and_reads_the_first_team(self, caplog):
        job_teams = []

        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/profitstream/v2/api/teams":
                return httpx.Response(200, json={"_embedded": {"teamResourceList": [{"id": "team-A"}, {"id": "team-B"}]}})
            job_teams.append(req.url.params.get("teamId"))
            return httpx.Response(200, json={"content": [], "page": PAGE})

        http = httpx.Client(transport=httpx.MockTransport(handler))
        env = {Config.ENV_REVENIUM_WRITE_API_KEY: WRITE_KEY}
        with patch.dict(os.environ, env, clear=True), caplog.at_level(logging.WARNING):
            _read("list_jobs")(profitstream_base_url=BASE, http_client=http)
        assert job_teams == ["team-A"]
        team_warnings = [r.getMessage() for r in caplog.records if "REVENIUM_TEAM_ID" in r.getMessage()]
        assert len(team_warnings) == 1

    def test_missing_job_raises_without_retrying(self):
        http, seen = _client({"status": 404}, status=404)
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(httpx.HTTPStatusError):
                _read("get_job")("nope", profitstream_base_url=BASE, http_client=http)
        assert seen["requests"] == 1

    def test_retry_knobs_reach_the_job_reads(self):
        http, seen = _client({}, status=503)
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(httpx.HTTPStatusError):
                _read("get_job_roi")(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                    retry_attempts=2, retry_initial_seconds=0.01, retry_max_seconds=0.02,
                )
        assert seen["requests"] == 2

    def test_amend_conflict_message_points_at_get_job(self):
        assert "get_job(" in outcomes._AMEND_CONFLICT_RECOVERY
        assert "outside this SDK" not in outcomes._AMEND_CONFLICT_RECOVERY
        body = {"status": 409, "error": "Conflict", "message": "Outcome was changed by another writer"}
        http = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(409, json=body)))
        with pytest.raises(OutcomeAmendConflictError) as raised:
            outcomes.amend_outcome_request(
                http, BASE, "job-1", {"outcomeType": "CONVERTED"},
                team_id="team-1", api_key=WRITE_KEY,
            )
        assert "get_job(" in str(raised.value)
        assert "outside this SDK" not in str(raised.value)
        assert raised.value.current_entity_version is None

    def test_job_reads_use_the_configured_profitstream_address(self):
        http, seen = _client({})
        env = dict(ENV, **{Config.ENV_REVENIUM_PROFITSTREAM_BASE_URL: "https://cfg.example.test"})
        with patch.dict(os.environ, env, clear=True):
            _read("list_jobs")(http_client=http)
        assert seen["url"].startswith("https://cfg.example.test/profitstream/v2/api/jobs")


SUPERSEDED_METRIC = {
    "key": "quality_rate", "value": 0.93, "provenance": "MEASURED",
    "recordedBy": "service:claims-bot", "source": "sdk", "reason": None,
    "recordedAt": "2026-12-01T11:00:00Z", "active": False,
}
CORRECTING_METRIC = {
    "key": "quality_rate", "value": 0.87, "provenance": "ATTESTED",
    "recordedBy": "service:grader", "source": "api", "reason": "graded sample of 200 cases",
    "recordedAt": "2026-12-03T09:30:00Z", "active": True,
}
METRICS_PAGE = {"size": 100, "totalElements": 2, "totalPages": 1, "number": 0}


def _list_job_outcome_metrics(*args, **kwargs):
    return _read("list_job_outcome_metrics")(*args, profitstream_base_url=BASE, **kwargs)


class TestListJobOutcomeMetrics:
    def test_list_job_outcome_metrics_is_public(self):
        assert revenium_middleware.list_job_outcome_metrics is job_history.list_job_outcome_metrics
        assert "list_job_outcome_metrics" in revenium_middleware.__all__

    def test_outcome_metrics_read_sends_one_get_with_the_team_and_write_key(self):
        http, seen = _client({"_links": {}, "page": METRICS_PAGE})
        with patch.dict(os.environ, ENV, clear=True):
            _list_job_outcome_metrics("job-1", http_client=http)
        assert seen["method"] == "GET"
        assert seen["raw_path"] == JOBS + "/job-1/outcome/metrics"
        assert seen["query"] == {"teamId": "team-1"}
        assert seen["headers"]["x-api-key"] == WRITE_KEY
        assert seen["requests"] == 1

    def test_outcome_metrics_job_id_is_escaped_into_one_path_segment(self):
        http, seen = _client({})
        with patch.dict(os.environ, ENV, clear=True):
            _list_job_outcome_metrics("claim/42 a", http_client=http)
        assert seen["raw_path"] == JOBS + "/claim%2F42%20a/outcome/metrics"

    @pytest.mark.parametrize(
        "paging, query",
        [
            ({"page": 2, "size": 50}, {"teamId": "team-1", "page": "2", "size": "50"}),
            ({"size": 5}, {"teamId": "team-1", "size": "5"}),
            ({"page": 0}, {"teamId": "team-1", "page": "0"}),
        ],
        ids=["page-and-size", "size-only", "page-zero-only"],
    )
    def test_outcome_metrics_sends_page_and_size_only_when_given(self, paging, query):
        http, seen = _client({})
        with patch.dict(os.environ, ENV, clear=True):
            _list_job_outcome_metrics("job-1", http_client=http, **paging)
        assert seen["query"] == query

    def test_outcome_metrics_hal_page_maps_to_content_and_page(self):
        body = {
            "_embedded": {"jobOutcomeMetricResourceList": [SUPERSEDED_METRIC, CORRECTING_METRIC]},
            "_links": {"self": {"href": "https://api.revenium.example/jobs/job-1/outcome/metrics"}},
            "page": METRICS_PAGE,
        }
        http, _ = _client(body)
        with patch.dict(os.environ, ENV, clear=True):
            result = _list_job_outcome_metrics("job-1", http_client=http)
        assert result == {"content": [SUPERSEDED_METRIC, CORRECTING_METRIC], "page": METRICS_PAGE}

    def test_a_corrected_outcome_metrics_value_stays_listed_with_active_false(self):
        body = {"_embedded": {"jobOutcomeMetricResourceList": [SUPERSEDED_METRIC]}, "page": METRICS_PAGE}
        http, _ = _client(body)
        with patch.dict(os.environ, ENV, clear=True):
            [value] = _list_job_outcome_metrics("job-1", http_client=http)["content"]
        assert value == SUPERSEDED_METRIC
        assert value["active"] is False

    def test_outcome_metrics_of_a_job_with_no_values_is_an_empty_page(self):
        empty_page = {"size": 100, "totalElements": 0, "totalPages": 0, "number": 0}
        http, _ = _client({"_links": {}, "page": empty_page})
        with patch.dict(os.environ, ENV, clear=True):
            result = _list_job_outcome_metrics("job-1", http_client=http)
        assert result == {"content": [], "page": empty_page}

    def test_outcome_metrics_read_only_their_own_embedded_list(self):
        http, _ = _client({"_embedded": {"jobResourceList": [JOB]}, "page": METRICS_PAGE})
        with patch.dict(os.environ, ENV, clear=True):
            result = _list_job_outcome_metrics("job-1", http_client=http)
        assert result["content"] == []

    def test_missing_job_outcome_metrics_raise_without_retrying(self):
        http, seen = _client({"status": 404, "message": "Job not found"}, status=404)
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(httpx.HTTPStatusError) as raised:
                _list_job_outcome_metrics("nope", http_client=http)
        assert raised.value.response.status_code == 404
        assert seen["requests"] == 1

    @pytest.mark.parametrize("job_id", ["", "   "], ids=["empty", "blank"])
    def test_outcome_metrics_blank_job_id_is_rejected_before_any_request(self, job_id):
        http, seen = _client({})
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(ValueError, match="job_id"):
                _list_job_outcome_metrics(job_id, http_client=http)
        assert seen["requests"] == 0

    def test_outcome_metrics_read_rejects_a_metering_key_before_any_request(self):
        http, seen = _client({})
        env = {Config.ENV_REVENIUM_WRITE_API_KEY: METERING_KEY, "REVENIUM_TEAM_ID": "team-1"}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="write-scope"):
                _list_job_outcome_metrics("job-1", http_client=http)
        assert seen["requests"] == 0


class FakeTransactionsServer:
    """The jobs API's transactions read after hypercurrent#8503: cursor paging, size clamped to 1..1000."""

    def __init__(self, total, *, fail_on_request=None):
        self.transactions = [{"transactionId": f"t{n}", "cost": 0.001} for n in range(total)]
        self.fail_on_request = fail_on_request
        self.queries = []
        self.cursors_issued = []

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.queries.append(dict(req.url.params))
        if len(self.queries) == self.fail_on_request:
            return httpx.Response(400, json={"message": "invalid cursor"})
        size = min(max(int(req.url.params.get("size", 1000)), 1), 1000)
        start = self._offset_of(req.url.params.get("cursor"))
        rows = self.transactions[start:start + size]
        has_more = start + size < len(self.transactions)
        cursor = f"opaque~{start + size}~{len(self.cursors_issued)}" if has_more else None
        if cursor:
            self.cursors_issued.append(cursor)
        return httpx.Response(200, json={"transactions": rows, "hasMore": has_more, "cursor": cursor})

    def _offset_of(self, cursor):
        if cursor is None:
            return 0
        return int(cursor.split("~")[1])

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handle))


def _scripted(*bodies):
    queries = []

    def handler(req: httpx.Request) -> httpx.Response:
        queries.append(dict(req.url.params))
        return httpx.Response(200, json=bodies[len(queries) - 1])

    return httpx.Client(transport=httpx.MockTransport(handler)), queries


def _ids(transactions):
    return [t["transactionId"] for t in transactions]


class TestJobTransactionsPaging:
    def test_a_2500_call_job_comes_back_whole_in_three_requests(self):
        server = FakeTransactionsServer(2500)
        with patch.dict(os.environ, ENV, clear=True):
            result = revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=server.client(),
            )
        assert _ids(result["transactions"]) == [f"t{n}" for n in range(2500)]
        assert result["hasMore"] is False
        assert result["cursor"] is None
        assert "totalCount" not in result
        assert len(server.queries) == 3

    def test_a_one_page_job_comes_back_as_the_api_sent_it(self):
        body = {"transactions": [{"transactionId": "t0"}], "hasMore": False, "cursor": None, "dataAsOf": "T1"}
        http, _ = _scripted(body)
        with patch.dict(os.environ, ENV, clear=True):
            result = revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=http,
            )
        assert result == body

    def test_a_many_page_job_keeps_the_last_page_as_sent_with_every_pages_transactions(self):
        http, _ = _scripted(
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": "A", "dataAsOf": "T1"},
            {"transactions": [{"transactionId": "t1"}], "hasMore": False, "cursor": None, "dataAsOf": "T2"},
        )
        with patch.dict(os.environ, ENV, clear=True):
            result = revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=http,
            )
        assert result == {
            "transactions": [{"transactionId": "t0"}, {"transactionId": "t1"}],
            "hasMore": False, "cursor": None, "dataAsOf": "T2",
        }

    def test_the_first_request_sends_no_cursor_and_later_ones_send_the_cursor_back_unchanged(self):
        server = FakeTransactionsServer(2500)
        with patch.dict(os.environ, ENV, clear=True):
            revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=server.client(),
            )
        assert server.queries[0] == {"teamId": "team-1"}
        assert [q.get("cursor") for q in server.queries[1:]] == server.cursors_issued
        assert all(q["teamId"] == "team-1" for q in server.queries)

    @pytest.mark.parametrize("total", [0, 1, 999, 1000])
    def test_a_job_of_1000_calls_or_fewer_takes_one_request(self, total):
        server = FakeTransactionsServer(total)
        with patch.dict(os.environ, ENV, clear=True):
            result = revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=server.client(),
            )
        assert len(result["transactions"]) == total
        assert len(server.queries) == 1

    def test_the_readme_example_yields_the_whole_job(self):
        server = FakeTransactionsServer(2500)
        with patch.dict(os.environ, ENV, clear=True):
            calls = revenium_middleware.get_job_transactions(
                "loan-app-12345", profitstream_base_url=BASE, http_client=server.client(),
            )["transactions"]
        assert len(calls) == 2500

    def test_iter_job_transactions_reads_the_next_page_only_once_the_last_is_used_up(self):
        server = FakeTransactionsServer(2500)
        with patch.dict(os.environ, ENV, clear=True):
            calls = revenium_middleware.iter_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=server.client(),
            )
            assert server.queries == []
            first_page = [next(calls) for _ in range(1000)]
            assert len(server.queries) == 1
            first_of_second_page = next(calls)
            assert len(server.queries) == 2
            rest = list(calls)
        assert _ids(first_page + [first_of_second_page] + rest) == [f"t{n}" for n in range(2500)]
        assert len(server.queries) == 3

    def test_iter_job_transactions_sends_the_page_size_on_every_request(self):
        server = FakeTransactionsServer(250)
        with patch.dict(os.environ, ENV, clear=True):
            calls = list(revenium_middleware.iter_job_transactions(
                "job-1", size=100, profitstream_base_url=BASE, http_client=server.client(),
            ))
        assert len(calls) == 250
        assert [q.get("size") for q in server.queries] == ["100", "100", "100"]
        assert "cursor" not in server.queries[0]

    def test_iter_job_transactions_rejects_a_blank_job_id_when_called(self):
        server = FakeTransactionsServer(1)
        with pytest.raises(ValueError, match="job_id"):
            revenium_middleware.iter_job_transactions("  ", http_client=server.client())
        assert server.queries == []

    def test_get_job_transactions_page_sends_cursor_and_size_and_returns_the_body_as_sent(self):
        body = {"transactions": [{"transactionId": "t7"}], "hasMore": True, "cursor": "next=="}
        http, seen = _client(body)
        with patch.dict(os.environ, ENV, clear=True):
            page = revenium_middleware.get_job_transactions_page(
                "job-1", cursor="abc+/=", size=250, profitstream_base_url=BASE, http_client=http,
            )
        assert page == body
        assert seen["query"] == {"teamId": "team-1", "cursor": "abc+/=", "size": "250"}
        assert seen["raw_path"] == JOBS + "/job-1/transactions"
        assert seen["requests"] == 1

    def test_get_job_transactions_page_without_cursor_or_size_sends_neither(self):
        http, seen = _client({"transactions": [], "hasMore": False, "cursor": None})
        with patch.dict(os.environ, ENV, clear=True):
            revenium_middleware.get_job_transactions_page(
                "job-1", profitstream_base_url=BASE, http_client=http,
            )
        assert seen["query"] == {"teamId": "team-1"}

    def test_paging_the_pages_by_hand_reads_the_whole_job(self):
        server = FakeTransactionsServer(2500)
        http = server.client()
        seen, cursor = [], None
        with patch.dict(os.environ, ENV, clear=True):
            while True:
                page = revenium_middleware.get_job_transactions_page(
                    "job-1", cursor=cursor, profitstream_base_url=BASE, http_client=http,
                )
                seen.extend(page["transactions"])
                if not page["hasMore"]:
                    break
                cursor = page["cursor"]
        assert len(seen) == 2500
        assert page["cursor"] is None

    @pytest.mark.parametrize(
        "cursor", [None, "", ["A"], {"next": "A"}, 7],
        ids=["null", "empty", "list", "object", "number"],
    )
    def test_has_more_without_a_string_cursor_raises_and_sends_no_second_request(self, cursor):
        http, queries = _scripted(
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": cursor},
        )
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="cannot read them"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )
        assert len(queries) == 1

    @pytest.mark.parametrize("paging", [{"cursor": "A"}, {"hasMore": None, "cursor": "A"}])
    def test_a_cursor_without_has_more_raises_instead_of_reading_as_the_last_page(self, paging):
        http, queries = _scripted({"transactions": [{"transactionId": "t0"}], **paging})
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="hasMore"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )
        assert len(queries) == 1

    @pytest.mark.parametrize("has_more", ["true", "false", 1, 0])
    def test_a_has_more_that_is_not_true_or_false_raises(self, has_more):
        http, _ = _scripted({"transactions": [], "hasMore": has_more, "cursor": "A"})
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="hasMore"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )

    @pytest.mark.parametrize(
        "paging", [{"hasMore": None, "cursor": None}, {"hasMore": None}, {"cursor": None}],
        ids=["both-null", "has-more-null", "cursor-null"],
    )
    def test_a_first_answer_with_null_paging_fields_raises_instead_of_reading_as_the_whole_job(self, paging):
        http, queries = _scripted({"transactions": [{"transactionId": "t0"}], **paging})
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="hasMore=None"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )
        assert len(queries) == 1

    @pytest.mark.parametrize(
        "second_page",
        [
            {"transactions": [{"transactionId": "t1"}]},
            {"transactions": [{"transactionId": "t1"}], "totalCount": 2},
            {"transactions": [{"transactionId": "t1"}], "hasMore": None, "cursor": None},
        ],
        ids=["transactions-only", "pre-cursor-shape", "null-paging"],
    )
    def test_a_later_page_without_has_more_raises_instead_of_ending_the_job(self, second_page):
        http, queries = _scripted(
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": "A"},
            second_page,
        )
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="hasMore"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )
        assert [q.get("cursor") for q in queries] == [None, "A"]

    @pytest.mark.parametrize("cursor", ["A", " "])
    def test_has_more_false_with_a_cursor_raises_instead_of_ending_the_job(self, cursor):
        http, queries = _scripted(
            {"transactions": [{"transactionId": "t0"}], "hasMore": False, "cursor": cursor},
        )
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="no more transactions but sent a cursor"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )
        assert len(queries) == 1

    @pytest.mark.parametrize("cursor", [None, ""], ids=["null", "empty"])
    def test_has_more_false_with_no_cursor_is_the_last_page(self, cursor):
        http, queries = _scripted(
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": "A"},
            {"transactions": [{"transactionId": "t1"}], "hasMore": False, "cursor": cursor},
        )
        with patch.dict(os.environ, ENV, clear=True):
            result = revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=http,
            )
        assert _ids(result["transactions"]) == ["t0", "t1"]
        assert result["hasMore"] is False
        assert result["cursor"] == cursor
        assert len(queries) == 2

    @pytest.mark.parametrize(
        "page",
        [
            {"transactions": [{"transactionId": "t0"}], "cursor": "A"},
            {"transactions": [{"transactionId": "t0"}], "hasMore": None, "cursor": None},
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": None},
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": ["A"]},
            {"transactions": [{"transactionId": "t0"}], "hasMore": False, "cursor": "A"},
        ],
        ids=["cursor-without-has-more", "null-paging", "no-cursor", "list-cursor", "has-more-false-with-cursor"],
    )
    def test_iter_yields_nothing_from_a_page_whose_paging_fields_are_refused(self, page):
        http, queries = _scripted(page)
        with patch.dict(os.environ, ENV, clear=True):
            calls = revenium_middleware.iter_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=http,
            )
            with pytest.raises(OutcomeReportingError):
                next(calls)
        assert len(queries) == 1

    def test_iter_yields_nothing_from_a_page_that_repeats_a_cursor(self):
        http, _ = _scripted(
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": "A"},
            {"transactions": [{"transactionId": "t1"}], "hasMore": True, "cursor": "A"},
        )
        yielded = []
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="already sent"):
                for call in revenium_middleware.iter_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                ):
                    yielded.append(call)
        assert _ids(yielded) == ["t0"]

    def test_a_first_answer_with_no_paging_fields_is_the_whole_job(self):
        body = {"transactions": [{"transactionId": "t0"}], "totalCount": 1}
        http, queries = _scripted(body)
        with patch.dict(os.environ, ENV, clear=True):
            result = revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE, http_client=http,
            )
        assert result == body
        assert len(queries) == 1

    def test_a_cursor_repeated_back_raises_instead_of_looping(self):
        http, queries = _scripted(
            {"transactions": [{"transactionId": "t0"}], "hasMore": True, "cursor": "A"},
            {"transactions": [{"transactionId": "t1"}], "hasMore": True, "cursor": "A"},
        )
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="already sent"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )
        assert [q.get("cursor") for q in queries] == [None, "A"]

    def test_a_cursor_cycle_raises_instead_of_looping(self):
        http, queries = _scripted(
            {"transactions": [], "hasMore": True, "cursor": "A"},
            {"transactions": [], "hasMore": True, "cursor": "B"},
            {"transactions": [], "hasMore": True, "cursor": "A"},
        )
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="already sent"):
                list(revenium_middleware.iter_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                ))
        assert len(queries) == 3

    def test_a_failure_part_way_through_raises_and_returns_no_partial_list(self):
        server = FakeTransactionsServer(2500, fail_on_request=2)
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(httpx.HTTPStatusError) as raised:
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=server.client(),
                )
        assert raised.value.response.status_code == 400
        assert len(server.queries) == 2

    def test_a_failure_part_way_through_iteration_raises_after_the_calls_already_yielded(self):
        server = FakeTransactionsServer(2500, fail_on_request=2)
        yielded = []
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(httpx.HTTPStatusError):
                for call in revenium_middleware.iter_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=server.client(),
                ):
                    yielded.append(call)
        assert len(yielded) == 1000

    def test_a_job_read_resolves_the_team_once_for_all_its_pages(self):
        server = FakeTransactionsServer(2500)
        team_reads = []

        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/profitstream/v2/api/teams":
                team_reads.append(req.url.path)
                return httpx.Response(200, json={"_embedded": {"teamResourceList": [{"id": "team-A"}]}})
            return server.handle(req)

        env = {Config.ENV_REVENIUM_WRITE_API_KEY: WRITE_KEY}
        with patch.dict(os.environ, env, clear=True):
            result = revenium_middleware.get_job_transactions(
                "job-1", profitstream_base_url=BASE,
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            )
        assert len(result["transactions"]) == 2500
        assert len(team_reads) == 1
        assert [q["teamId"] for q in server.queries] == ["team-A"] * 3

    @pytest.mark.parametrize("body", [None, [], {"hasMore": False}, {"transactions": None}])
    def test_an_answer_that_is_not_a_page_raises_instead_of_reading_as_an_empty_job(self, body):
        http, queries = _scripted(body)
        with patch.dict(os.environ, ENV, clear=True):
            with pytest.raises(OutcomeReportingError, match="other than a page of transactions"):
                revenium_middleware.get_job_transactions(
                    "job-1", profitstream_base_url=BASE, http_client=http,
                )
        assert len(queries) == 1

    @pytest.mark.parametrize("name", ["get_job_transactions_page", "iter_job_transactions"])
    def test_the_paging_reads_are_public(self, name):
        assert callable(getattr(revenium_middleware, name, None))
        assert name in revenium_middleware.__all__

    @pytest.mark.parametrize(
        "read",
        [
            lambda **kw: revenium_middleware.get_job_transactions_page("job-1", **kw),
            lambda **kw: next(revenium_middleware.iter_job_transactions("job-1", **kw)),
        ],
        ids=["page", "iter"],
    )
    def test_the_paging_reads_reject_a_metering_key_before_any_request(self, read):
        server = FakeTransactionsServer(1)
        env = {Config.ENV_REVENIUM_WRITE_API_KEY: METERING_KEY, "REVENIUM_TEAM_ID": "team-1"}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="write-scope"):
                read(profitstream_base_url=BASE, http_client=server.client())
        assert server.queries == []


@pytest.mark.parametrize("job_id", ["", "   ", ".", ".."], ids=["empty", "blank", "dot", "dot-dot"])
def test_outcome_history_refuses_an_id_that_is_no_job_name_before_reading_a_key(job_id):
    with pytest.raises(ValueError, match="job_id must be"):
        get_outcome_history(job_id, profitstream_base_url=BASE)
