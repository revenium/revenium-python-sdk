"""The reads under /v2/api/jobs/roi: ROI across a team's jobs, and unit economics (BACK-8437)."""
import os
from unittest.mock import patch

import httpx
import pytest

import revenium_middleware
from revenium_middleware._core.config import Config
from revenium_middleware._core.exceptions import OutcomeReportingError

from .test_job_history import BASE, ENV, JOBS, METERING_KEY, WRITE_KEY, _client

ROI = JOBS + "/roi"
WINDOW = {"start_date": "2026-10-01T00:00:00Z", "end_date": "2026-10-31T23:59:59Z"}
WINDOW_QUERY = {
    "teamId": "team-1", "startDate": "2026-10-01T00:00:00Z", "endDate": "2026-10-31T23:59:59Z",
}
UNIT_ECONOMICS = {
    "jobType": "claims", "units": 1200, "totalCost": 950.25, "costPerUnit": 0.79, "savings": None,
}
ROI_READS = [
    ("get_job_roi_totals", (), WINDOW, "/kpi", {"totalJobs": 128, "totalCost": 412.5, "roi": 1209.09}),
    ("list_job_roi_by_type", (), WINDOW, "/types", [{"jobType": "claims", "totalJobs": 64, "roi": 1181.14}]),
    (
        "list_job_roi_trends", (), WINDOW, "/trends",
        [{"timestamp": "2026-10-01T00:00:00Z", "jobType": "claims", "cost": 12.5, "jobCount": 9}],
    ),
    ("list_top_jobs_by_value", (), WINDOW, "/top-by-value", [{"agenticJobId": "job-1", "outcomeValue": 1250}]),
    (
        "get_job_cost_composition", (), WINDOW, "/cost-composition",
        {"slices": [{"name": "AI Tokens", "cost": 380.25, "category": "AI_TOKENS"}], "totalCost": 380.25},
    ),
    ("list_job_roi_types", (), {}, "/job-types", ["claims", "loan_processing"]),
    ("get_job_type_unit_economics", ("claims",), WINDOW, "/types/claims/unit-economics", UNIT_ECONOMICS),
    ("list_job_type_unit_economics", (), WINDOW, "/unit-economics", [UNIT_ECONOMICS]),
]
READ_IDS = [name for name, *_ in ROI_READS]
LIST_READS = [(name, window) for name, _, window, _, body in ROI_READS if isinstance(body, list)]
WINDOWED_READS = [(name, args) for name, args, window, *_ in ROI_READS if window]


def _call(name, *args, **kwargs):
    with patch.dict(os.environ, ENV, clear=True):
        return getattr(revenium_middleware, name)(*args, profitstream_base_url=BASE, **kwargs)


@pytest.mark.parametrize("name, args, window, path, body", ROI_READS, ids=READ_IDS)
def test_each_roi_read_sends_one_get_and_returns_the_api_json(name, args, window, path, body):
    http, seen = _client(body)
    assert _call(name, *args, http_client=http, **window) == body
    assert seen["method"] == "GET"
    assert seen["raw_path"] == ROI + path
    assert seen["query"] == (WINDOW_QUERY if window else {"teamId": "team-1"})
    assert seen["headers"]["x-api-key"] == WRITE_KEY
    assert seen["requests"] == 1


@pytest.mark.parametrize("body", [None, {}, {"content": []}], ids=["null", "object", "wrapped"])
@pytest.mark.parametrize("name, window", LIST_READS)
def test_list_reads_raise_on_an_answer_that_is_not_a_list(name, window, body):
    http, _ = _client(body)
    with pytest.raises(OutcomeReportingError, match="with something other than a list"):
        _call(name, http_client=http, **window)


@pytest.mark.parametrize(
    "name", ["get_job_roi_totals", "list_job_roi_by_type", "list_job_roi_trends", "get_job_cost_composition"],
)
def test_job_type_filters_the_reads_that_take_it(name):
    http, seen = _client([])
    _call(name, job_type="claims", http_client=http, **WINDOW)
    assert seen["query"] == {**WINDOW_QUERY, "jobType": "claims"}


def test_job_types_given_as_a_list_are_sent_separated_by_commas():
    http, seen = _client([])
    _call("list_job_roi_by_type", job_types=["claims", "loan_processing"], http_client=http, **WINDOW)
    assert seen["query"] == {**WINDOW_QUERY, "jobTypes": "claims,loan_processing"}


@pytest.mark.parametrize("job_types", ["claims", ""], ids=["name", "empty"])
def test_job_types_given_as_one_string_are_refused_before_any_request(job_types):
    http, seen = _client([])
    with pytest.raises(ValueError, match="job_types"):
        _call("list_job_roi_by_type", job_types=job_types, http_client=http, **WINDOW)
    assert seen["requests"] == 0


def test_job_types_holding_a_comma_are_refused_before_any_request():
    http, seen = _client([])
    with pytest.raises(ValueError, match="pass it as job_type"):
        _call("list_job_roi_by_type", job_types=["claims", "loans, home"], http_client=http, **WINDOW)
    assert seen["requests"] == 0


@pytest.mark.parametrize("names", [[""], ["claims", "  "]], ids=["only-blank", "one-blank"])
def test_job_types_holding_a_blank_name_are_refused_before_any_request(names):
    http, seen = _client([])
    with pytest.raises(ValueError, match="blank name"):
        _call("list_job_roi_by_type", job_types=names, http_client=http, **WINDOW)
    assert seen["requests"] == 0


def test_job_type_holding_a_comma_is_sent_whole():
    http, seen = _client([])
    _call("list_job_roi_by_type", job_type="loans, home", http_client=http, **WINDOW)
    assert seen["query"] == {**WINDOW_QUERY, "jobType": "loans, home"}


def test_top_jobs_limit_is_sent_when_given():
    http, seen = _client([])
    _call("list_top_jobs_by_value", limit=20, http_client=http, **WINDOW)
    assert seen["query"] == {**WINDOW_QUERY, "limit": "20"}


def test_unit_economics_job_type_is_escaped_into_one_path_segment():
    http, seen = _client({})
    _call("get_job_type_unit_economics", "loans/home a", http_client=http, **WINDOW)
    assert seen["raw_path"] == ROI + "/types/loans%2Fhome%20a/unit-economics"


@pytest.mark.parametrize("job_type", ["", "   ", ".", ".."], ids=["empty", "blank", "dot", "dot-dot"])
def test_unit_economics_refuse_a_job_type_that_is_no_path_segment_before_any_request(job_type):
    http, seen = _client({})
    with pytest.raises(ValueError, match="job_type must be"):
        _call("get_job_type_unit_economics", job_type, http_client=http, **WINDOW)
    assert seen["requests"] == 0


@pytest.mark.parametrize("missing", ["start_date", "end_date"])
@pytest.mark.parametrize("name, args", WINDOWED_READS)
def test_windowed_reads_need_both_dates(name, args, missing):
    http, seen = _client({})
    window = {key: value for key, value in WINDOW.items() if key != missing}
    with pytest.raises(TypeError, match=missing):
        _call(name, *args, http_client=http, **window)
    assert seen["requests"] == 0


@pytest.mark.parametrize("name, args, window, path, body", ROI_READS, ids=READ_IDS)
def test_roi_reads_refuse_a_metering_key_before_any_request(name, args, window, path, body):
    http, seen = _client(body)
    env = {Config.ENV_REVENIUM_WRITE_API_KEY: METERING_KEY, "REVENIUM_TEAM_ID": "team-1"}
    with patch.dict(os.environ, env, clear=True):
        with pytest.raises(ValueError, match="write-scope"):
            getattr(revenium_middleware, name)(*args, profitstream_base_url=BASE, http_client=http, **window)
    assert seen["requests"] == 0


@pytest.mark.parametrize("name, args, window, path, body", ROI_READS, ids=READ_IDS)
def test_roi_reads_raise_without_retrying_where_the_route_does_not_exist(name, args, window, path, body):
    http, seen = _client({"status": 404}, status=404)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        _call(name, *args, http_client=http, **window)
    assert raised.value.response.status_code == 404
    assert seen["requests"] == 1
