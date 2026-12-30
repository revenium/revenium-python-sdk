"""get_job_cost_breakdown and get_job_cost_detail (BACK-8436)."""
import json
import os
from unittest.mock import patch

import httpx
import pytest

import revenium_middleware
from revenium_middleware._core.config import Config
from revenium_middleware._core.exceptions import OutcomeReportingError

from .test_job_history import BASE, ENV, JOBS, METERING_KEY, WRITE_KEY, _client

BREAKDOWN_ROW = {
    "agenticJobId": "job-1", "tokenCost": 10.5, "modalityCost": 0.4, "toolCost": 1.2,
    "totalCost": 12.1, "totalTokens": 184000,
}
COST_DETAIL = {
    "agenticJobId": "job-1",
    "aiCalls": [{
        "transactionId": "txn-1", "step": "extract", "taskType": "extraction",
        "provider": "anthropic", "model": "claude-sonnet-5-5", "operationType": "CHAT",
        "inputTokens": 1200, "outputTokens": 340, "totalTokens": 1540, "cost": 0.0087,
        "timestamp": "2026-10-01T09:30:00Z",
    }],
    "aiCallsTruncated": False,
    "overhead": {
        "category": "OVERHEAD", "total": 1.25, "perUnit": 0.25,
        "provenance": "DECLARED", "toolCostAttribution": None,
    },
    "attributedCost": 1.2587,
}
COST_READS = [("get_job_cost_breakdown", ["job-1"]), ("get_job_cost_detail", "job-1")]


def _call(name, *args, **kwargs):
    with patch.dict(os.environ, ENV, clear=True):
        return getattr(revenium_middleware, name)(*args, profitstream_base_url=BASE, **kwargs)


def test_cost_breakdown_posts_the_job_ids_and_returns_the_rows():
    http, seen = _client([BREAKDOWN_ROW])
    result = _call("get_job_cost_breakdown", ("job-1", "job-2"), http_client=http)
    assert result == [BREAKDOWN_ROW]
    assert seen["method"] == "POST"
    assert seen["raw_path"] == JOBS + "/cost-breakdown"
    assert seen["query"] == {"teamId": "team-1"}
    assert json.loads(seen["body"]) == {"agenticJobIds": ["job-1", "job-2"]}
    assert seen["headers"]["x-api-key"] == WRITE_KEY
    assert seen["requests"] == 1


def test_cost_breakdown_of_no_jobs_still_posts_an_empty_list():
    http, seen = _client([])
    assert _call("get_job_cost_breakdown", [], http_client=http) == []
    assert seen["method"] == "POST"
    assert json.loads(seen["body"]) == {"agenticJobIds": []}


def test_cost_breakdown_refuses_one_string_before_any_request():
    http, seen = _client([])
    with pytest.raises(ValueError, match="job_ids"):
        _call("get_job_cost_breakdown", "job-1", http_client=http)
    assert seen["requests"] == 0


@pytest.mark.parametrize("job_ids", [b"42", ["job-1", 42], [b"job-1"]], ids=["bytes", "a-number-inside", "bytes-inside"])
def test_cost_breakdown_refuses_ids_that_are_not_strings_before_any_request(job_ids):
    http, seen = _client([])
    with pytest.raises(ValueError, match="job_ids"):
        _call("get_job_cost_breakdown", job_ids, http_client=http)
    assert seen["requests"] == 0


@pytest.mark.parametrize("body", [None, {}, {"content": [BREAKDOWN_ROW]}], ids=["null", "object", "wrapped"])
def test_cost_breakdown_raises_on_an_answer_that_is_not_a_list(body):
    http, _ = _client(body)
    with pytest.raises(OutcomeReportingError, match="/cost-breakdown with something other than a list"):
        _call("get_job_cost_breakdown", ["job-1"], http_client=http)


def test_cost_detail_sends_one_get_and_returns_the_api_json():
    http, seen = _client(COST_DETAIL)
    assert _call("get_job_cost_detail", "loan/42 a", http_client=http) == COST_DETAIL
    assert seen["method"] == "GET"
    assert seen["raw_path"] == JOBS + "/loan%2F42%20a/cost-detail"
    assert seen["query"] == {"teamId": "team-1"}
    assert seen["body"] == ""
    assert seen["headers"]["x-api-key"] == WRITE_KEY
    assert seen["requests"] == 1


@pytest.mark.parametrize("job_id", ["", "   "], ids=["empty", "blank"])
def test_cost_detail_refuses_a_blank_job_id_before_any_request(job_id):
    http, seen = _client({})
    with pytest.raises(ValueError, match="job_id"):
        _call("get_job_cost_detail", job_id, http_client=http)
    assert seen["requests"] == 0


@pytest.mark.parametrize("name, argument", COST_READS)
def test_cost_reads_refuse_a_metering_key_before_any_request(name, argument):
    http, seen = _client({})
    env = {Config.ENV_REVENIUM_WRITE_API_KEY: METERING_KEY, "REVENIUM_TEAM_ID": "team-1"}
    with patch.dict(os.environ, env, clear=True):
        with pytest.raises(ValueError, match="write-scope"):
            getattr(revenium_middleware, name)(argument, profitstream_base_url=BASE, http_client=http)
    assert seen["requests"] == 0


@pytest.mark.parametrize("status", [404, 405])
@pytest.mark.parametrize("name, argument", COST_READS)
def test_cost_reads_raise_without_retrying_where_the_route_does_not_exist(name, argument, status):
    http, seen = _client({"status": status}, status=status)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        _call(name, argument, http_client=http)
    assert raised.value.response.status_code == status
    assert seen["requests"] == 1


def test_cost_breakdown_is_retried_when_the_analytics_store_is_busy():
    http, seen = _client({"status": 503}, status=503)
    with pytest.raises(httpx.HTTPStatusError):
        _call(
            "get_job_cost_breakdown", ["job-1"], http_client=http,
            retry_attempts=2, retry_initial_seconds=0.01, retry_max_seconds=0.02,
        )
    assert seen["requests"] == 2
