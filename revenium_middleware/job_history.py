"""Reads of agentic jobs: the job list, one job, job types, ROI, costs, transactions, conversion funnel, outcome history and outcome metric values."""

import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set

import httpx

from ._core.config import get_profitstream_base_url, resolve_write_api_key
from ._core.exceptions import OutcomeReportingError
from ._core.outcomes import (
    _request_with_retry,
    get_outcome_history_request,
    resolve_team_id,
    validate_outcome_key,
)


@dataclass(frozen=True)
class JobOutcomeAmendment:
    """One row of a job's outcome history; sequence 1 is the initial report."""

    amendment_sequence: int
    execution_status: str
    outcome_type: Optional[str] = None
    outcome_value: Optional[float] = None
    outcome_currency: Optional[str] = None
    outcome_metadata: Optional[str] = None
    reported_by: Optional[str] = None
    reported_at: Optional[datetime] = None
    reason: Optional[str] = None  # None for the initial report (sequence=1)
    # The outcome's own business failure/cancellation explanation, distinct from
    # ``reason`` above (this amendment's audit justification). Kept last and
    # defaulted so positional construction of the earlier fields still works.
    outcome_reason: Optional[str] = None


def get_outcome_history(
    job_id: str,
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[JobOutcomeAmendment]:
    """Return a job's full outcome history, ordered by amendment_sequence ASC.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.

    The retry knobs match ``JobContext``: omit them for the default bounded
    schedule, or pass any of them to tune this GET's transient-error retry.
    """
    _path_segment("job_id", job_id)
    key = resolve_write_api_key(api_key)
    if not key:
        raise OutcomeReportingError(
            "No API key available: pass api_key= or set REVENIUM_WRITE_API_KEY "
            "(REVENIUM_OUTCOME_API_KEY is a deprecated fallback; write-scope "
            "rev_sk_ key required)."
        )
    key = validate_outcome_key(key)
    base_url = get_profitstream_base_url(profitstream_base_url)
    retry_kwargs: Dict[str, Any] = {}
    if retry_attempts is not None:
        retry_kwargs["retry_attempts"] = retry_attempts
    if retry_initial_seconds is not None:
        retry_kwargs["retry_initial_seconds"] = retry_initial_seconds
    if retry_max_seconds is not None:
        retry_kwargs["retry_max_seconds"] = retry_max_seconds
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=60.0)
    try:
        resolved_team = resolve_team_id(team_id or "", key, client, base_url, use_env=True)
        if not resolved_team:
            raise OutcomeReportingError(
                "Could not resolve team_id: pass team_id= or set REVENIUM_TEAM_ID."
            )
        response = get_outcome_history_request(
            client, base_url, job_id, team_id=resolved_team, api_key=key,
            **retry_kwargs,
        )
        return _parse_history(response.json())
    finally:
        if owns_client:
            client.close()


def _parse_history(data: Any) -> List[JobOutcomeAmendment]:
    # The backend returns a bare JSON array of JobOutcomeRevisionResource;
    # tolerate a HAL-style wrapper keyed by the Spring relation name.
    if isinstance(data, dict):
        data = data.get("_embedded", {}).get("jobOutcomeRevisionResourceList", [])
    rows = data if isinstance(data, list) else []
    parsed = [
        JobOutcomeAmendment(
            amendment_sequence=int(row.get("sequence", 0)),
            execution_status=row.get("executionStatus", ""),
            outcome_type=row.get("outcomeType"),
            outcome_value=row.get("outcomeValue"),
            outcome_currency=row.get("outcomeCurrency"),
            outcome_metadata=row.get("outcomeMetadata"),
            reported_by=row.get("reportedBy"),
            reported_at=_parse_dt(row.get("reportedAt")),
            reason=row.get("reason"),
            outcome_reason=row.get("outcomeReason"),
        )
        for row in rows
    ]
    return sorted(parsed, key=lambda a: a.amendment_sequence)


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


_JobsRead = Callable[..., Any]


def _read_jobs_api(
    path: str,
    query: Optional[Mapping[str, Any]] = None,
    body: Optional[Dict[str, Any]] = None,
    **connection: Any,
) -> Any:
    with _jobs_reader(**connection) as read:
        return read(path, query, body)


def _read_jobs_list(path: str, query: Optional[Mapping[str, Any]] = None, **connection: Any) -> List[Any]:
    data = _read_jobs_api(path, query, **connection)
    if not isinstance(data, list):
        raise OutcomeReportingError(
            f"The jobs API answered {path} with something other than a list; "
            "stopped rather than report it as empty."
        )
    return data


@contextmanager
def _jobs_reader(
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Iterator[_JobsRead]:
    key = resolve_write_api_key(api_key)
    if not key:
        raise OutcomeReportingError(
            "No API key available: pass api_key= or set REVENIUM_WRITE_API_KEY "
            "(REVENIUM_OUTCOME_API_KEY is a deprecated fallback; write-scope "
            "rev_sk_ key required)."
        )
    key = validate_outcome_key(key)
    base_url = get_profitstream_base_url(profitstream_base_url)
    retry_kwargs: Dict[str, Any] = {}
    if retry_attempts is not None:
        retry_kwargs["retry_attempts"] = retry_attempts
    if retry_initial_seconds is not None:
        retry_kwargs["retry_initial_seconds"] = retry_initial_seconds
    if retry_max_seconds is not None:
        retry_kwargs["retry_max_seconds"] = retry_max_seconds
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=60.0)
    try:
        resolved_team = resolve_team_id(team_id or "", key, client, base_url, use_env=True)
        if not resolved_team:
            raise OutcomeReportingError(
                "Could not resolve team_id: pass team_id= or set REVENIUM_TEAM_ID."
            )

        def read(
            path: str,
            query: Optional[Mapping[str, Any]] = None,
            body: Optional[Dict[str, Any]] = None,
        ) -> Any:
            params = {"teamId": resolved_team}
            params.update({name: str(value) for name, value in (query or {}).items() if value is not None})
            response = _request_with_retry(
                client,
                "GET" if body is None else "POST",
                f"{base_url.rstrip('/')}/profitstream/v2/api/jobs{path}",
                params=params,
                body=body,
                api_key=key,
                **retry_kwargs,
            )
            return response.json() if response is not None and response.content else None

        yield read
    finally:
        if owns_client:
            client.close()


def _path_segment(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if value in (".", ".."):
        raise ValueError(f"{name} must be a name, not {value!r}, which would address another endpoint")
    return "/" + urllib.parse.quote(value, safe="")


def _job_path(job_id: str, suffix: str = "") -> str:
    return _path_segment("job_id", job_id) + suffix


def _string_list(name: str, values: Sequence[str]) -> List[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a list of strings, not one string")
    items = list(values)
    if any(not isinstance(item, str) for item in items):
        raise ValueError(f"{name} must hold only strings")
    return items


def _page(data: Any, embedded_list: str = "jobResourceList") -> Dict[str, Any]:
    # The API answers a Spring HAL page, which omits ``_embedded`` when empty;
    # a plain ``content`` page is accepted too, as the Go and Node SDKs do.
    body = data if isinstance(data, dict) else {}
    content = body.get("content")
    if not isinstance(content, list):
        embedded = body.get("_embedded")
        content = embedded.get(embedded_list) if isinstance(embedded, dict) else None
    if not isinstance(content, list):
        content = []
    page = body.get("page")
    if not isinstance(page, dict):
        page = {
            "size": body.get("size", len(content)),
            "totalElements": body.get("totalElements", len(content)),
            "totalPages": body.get("totalPages", 1),
            "number": body.get("number", 0),
        }
    return {"content": content, "page": page}


def list_jobs(
    *,
    job_type: Optional[str] = None,
    execution_status: Optional[str] = None,
    outcome_type: Optional[str] = None,
    environment: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    page: Optional[int] = None,
    size: Optional[int] = None,
    sort: Optional[str] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return one page of jobs as ``{"content": [job, ...], "page": {...}}``.

    Only the filters you pass are sent. ``page`` is 0-based; dates are ISO 8601
    strings passed through as given. Each job is the API's JSON (camelCase).

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    query = {
        "type": job_type,
        "executionStatus": execution_status,
        "outcomeType": outcome_type,
        "environment": environment,
        "startDate": start_date,
        "endDate": end_date,
        "page": page,
        "size": size,
        "sort": sort,
    }
    return _page(_read_jobs_api(
        "", query, team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    ))


def get_job(
    job_id: str,
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return one job as the API's JSON, including its ``entityVersion``.

    A job that does not exist raises ``httpx.HTTPStatusError`` (404). An id
    equal to ``types`` or ``conversion-funnel`` reaches those routes on the
    server instead of a job.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_api(
        _job_path(job_id), team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def list_job_outcome_metrics(
    job_id: str,
    *,
    page: Optional[int] = None,
    size: Optional[int] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return one page of a job's outcome metric values as ``{"content": [value, ...], "page": {...}}``.

    These are the values recorded by ``append_outcome_metrics`` and by
    ``metrics=`` on ``report_outcome`` / ``amend_outcome``. Each value is the
    API's JSON (camelCase) as the server recorded it: ``key``, ``value``,
    ``provenance``, ``recordedBy``, ``source``, ``recordedAt``, ``active``
    and ``reason`` (which may be null). ``page`` is 0-based. ``size`` is the
    number of values per page, at most 100; a larger size is served as 100.
    Only the arguments you pass are sent; the server defaults to page 0 and
    size 100.

    As the API documents it: values are listed by the time the API server
    recorded each one, then by id, so a correction is not guaranteed to list
    after the value it replaced. A value you corrected stays in the list with
    ``active`` set to false. A value being saved while you read a page can
    appear only on a later read, and a value that commits between two page
    reads can shift the later pages so that one value repeats and another is
    skipped; to read every value exactly once, read all pages after writes to
    the job have stopped. A job with no values returns an empty page with no
    ``_embedded`` field, returned here with ``content`` empty.

    A job or team that does not exist raises ``httpx.HTTPStatusError`` (404),
    as does a negative ``page`` or a ``size`` below 1 (422).

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _page(_read_jobs_api(
        _job_path(job_id, "/outcome/metrics"), {"page": page, "size": size},
        team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    ), embedded_list="jobOutcomeMetricResourceList")


def get_job_types(
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[str]:
    """Return the job types the team has used.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    data = _read_jobs_api(
        "/types", team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )
    return data if isinstance(data, list) else []


def get_job_roi(
    job_id: str,
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return a job's return on investment (``roi``, ``totalCost``, ``outcomeValue``, tokens).

    ``transactionCount`` is the job's total number of AI calls.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_api(
        _job_path(job_id, "/roi"), team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def get_job_cost_breakdown(
    job_ids: Sequence[str],
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return what each of up to 100 jobs cost, one row per job in the order asked.

    Each row splits ``totalCost`` into ``tokenCost``, ``modalityCost`` (image,
    video and audio calls) and ``toolCost`` (tool and human charges), and
    carries ``totalTokens``. A job with no counted call and no charge, and an
    id that names no job of the team, has no row, so match rows by
    ``agenticJobId``. The API refuses more than 100 ids with a 400.

    An answer that is JSON but not a list raises ``OutcomeReportingError``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_list(
        "/cost-breakdown", body={"agenticJobIds": _string_list("job_ids", job_ids)},
        team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def get_job_cost_detail(
    job_id: str,
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return a job's AI calls with their costs, and the overhead its job type declares.

    ``aiCalls`` lists at most 5,000 calls, oldest first; ``aiCallsTruncated``
    is true when the job has more. ``overhead`` is null when the job type
    declares none. ``attributedCost`` is the cost of every counted call plus
    the overhead, without tool and human charges, so it can differ from the
    ``totalCost`` of ``get_job_roi``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_api(
        _job_path(job_id, "/cost-detail"), team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def get_job_transactions(
    job_id: str,
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return every AI call of a job as ``{"transactions": [...], "hasMore": False, "cursor": None}``.

    Reads the job page by page, following the server's ``cursor`` while it
    answers ``hasMore``. Returns the last page as the API sent it, with
    ``transactions`` holding the calls of every page in order, so any other
    top-level field the API sends reaches the caller as it does on the last
    page. A job of 1,000 calls or fewer takes one request and comes back as
    sent. For a large job, read it lazily with ``iter_job_transactions`` or
    page by page with ``get_job_transactions_page``. The job's total number
    of calls is ``transactionCount`` in ``get_job_roi``.

    Any failed request raises, so a returned list is always the whole job. A
    page whose ``hasMore`` is not true or false, a page that says ``hasMore``
    without a new cursor string, a page that says no more but still carries
    a cursor, or an answer that is not a page of transactions, raises
    ``OutcomeReportingError`` rather than return part of the job. A first
    answer with neither ``hasMore`` nor ``cursor`` (a jobs API that does not
    page yet) is the whole job.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    path = _job_path(job_id, "/transactions")
    transactions: List[Dict[str, Any]] = []
    last_page: Dict[str, Any] = {}
    with _jobs_reader(
        team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    ) as read:
        for page in _transaction_pages(read, job_id, path, None):
            transactions.extend(page["transactions"])
            last_page = page
    return {**last_page, "transactions": transactions}


def get_job_transactions_page(
    job_id: str,
    *,
    cursor: Optional[str] = None,
    size: Optional[int] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return one page of a job's AI calls as ``{"transactions": [...], "hasMore": bool, "cursor": str | None}``.

    Omit ``cursor`` for the first page. While ``hasMore`` is true, pass the
    returned ``cursor`` back unchanged to read the next page; it is opaque, so
    do not build or edit it (the server answers 400 ``invalid cursor`` to one
    it cannot read). ``cursor`` is ``None`` on the last page. ``size`` is the
    page size; the server defaults it to 1,000 and keeps it within 1..1,000.

    The page is the API's JSON as sent. The job's total number of calls is
    ``transactionCount`` in ``get_job_roi``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_api(
        _job_path(job_id, "/transactions"), {"cursor": cursor, "size": size},
        team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def iter_job_transactions(
    job_id: str,
    *,
    size: Optional[int] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield a job's AI calls one at a time, reading the next page only when the last one is used up.

    Nothing is requested until the first item is asked for. ``size`` is the
    page size; the server defaults it to 1,000 and keeps it within 1..1,000.
    A failed request raises from the iteration after the calls already
    yielded, and so does a page whose ``hasMore`` is not true or false, a
    page that says ``hasMore`` without a new cursor string, a page that says
    no more but still carries a cursor, or an answer that is not a page of
    transactions (``OutcomeReportingError``); the calls of a refused page are
    not yielded. The job's total number of calls is
    ``transactionCount`` in ``get_job_roi``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _iter_transactions(
        job_id, _job_path(job_id, "/transactions"), size,
        team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def _iter_transactions(
    job_id: str, path: str, size: Optional[int], **connection: Any,
) -> Iterator[Dict[str, Any]]:
    with _jobs_reader(**connection) as read:
        for page in _transaction_pages(read, job_id, path, size):
            yield from page["transactions"]


def _transaction_pages(
    read: _JobsRead, job_id: str, path: str, size: Optional[int],
) -> Iterator[Dict[str, Any]]:
    cursor: Optional[str] = None
    cursors_sent: Set[str] = set()
    while True:
        page = read(path, {"cursor": cursor, "size": size})
        if not isinstance(page, dict) or not isinstance(page.get("transactions"), list):
            raise OutcomeReportingError(
                f"The jobs API answered for job {job_id!r} with something other than "
                "a page of transactions; stopped rather than report the job as "
                "having no more calls."
            )
        next_cursor = _next_cursor(page, job_id, first_page=cursor is None)
        if next_cursor in cursors_sent:
            raise OutcomeReportingError(
                f"The jobs API sent job {job_id!r} a cursor it had already sent; "
                "stopped rather than read the same transactions again."
            )
        yield page
        if next_cursor is None:
            return
        cursors_sent.add(next_cursor)
        cursor = next_cursor


def _next_cursor(page: Dict[str, Any], job_id: str, first_page: bool) -> Optional[str]:
    """The cursor that reads the page after ``page``, or ``None`` when ``page`` is the last one."""
    # A jobs API from before cursor paging answers the whole job at once, with neither field.
    if first_page and "hasMore" not in page and "cursor" not in page:
        return None
    has_more, cursor = page.get("hasMore"), page.get("cursor")
    if not isinstance(has_more, bool):
        raise OutcomeReportingError(
            f"The jobs API answered for job {job_id!r} with hasMore={has_more!r}, "
            "which does not say whether more transactions follow; stopped rather "
            "than return part of the job."
        )
    if has_more and not (isinstance(cursor, str) and cursor):
        raise OutcomeReportingError(
            f"The jobs API said job {job_id!r} has more transactions but sent "
            f"cursor={cursor!r}, which cannot read them; stopped rather than return "
            "part of the job."
        )
    if not has_more and cursor not in (None, ""):
        raise OutcomeReportingError(
            f"The jobs API said job {job_id!r} has no more transactions but sent "
            "a cursor for a next page; stopped rather than return part of the job."
        )
    return cursor if has_more else None


def get_conversion_funnel(
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    job_type: Optional[str] = None,
    environment: Optional[str] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return the conversion funnel: job counts by outcome plus success and conversion rates.

    Only the filters you pass are sent; dates are ISO 8601 strings.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    query = {
        "startDate": start_date,
        "endDate": end_date,
        "jobType": job_type,
        "environment": environment,
    }
    return _read_jobs_api(
        "/conversion-funnel", query, team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def get_job_roi_totals(
    *,
    start_date: str,
    end_date: str,
    job_type: Optional[str] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return job counts, costs, value and ``roi`` over a window, in one total.

    Counts and value cover the jobs created in the window. Costs cover the AI
    calls and charges dated in it, whenever the job was created, so they can
    include jobs that ``totalJobs`` does not. Without ``job_type``, every tool
    and human charge of the team counts. ``roi`` is in percent;
    ``conversionRate`` and ``deflectionRate`` are from 0 to 1. ``start_date``
    and ``end_date`` are inclusive ISO 8601 instants, at most 366 days apart.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    query = {
        "startDate": start_date,
        "endDate": end_date,
        "jobType": job_type,
    }
    return _read_jobs_api(
        "/roi/kpi", query, team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def list_job_roi_by_type(
    *,
    start_date: str,
    end_date: str,
    job_type: Optional[str] = None,
    job_types: Optional[Sequence[str]] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return one row of job counts, costs, value and ``roi`` per job type over a window.

    Counts cover the jobs created in the window; ``totalValue`` can also hold
    values recorded in it for other jobs or for a period. Costs cover the AI
    calls and charges dated in it, whenever the job was created, so a job type
    with only AI calls in the window has a row with ``totalJobs`` 0. The job
    type worth the most for its cost comes first. ``roi`` is in percent and
    ``successRate`` from 0 to 1. Pass ``job_type``, ``job_types`` or both to
    narrow the rows; a row must match both, and an empty ``job_types`` filters
    nothing. A name with a comma can only be passed as ``job_type``.
    ``start_date`` and ``end_date`` are inclusive ISO 8601 instants, at most
    366 days apart.

    An answer that is JSON but not a list raises ``OutcomeReportingError``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    names = None if job_types is None else _string_list("job_types", job_types)
    if names and any(not name.strip() for name in names):
        raise ValueError("job_types cannot hold a blank name")
    if names and any("," in name for name in names):
        raise ValueError("job_types cannot hold a name with a comma; pass it as job_type")
    query = {
        "startDate": start_date,
        "endDate": end_date,
        "jobType": job_type,
        "jobTypes": None if names is None else ",".join(names),
    }
    return _read_jobs_list(
        "/roi/types", query, team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def list_job_roi_trends(
    *,
    start_date: str,
    end_date: str,
    job_type: Optional[str] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return cost, value and ``roi`` over time, one point per time bucket and job type.

    The oldest bucket comes first; the API picks the bucket size from the
    length of the window. ``jobCount`` and ``value`` cover the jobs created in
    the window. ``cost`` covers the AI calls made in it, whenever the job was
    created, without tool and human charges, so a point can hold a cost with
    ``jobCount`` 0. ``roi`` is in percent. ``start_date`` and ``end_date`` are
    inclusive ISO 8601 instants, at most 366 days apart.

    An answer that is JSON but not a list raises ``OutcomeReportingError``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    query = {
        "startDate": start_date,
        "endDate": end_date,
        "jobType": job_type,
    }
    return _read_jobs_list(
        "/roi/trends", query, team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def list_top_jobs_by_value(
    *,
    start_date: str,
    end_date: str,
    limit: Optional[int] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return the jobs of highest value among those created in a window, highest first.

    Only jobs with an AI call in the window and a value above zero are listed.
    ``limit`` is from 1 to 100; the API defaults it to 5. ``totalCost`` holds
    the job's AI calls in the window only, without tool and human charges, and
    ``roi`` is in percent. ``start_date`` and ``end_date`` are inclusive ISO
    8601 instants, at most 366 days apart.

    An answer that is JSON but not a list raises ``OutcomeReportingError``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    query = {
        "startDate": start_date,
        "endDate": end_date,
        "limit": limit,
    }
    return _read_jobs_list(
        "/roi/top-by-value", query, team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def get_job_cost_composition(
    *,
    start_date: str,
    end_date: str,
    job_type: Optional[str] = None,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return what jobs cost in a window, as ``totalCost`` and its ``slices``.

    One slice is for token-priced AI calls, one for image, video and audio
    calls, and one for each tool; declared overhead has none. Calls and charges
    count by their own date, whenever the job was created. Without
    ``job_type``, every tool and human charge of the team counts.
    ``start_date`` and ``end_date`` are inclusive ISO 8601 instants, at most
    366 days apart.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    query = {
        "startDate": start_date,
        "endDate": end_date,
        "jobType": job_type,
    }
    return _read_jobs_api(
        "/roi/cost-composition", query, team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def list_job_roi_types(
    *,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[str]:
    """Return the job types the ROI reads can filter by, at most 1,000.

    Unlike ``get_job_types``, the list also holds registered job types that no
    job has used, and names are trimmed and in lower case.

    An answer that is JSON but not a list raises ``OutcomeReportingError``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_list(
        "/roi/job-types", team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def get_job_type_unit_economics(
    job_type: str,
    *,
    start_date: str,
    end_date: str,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Return what one registered job type cost per unit of work in a window.

    The answer holds the units, cost by kind, savings against the baseline in
    force at ``end_date``, quality, value and each week of the window.
    ``costPerUnit`` is null when no unit was recorded. Units, AI calls and
    charges count by their own date, whenever the job was created;
    ``totalJobs`` counts the jobs created in the window. A job type that is not
    registered raises ``httpx.HTTPStatusError`` (404). For the settings
    declared on a job type, see ``get_job_type_economics``. ``start_date`` and
    ``end_date`` are inclusive ISO 8601 instants, at most 366 days apart.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_api(
        "/roi/types" + _path_segment("job_type", job_type) + "/unit-economics",
        {"startDate": start_date, "endDate": end_date},
        team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )


def list_job_type_unit_economics(
    *,
    start_date: str,
    end_date: str,
    team_id: Optional[str] = None,
    api_key: Optional[str] = None,
    profitstream_base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
    retry_attempts: Optional[int] = None,
    retry_initial_seconds: Optional[float] = None,
    retry_max_seconds: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return one row of unit economics per registered job type, in name order.

    Each row counts as ``get_job_type_unit_economics`` does. A job type with
    nothing recorded in the window has a row of zeros. The cost of job types
    that are not registered, which the API sends in a response header, is not
    returned. ``start_date`` and ``end_date`` are inclusive ISO 8601 instants,
    at most 366 days apart.

    An answer that is JSON but not a list raises ``OutcomeReportingError``.

    Requires a write-scope API key (``rev_sk_``): explicit ``api_key`` >
    ``REVENIUM_WRITE_API_KEY`` > ``REVENIUM_OUTCOME_API_KEY`` (deprecated
    fallback) > ``REVENIUM_METERING_API_KEY``.
    """
    return _read_jobs_list(
        "/roi/unit-economics", {"startDate": start_date, "endDate": end_date},
        team_id=team_id, api_key=api_key,
        profitstream_base_url=profitstream_base_url, http_client=http_client,
        retry_attempts=retry_attempts, retry_initial_seconds=retry_initial_seconds,
        retry_max_seconds=retry_max_seconds,
    )
