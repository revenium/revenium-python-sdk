"""Reads of agentic jobs: the job list, one job, job types, ROI, transactions, conversion funnel, outcome history and outcome metric values."""

import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Set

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
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a non-empty string")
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


_JobsRead = Callable[[str, Optional[Mapping[str, Any]]], Any]


def _read_jobs_api(
    path: str,
    query: Optional[Mapping[str, Any]] = None,
    **connection: Any,
) -> Any:
    with _jobs_reader(**connection) as read:
        return read(path, query)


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

        def read(path: str, query: Optional[Mapping[str, Any]] = None) -> Any:
            params = {"teamId": resolved_team}
            params.update({name: str(value) for name, value in (query or {}).items() if value is not None})
            response = _request_with_retry(
                client,
                "GET",
                f"{base_url.rstrip('/')}/profitstream/v2/api/jobs{path}",
                params=params,
                body=None,
                api_key=key,
                **retry_kwargs,
            )
            return response.json() if response is not None and response.content else None

        yield read
    finally:
        if owns_client:
            client.close()


def _job_path(job_id: str, suffix: str = "") -> str:
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a non-empty string")
    return "/" + urllib.parse.quote(job_id, safe="") + suffix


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
