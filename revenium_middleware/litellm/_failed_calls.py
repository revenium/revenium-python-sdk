"""What the record of a failed LiteLLM call says about the failure, in client mode and on the proxy alike."""

import logging
from typing import Dict, Optional, Tuple

import httpx
import litellm.exceptions
import openai

from revenium_middleware._core.error_text import QuotesRequest, is_http_exception
from revenium_middleware._core.failed_calls import CallFailure, exception_chain, failure_of, raised_from_any

__all__ = ["litellm_call_failure", "proxy_failure_record_fields"]

logger = logging.getLogger("revenium_middleware")

_NO_SERVER_ANSWERED = (openai.APIConnectionError, httpx.TransportError)
_STATUSES_LITELLM_GIVES_UNANSWERED_CALLS = frozenset({500, 408})
_LITELLM_MAPPED_ERRORS = tuple(
    cls for cls in vars(litellm.exceptions).values()
    if isinstance(cls, type) and issubclass(cls, openai.OpenAIError)
    and cls.__module__ == litellm.exceptions.__name__
)
_UNDECIDED = object()


def _litellm_gives_unanswered_calls(status: object) -> bool:
    return isinstance(status, int) and status in _STATUSES_LITELLM_GIVES_UNANSWERED_CALLS


def _status_the_link_proves(link: BaseException):
    """The status ``link`` shows a server sent, None when it shows no server
    answered, or ``_UNDECIDED``. A status LiteLLM or an SDK mapped an answer
    to is no proof: an Anthropic 529 is mapped to 500."""
    if isinstance(link, httpx.HTTPStatusError):
        return link.response.status_code
    if isinstance(link, httpx.TransportError):
        return None
    if not isinstance(link, openai.OpenAIError) and is_http_exception(link):
        return link.status_code
    return _UNDECIDED


def _status_in_the_last_attempt(error: BaseException, outer: Optional[BaseException]) -> Tuple[object, bool]:
    """The nearest status ``error``'s chain proves, or ``_UNDECIDED``, and
    whether the walk stopped at an earlier attempt.

    LiteLLM raises a retried call's error while handling the previous
    attempt's, and that one is a LiteLLM exception again, so the walk never
    goes below a LiteLLM exception it meets past ``error`` itself.
    """
    seen = {id(e) for e in exception_chain(outer)}
    level = [error]
    reached_an_earlier_attempt = False
    while level:
        below = []
        for link in level:
            if link is None or id(link) in seen:
                continue
            seen.add(id(link))
            if link is not error and isinstance(link, _LITELLM_MAPPED_ERRORS):
                reached_an_earlier_attempt = True
                continue
            status = _status_the_link_proves(link)
            if status is not _UNDECIDED:
                return status, reached_an_earlier_attempt
            below.extend((link.__cause__, link.__context__))
        level = below
    return _UNDECIDED, reached_an_earlier_attempt


def _status_the_provider_sent(error: BaseException, outer: Optional[BaseException]) -> Optional[int]:
    """The status the server sent for the call's last attempt, None when none did.

    When the last attempt's own status is ambiguous (500 or 408, which LiteLLM
    also gives calls no server answered), the whole chain, earlier attempts
    included, decides whether any connection went unanswered.
    """
    status, reached_an_earlier_attempt = _status_in_the_last_attempt(error, outer)
    if status is not _UNDECIDED:
        return status
    own_status = getattr(error, "status_code", None)
    if (reached_an_earlier_attempt and not isinstance(error, _NO_SERVER_ANSWERED)
            and not _litellm_gives_unanswered_calls(own_status)):
        return own_status
    if raised_from_any(error, outer, _NO_SERVER_ANSWERED):
        return None
    return own_status


def litellm_call_failure(error: BaseException, outer: Optional[BaseException] = None,
                         quotes_request: Optional[QuotesRequest] = None) -> Optional[CallFailure]:
    """``failure_of`` for an exception LiteLLM raised, with the status the server sent, read from its chain.

    LiteLLM gives a connection error a status of 500 and a timeout one of
    408 that no server answered, and maps some answers to another status
    (an Anthropic 529 to 500), so the status comes from the HTTP answer in
    the chain when there is one. On its ``openai/`` and ``anthropic/``
    providers LiteLLM raises a refused connection as an
    ``InternalServerError``, with the connection error only in its chain.
    An earlier attempt's answer never overrides the last attempt's status.
    A status that cannot be read is recorded as none; ``failure_of`` returns None
    for any other failure it cannot describe, so this function never raises.
    """
    try:
        status = _status_the_provider_sent(error, outer)
    except Exception as e:
        logger.warning("Could not read the status of a failed call (%s); recording it with no status", type(e).__name__)
        status = None
    return failure_of(error, outer, status=status, quotes_request=quotes_request)


def proxy_failure_record_fields(error: object) -> Dict[str, object]:
    """The error reason and error code a failed proxied call's record carries; none when ``error`` is no exception.

    The proxy refuses a request with an ``HTTPException``, and a content
    guardrail's detail can quote the phrase it matched in the request, so its
    message is held back like a provider's HTTP error.
    """
    if not isinstance(error, BaseException):
        return {}
    failure = litellm_call_failure(error, quotes_request=is_http_exception)
    return failure.record_fields() if failure else {}
