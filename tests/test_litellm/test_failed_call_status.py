"""Which HTTP status a failed LiteLLM call's record carries, read from the exception chain LiteLLM raised.

The status is the one a server sent for this call: an ``httpx.HTTPStatusError``
in the chain wins over the status LiteLLM mapped it to, a connection that got
no answer carries none, and an earlier retry attempt (an earlier LiteLLM
exception in the chain) never decides it.
"""

import httpx
import pytest

pytest.importorskip("litellm")

import litellm  # noqa: E402

from revenium_middleware.litellm._failed_calls import litellm_call_failure, proxy_failure_record_fields  # noqa: E402

MODEL = "claude-sonnet-4-5"
REQUEST = httpx.Request("POST", "http://127.0.0.1:9/v1/messages")


def answered(status):
    return httpx.HTTPStatusError(f"server answered {status}", request=REQUEST,
                                 response=httpx.Response(status, request=REQUEST))


def refused():
    return httpx.ConnectError("connection refused", request=REQUEST)


def litellm_internal_server_error():
    return litellm.InternalServerError(message="upstream failed", llm_provider="anthropic", model=MODEL)


def litellm_timeout():
    return litellm.Timeout(message="upstream timed out", model=MODEL, llm_provider="anthropic")


def raised_in_turn(*errors):
    """The last of ``errors``, raised while handling the one before it, and so on back to the first."""
    caught = None
    for error in errors:
        try:
            if caught is None:
                raise error
            try:
                raise caught
            except BaseException:
                raise error
        except BaseException as raised:
            caught = raised
    return caught


def recorded_status(error, outer=None):
    failure = litellm_call_failure(error, outer)
    assert failure is not None
    return failure.error_code


class TestTheStatusAServerSentDecides:
    def test_a_connection_refused_after_an_answered_500_records_no_code(self):
        assert recorded_status(raised_in_turn(answered(500), refused())) is None

    def test_a_429_answered_after_a_refused_connection_records_429(self):
        assert recorded_status(raised_in_turn(refused(), answered(429))) == 429

    def test_a_gateway_refusal_keeps_its_own_code_over_the_providers(self):
        fastapi = pytest.importorskip("fastapi")
        refusal = fastapi.HTTPException(status_code=400, detail={"error": "blocked by the gateway"})

        assert recorded_status(raised_in_turn(answered(529), refusal)) == 400


class TestAnEarlierAttemptsAnswerNeverOverridesTheLastAttempt:
    def test_the_last_attempts_429_is_kept_over_an_earlier_dropped_connection(self):
        last_attempt = litellm.RateLimitError(message="slow down", llm_provider="anthropic", model=MODEL)
        error = raised_in_turn(refused(), litellm_internal_server_error(), last_attempt)

        assert recorded_status(error) == 429

    def test_a_500_over_an_earlier_dropped_connection_records_no_code(self):
        error = raised_in_turn(refused(), litellm_internal_server_error(), litellm_internal_server_error())

        assert recorded_status(error) is None

    def test_a_timeout_over_an_earlier_timeout_records_no_code(self):
        assert recorded_status(raised_in_turn(litellm_timeout(), litellm_timeout())) is None


class TestTheCallersOwnErrorIsLeftOut:
    def test_a_status_only_in_the_exception_the_caller_was_handling_never_decides(self):
        outer = answered(503)
        try:
            raise outer
        except httpx.HTTPStatusError:
            try:
                raise litellm.RateLimitError(message="slow down", llm_provider="anthropic", model=MODEL)
            except litellm.RateLimitError as raised:
                error = raised

        assert error.__context__ is outer
        assert recorded_status(error, outer) == 429


class ErrorWhoseStatusCannotBeRead(Exception):
    @property
    def status_code(self):
        raise RuntimeError("status unreadable")


def over_an_earlier_attempt_with_status(status):
    last_attempt = litellm_internal_server_error()
    last_attempt.status_code = status
    return raised_in_turn(litellm_internal_server_error(), last_attempt)


class TestAStatusThatIsNoNumberNeverBreaksTheRecord:
    def test_a_non_number_status_over_an_earlier_attempt_records_the_failure_with_no_code(self):
        failure = litellm_call_failure(over_an_earlier_attempt_with_status({"code": 500}))

        assert failure is not None
        assert failure.error_code is None
        assert "(HTTP" not in failure.error_reason

    def test_a_status_that_cannot_be_read_records_the_failure_with_no_code(self):
        failure = litellm_call_failure(raised_in_turn(litellm_internal_server_error(), ErrorWhoseStatusCannotBeRead("failed")))

        assert failure is not None
        assert failure.error_code is None

    def test_a_text_status_over_an_earlier_attempt_records_the_failure_with_no_code(self):
        failure = litellm_call_failure(over_an_earlier_attempt_with_status("rate_limit_exceeded"))

        assert failure is not None
        assert failure.error_code is None

    def test_the_gateway_record_of_a_non_number_status_carries_a_reason_and_no_code(self):
        fields = proxy_failure_record_fields(over_an_earlier_attempt_with_status({"code": 500}))

        assert "error_reason" in fields
        assert "error_code" not in fields
