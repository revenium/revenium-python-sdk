"""The description of a failure that is safe to log: its class and HTTP status, never its text."""
import uuid

import httpx
import pytest

from revenium_middleware._core.failure_kind import failure_kind


def _http_error(status, message):
    request = httpx.Request("GET", "https://api.revenium.example")
    return httpx.HTTPStatusError(message, request=request, response=httpx.Response(status, request=request))


@pytest.mark.parametrize("make_error, expected", [
    (lambda text: httpx.LocalProtocolError(text), "LocalProtocolError"),
    (lambda text: _http_error(503, text), "HTTPStatusError (HTTP 503)"),
    (lambda text: ValueError(text), "ValueError"),
], ids=["transport-error", "http-status", "value-error"])
def test_failure_kind_gives_the_class_and_status_and_never_the_text(make_error, expected):
    described = failure_kind(make_error(f"quoted {uuid.uuid4().hex}"))

    is_only_the_kind = described == expected
    assert is_only_the_kind
