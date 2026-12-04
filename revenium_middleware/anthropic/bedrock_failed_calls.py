"""What the record of a Bedrock call that failed says about why it failed."""

from typing import Optional

from revenium_middleware._core.failed_calls import CallFailure, failure_of


def _http_status_of(error: BaseException):
    """botocore keeps a refused call's HTTP status in its response metadata, not in status_code."""
    response = getattr(error, "response", None)
    if isinstance(response, dict):
        return (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return getattr(error, "status_code", None)


def bedrock_failure_of(error: BaseException, outer: Optional[BaseException] = None) -> Optional[CallFailure]:
    """``failure_of`` for an error a Bedrock call raised, with the HTTP status botocore keeps."""
    return failure_of(error, outer, _http_status_of(error))
