"""The description of a failure that is safe to log, whatever the failure's own text quotes."""

__all__ = ["failure_kind"]


def failure_kind(error: BaseException) -> str:
    """The failure's class and HTTP status only, never its text.

    An HTTP error's text can quote the request URL, path included, or a rejected header, and one
    header is the API key. Log lines rely on this function to keep both out.
    """
    status = getattr(getattr(error, "response", None), "status_code", None)
    name = type(error).__name__
    return f"{name} (HTTP {status})" if isinstance(status, int) else name
