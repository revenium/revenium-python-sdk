"""Stop reason of an OpenAI Responses API response, shared by the integrations that meter one."""
from typing import Any

_RESPONSES_INCOMPLETE_REASONS = {
    "max_output_tokens": "TOKEN_LIMIT",
    "content_filter": "ERROR",
}
# The output items recorded as a tool call: the caller's own function and custom tools.
_CALLER_RUN_TOOL_CALL_TYPES = ("function_call", "custom_tool_call")
# Perplexity also lists its own direct web search as a function_call, under this name.
_PERPLEXITY_RUN_FUNCTIONS = ("search_web",)


def _get_value(source: Any, key: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def _asks_for_a_caller_run_tool(output: object, served_by_perplexity: bool) -> bool:
    if not isinstance(output, (list, tuple)):
        return False
    provider_run = _PERPLEXITY_RUN_FUNCTIONS if served_by_perplexity else ()
    return any(_get_value(item, "type") in _CALLER_RUN_TOOL_CALL_TYPES and _get_value(item, "name") not in provider_run
               for item in output)


def responses_stop_reason(response: Any, served_by_perplexity: bool = False) -> str:
    """Map a Responses API ``status``, ``incomplete_details.reason`` and
    ``output`` to a Revenium stop reason. ``served_by_perplexity`` says the
    call went to an address or integration treated as Perplexity's, which
    lists a search it ran itself as a function call. Values are compared,
    never truth-tested, so an unknown status or reason, or a test double,
    reads as END."""
    status = _get_value(response, "status")
    if status == "failed":
        return "ERROR"
    if status == "incomplete":
        reason = _get_value(_get_value(response, "incomplete_details"), "reason")
        if isinstance(reason, str) and reason in _RESPONSES_INCOMPLETE_REASONS:
            return _RESPONSES_INCOMPLETE_REASONS[reason]
    if status == "completed" and _asks_for_a_caller_run_tool(_get_value(response, "output"), served_by_perplexity):
        return "END_SEQUENCE"
    return "END"
