"""Token counts and stop reason of a fal.ai language model result, read the way the Go SDK reads them."""

import logging
import math
from typing import Any, Dict, Iterable, Optional, Tuple

from revenium_middleware._core.log_sanitize import sanitize_for_logging
from revenium_middleware._core.metering import StopReason
from .trace_fields import INPUT_TOKEN_KEYS, OUTPUT_TOKEN_KEYS, TOTAL_TOKEN_KEY

logger = logging.getLogger(__name__)

CACHED_TOKEN_DETAILS = (("prompt_tokens_details", "cached_tokens"), ("input_tokens_details", "cached_tokens"))
REASONING_TOKEN_DETAILS = (
    ("completion_tokens_details", "reasoning_tokens"),
    ("output_tokens_details", "reasoning_tokens"),
)

_STOP_REASONS: Dict[str, StopReason] = {
    "": "END",
    "stop": "END",
    "length": "TOKEN_LIMIT",
    "tool_calls": "END_SEQUENCE",
    "function_call": "END_SEQUENCE",
    "content_filter": "ERROR",
}


def _whole_token_count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(value) or value < 0:
        return 0
    return int(value)


def _first_reported(usage: Dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in usage:
            return usage[key]
    return None


def _detail_count(usage: Dict[str, Any], details: Iterable[Tuple[str, str]]) -> int:
    for details_key, count_key in details:
        nested = usage.get(details_key)
        if isinstance(nested, dict) and count_key in nested:
            return _whole_token_count(nested[count_key])
    return 0


def _uncached_input(input_tokens: int, cache_read_tokens: int) -> int:
    if cache_read_tokens > input_tokens:
        logger.warning(
            "fal reported %d cached prompt tokens out of %d prompt tokens; sending all %d as input",
            cache_read_tokens, input_tokens, input_tokens,
        )
        return input_tokens
    return input_tokens - cache_read_tokens


def extract_completion_fields(result: Any) -> Dict[str, int]:
    """Read the token counts a fal.ai language model result reports in ``usage``.

    Input is the prompt count less the cached prompt tokens, which are sent as
    the cache read. The total is the reported total, else input plus output,
    with the cache never taken out of it.

    Args:
        result: The fal result, or the last event of a fal stream.

    Returns:
        Dict with: input_token_count, output_token_count, total_token_count,
        cache_read_token_count, reasoning_token_count.
    """
    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        usage = {}

    input_tokens = _whole_token_count(_first_reported(usage, INPUT_TOKEN_KEYS))
    output_tokens = _whole_token_count(_first_reported(usage, OUTPUT_TOKEN_KEYS))
    reported_total = _whole_token_count(usage.get(TOTAL_TOKEN_KEY))
    cache_read_tokens = _detail_count(usage, CACHED_TOKEN_DETAILS)

    return {
        "input_token_count": _uncached_input(input_tokens, cache_read_tokens),
        "output_token_count": output_tokens,
        "total_token_count": reported_total if reported_total > 0 else input_tokens + output_tokens,
        "cache_read_token_count": cache_read_tokens,
        "reasoning_token_count": _detail_count(usage, REASONING_TOKEN_DETAILS),
    }


def _finish_reason(result: Any) -> Optional[str]:
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    reason = choices[0].get("finish_reason")
    return reason.lower() if isinstance(reason, str) else None


def chat_stop_reason(result: Any) -> StopReason:
    """The stop reason for the ``finish_reason`` of a fal result's first choice.

    Args:
        result: The fal result, or the last event of a fal stream.

    Returns:
        ``TOKEN_LIMIT`` for ``length``, ``END_SEQUENCE`` for a tool or function
        call, ``ERROR`` for ``content_filter``, and ``END`` otherwise, including
        a result with no finish reason.
    """
    reason = _finish_reason(result)
    if reason is None:
        return "END"
    if reason not in _STOP_REASONS:
        logger.debug("fal finish_reason %.40r has no matching stop reason; sending END", sanitize_for_logging(reason))
        return "END"
    return _STOP_REASONS[reason]
