"""
Copyright (c) 2025 Revenium, Inc.
SPDX-License-Identifier: MIT
"""

GOOGLE_FINISH_REASONS = {
    "STOP": "END",
    "MAX_TOKENS": "TOKEN_LIMIT",
    "CONTINUATION": "TOKEN_LIMIT",
    "TOO_MANY_TOOL_CALLS": "COMPLETION_LIMIT",
    "CANCELLED": "CANCELLED",
    "CANCELED": "CANCELLED",
    "SAFETY": "ERROR",
    "RECITATION": "ERROR",
    "BLOCKLIST": "ERROR",
    "PROHIBITED_CONTENT": "ERROR",
    "SPII": "ERROR",
    "MALFORMED_FUNCTION_CALL": "ERROR",
    "MODEL_ARMOR": "ERROR",
    "LANGUAGE": "ERROR",
    "IMAGE_SAFETY": "ERROR",
    "IMAGE_PROHIBITED_CONTENT": "ERROR",
    "IMAGE_RECITATION": "ERROR",
    "UNEXPECTED_TOOL_CALL": "ERROR",
    "NO_IMAGE": "ERROR",
    "ESCALATION": "ERROR",
    "PUP_LIMITED_DISABLED": "ERROR",
    "MALFORMED_RESPONSE": "ERROR",
    "MISSING_THOUGHT_SIGNATURE": "ERROR",
    "IMAGE_OTHER": "END",
    "OTHER": "END",
    "FINISH_REASON_UNSPECIFIED": "END",
    None: "END",
}

LOWER_CASE_GOOGLE_STOP_REASONS = {
    reason.lower(): stop_reason
    for reason, stop_reason in GOOGLE_FINISH_REASONS.items()
    if isinstance(reason, str) and stop_reason != "END"
}

PROMPT_BLOCKED_STOP_REASON = "ERROR"

_UNSPECIFIED_BLOCK_REASONS = frozenset({"BLOCKED_REASON_UNSPECIFIED", "BLOCK_REASON_UNSPECIFIED"})


def names_a_prompt_block(block_reason) -> bool:
    """Whether a ``prompt_feedback.block_reason`` says Google refused the prompt.

    It arrives as a google-genai or proto enum, its name, or the bare wire
    number of a reason the installed SDK does not list.
    """
    if not isinstance(block_reason, (str, int)) or not block_reason:
        return False
    return str(getattr(block_reason, "name", block_reason)).upper() not in _UNSPECIFIED_BLOCK_REASONS
