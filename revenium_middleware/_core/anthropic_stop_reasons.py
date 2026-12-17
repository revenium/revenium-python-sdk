"""
Copyright (c) 2025 Revenium, Inc.
SPDX-License-Identifier: MIT

The Revenium stop reason recorded for each Claude stop reason.

The values must match the Node SDK (``src/_core/stop-reason-mapper.ts``) and
the Go SDK (``anthropic/stop_reason_mapper.go``), so one Claude answer is
recorded the same way whichever SDK metered it.

``ANTHROPIC_STOP_REASONS`` is read by the Anthropic SDK wrap.
``BEDROCK_CLAUDE_STOP_REASONS`` adds the values only Bedrock sends, for the
boto3 transport and the LangChain callback. The LangChain table merges it with
other providers' finish values, so a key added here must not be one another
provider uses with a different meaning.

``content_filter`` is not among the stop reasons the Anthropic API lists; it
is kept from the map the Anthropic wrap had before this module existed, so no
record changes.
"""

ANTHROPIC_STOP_REASONS = {
    "end_turn": "END",
    "pause_turn": "END",
    "stop_sequence": "END_SEQUENCE",
    "tool_use": "END_SEQUENCE",
    "max_tokens": "TOKEN_LIMIT",
    "model_context_window_exceeded": "TOKEN_LIMIT",
    "refusal": "ERROR",
    "content_filter": "ERROR",
}

BEDROCK_CLAUDE_STOP_REASONS = {
    **ANTHROPIC_STOP_REASONS,
    "content_filtered": "ERROR",
    "guardrail_intervened": "ERROR",
}
