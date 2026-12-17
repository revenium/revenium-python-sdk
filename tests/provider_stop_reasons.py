"""Provider stop values and the Revenium stop reason the Node and Go SDKs record for each (BACK-3602)."""

import pytest

ANTHROPIC_STOP_REASONS_AS_NODE_AND_GO_RECORD_THEM = [
    pytest.param("model_context_window_exceeded", "TOKEN_LIMIT", id="model_context_window_exceeded"),
    pytest.param("refusal", "ERROR", id="refusal"),
    pytest.param("pause_turn", "END", id="pause_turn"),
]

GOOGLE_FINISH_REASONS_AS_NODE_AND_GO_RECORD_THEM = [
    pytest.param("TOO_MANY_TOOL_CALLS", "COMPLETION_LIMIT", id="TOO_MANY_TOOL_CALLS"),
    pytest.param("LANGUAGE", "ERROR", id="LANGUAGE"),
]
