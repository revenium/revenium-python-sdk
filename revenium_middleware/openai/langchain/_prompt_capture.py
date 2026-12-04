"""The prompt and reply of a LangChain call the callback records, in the
shape prompt capture reads on every other path.

Reads LangChain messages by their ``type`` and attributes only, so it works
with every langchain-core version the SDK supports.
"""

import json
import logging
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from revenium_middleware._core.config import is_capture_prompts_enabled
from revenium_middleware._core.prompt_extraction import extract_prompts_from_request

logger = logging.getLogger("revenium_middleware.langchain")

_ROLES = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool", "function": "function"}
_CLASS_PREFIXES = {"System": "system", "Human": "human", "AI": "ai", "Tool": "tool", "Function": "function",
                   "Chat": "chat"}
_CLASS_STYLE_TYPES = {
    f"{prefix}{suffix}": message_type
    for prefix, message_type in _CLASS_PREFIXES.items()
    for suffix in ("Message", "MessageChunk")
}


def _role_of(message: Any) -> str:
    message_type = _CLASS_STYLE_TYPES.get(message.type, message.type)
    return _ROLES.get(message_type) or getattr(message, "role", None) or "user"


def _is_message(value: Any) -> bool:
    return hasattr(value, "type") and hasattr(value, "content")


def _as_request_message(message: Any) -> Dict[str, Any]:
    if not _is_message(message):
        return {"role": "user", "content": str(message)}
    request_message = {"role": _role_of(message), "content": message.content}
    tool_call_id = getattr(message, "tool_call_id", None)
    if isinstance(tool_call_id, str):
        request_message["tool_call_id"] = tool_call_id
    return request_message


def _request_messages(request_input: List[Any], text_model: bool) -> List[Dict[str, Any]]:
    if text_model:
        return [{"role": "user", "content": prompt} for prompt in request_input]
    messages = []
    for message_list in request_input:
        batch = message_list if isinstance(message_list, list) else [message_list]
        messages.extend(_as_request_message(message) for message in batch)
    return messages


def captured_request_prompts(request_input: List[Any], text_model: bool) -> Optional[Dict[str, Any]]:
    """The capture fields of a run's prompt, or None with capture off.

    Only these bounded strings are kept for the run, never the messages. A
    prompt it cannot read is recorded without its prompt rather than failing
    the call.
    """
    if not is_capture_prompts_enabled():
        return None
    try:
        messages = _request_messages(request_input, text_model)
        return extract_prompts_from_request({"messages": messages}) if messages else None
    except Exception as e:
        logger.warning("Prompt capture could not read this LangChain prompt (%s); recording it without its prompt",
                       type(e).__name__)
        return None


def reply_text(response: Any) -> str:
    """The text of the run's first generation, or "" when it has none."""
    try:
        text = response.generations[0][0].text
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""
    return text if isinstance(text, str) else ""


def _is_human_message(value: Any) -> bool:
    return _is_message(value) and _CLASS_STYLE_TYPES.get(value.type, value.type) == "human"


def _plain(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    return model_dump(mode="json", exclude_none=True) if callable(model_dump) else value


def _as_json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _jsonable(value: Any) -> Any:
    if _is_message(value):
        return _as_request_message(value)
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _history_last(state: Mapping) -> Dict[Any, Any]:
    """The state with its ``messages`` history after every other key, so the
    cap, which cuts a string from its end, cuts the history rather than the
    tool call auto mode is checking."""
    return {**{key: value for key, value in state.items() if key != "messages"},
            **({"messages": state["messages"]} if "messages" in state else {})}


def _decision_input_messages(state: Any) -> List[Dict[str, Any]]:
    """The request input as LangChain's ``to_decision_input`` sends it: text
    and human messages as user messages, and anything else as one user message
    holding the state as JSON."""
    if state is None:
        return []
    if isinstance(state, str):
        return [{"role": "user", "content": state}]
    messages = [state] if _is_message(state) else state
    if isinstance(messages, (list, tuple)) and messages and all(_is_human_message(m) for m in messages):
        return [_as_request_message(message) for message in messages]
    ordered = _history_last(state) if isinstance(state, Mapping) else state
    return [{"role": "user", "content": _as_json_text(_jsonable(ordered))}]


def _decision_messages(request: Mapping) -> List[Dict[str, Any]]:
    questions = request.get("questions")
    messages = []
    if isinstance(questions, Mapping) and questions:
        questions_text = _as_json_text({name: _plain(question) for name, question in questions.items()})
        messages.append({"role": "system", "content": questions_text})
    messages.extend(_decision_input_messages(request.get("input")))
    return messages


def captured_decision_prompts(request: Any) -> Optional[Dict[str, Any]]:
    """The capture fields of an OpenAI Decisions request, or None with capture off.

    The questions are the system prompt and the input is the user messages.
    """
    if not is_capture_prompts_enabled() or not isinstance(request, Mapping):
        return None
    try:
        messages = _decision_messages(request)
        return extract_prompts_from_request({"messages": messages}) if messages else None
    except Exception as e:
        logger.warning("Prompt capture could not read this LangChain Decisions request (%s); "
                       "recording it without its prompt", type(e).__name__)
        return None


def decision_reply_text(response: Any) -> str:
    """The Decisions answers as JSON, or "" when there are none."""
    try:
        answers = response.answers
        if not isinstance(answers, Mapping) or not answers:
            return ""
        return _as_json_text({name: _plain(answer) for name, answer in answers.items()})
    except Exception:
        return ""
