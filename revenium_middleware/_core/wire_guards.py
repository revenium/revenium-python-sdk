"""Keep a usage record that one optional field would otherwise lose.

Revenium refuses a whole completion record with a 400 when one optional field
breaks its rule, and the SDK never resends a 400, so the call's tokens and cost
are lost. Each value that breaks its rule is left off the record with a WARNING
instead; the rules mirror the metering API's own checks.

Revenium also answers 201 for a record whose text tag or model name is longer
than its column, then never stores it. Each such value is cut to the stored
length with a WARNING. The model name is cut, never removed.

A negative tool call cost is the exception: the API accepts it and charges it.
It is left off on purpose, so that every Revenium client follows one rule.
"""

import decimal
import logging
import math
import numbers
import re
from typing import Any, Callable, Dict, Mapping, Union

from .json_safe import _text_without_surrogates

logger = logging.getLogger("revenium_middleware")

__all__ = [
    "COMPLETION_FIELDS_REFUSING_EMPTY",
    "STORED_LENGTHS",
    "guard_tool_event",
    "guard_wire_fields",
    "stored_subscriber_value",
    "stored_tag_value",
]

_SLUG = re.compile(r"[A-Za-z0-9_-]+")
_SOURCE_SLUG = re.compile(r"[A-Za-z0-9._:-]+")
_SURFACE_SLUG = re.compile(r"[A-Za-z0-9._-]+")
_DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]+)?")
_WHOLE_NUMBER = re.compile(r"-?[0-9]+")
_SLUG_CHARACTERS = "letters, digits, hyphens or underscores"
_SOURCE_CHARACTERS = "letters, digits, dots, colons, hyphens or underscores"
_SURFACE_CHARACTERS = "letters, digits, dots, hyphens or underscores"
_MAX_PROMPT_LENGTH = 2147483647
# Stored as numeric(5,2): 999.995 rounds up to 1000.00, which overflows the column.
_QUALITY_SCORE_LIMIT = 999.995
_PRICING_TIERS = ("STANDARD", "BATCH")
_TOOL_COST_RULE = "must be a finite number, zero or more; the call is charged as if no cost was sent"
_OPTIONAL_TAG_LENGTHS = {
    "transaction_name": 255,
    "task_type": 255,
    "agent": 255,
    "subscription_id": 255,
    "parent_transaction_id": 255,
    "environment": 255,
    "region": 255,
    "trace_id": 255,
    "operation_subtype": 255,
    "error_reason": 255,
    # Revenium also creates "Rating Aggregation for Product <name>" in a
    # 255-character column, so 31 characters of the name's room are taken.
    "product_name": 224,
}
_REQUIRED_FIELD_LENGTHS = {"model": 255}
STORED_LENGTHS = {**_OPTIONAL_TAG_LENGTHS, **_REQUIRED_FIELD_LENGTHS}
_SUBSCRIBER_STORED_LENGTHS = {"id": 255, "email": 255}
_DROPPED_MESSAGE = "Usage field %s%s left off the record: it %s. The call is still recorded."
_CUT_MESSAGE = "Usage field %s%s is %d characters; Revenium stores %d, so it was shortened."


class _Malformed(ValueError):
    """The value breaks its field's rule; the message names the rule."""


def _slug(pattern: "re.Pattern[str]", max_length: int, characters: str) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if isinstance(value, int) and not isinstance(value, bool):
            text = str(value)
        elif isinstance(value, str):
            text = value
        else:
            raise _Malformed("must be text")
        if len(text) > max_length or not pattern.fullmatch(text):
            raise _Malformed(f"must be 1 to {max_length} {characters}")
        return value

    return check


def _as_number(value: Any) -> float:
    if isinstance(value, bool):
        raise _Malformed("must be a number")
    if isinstance(value, (int, float)):
        number = value
    elif isinstance(value, str) and _DECIMAL.fullmatch(value):
        number = float(value)
    else:
        raise _Malformed("must be a number")
    if isinstance(number, float) and not math.isfinite(number):
        raise _Malformed("must be a finite number")
    return number


def _finite_number(value: Any) -> Any:
    _as_number(value)
    return value


def _prompt_length(value: Any) -> Any:
    number = _as_number(value)
    fractional = isinstance(number, float) and not number.is_integer()
    if fractional or (isinstance(value, str) and not _WHOLE_NUMBER.fullmatch(value)):
        raise _Malformed("must be a whole number")
    if not 0 <= number <= _MAX_PROMPT_LENGTH:
        raise _Malformed(f"must be between 0 and {_MAX_PROMPT_LENGTH}")
    return value


def _quality_score(value: Any) -> Any:
    if not abs(_as_number(value)) < _QUALITY_SCORE_LIMIT:
        raise _Malformed("must be a number between -999.99 and 999.99")
    return value


def _tool_cost(value: object) -> Union[int, float]:
    """The cost as a number JSON can write, so a record sent uncleaned still carries it."""
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, decimal.Decimal)):
        raise _Malformed(_TOOL_COST_RULE)
    try:
        negative = bool(value < 0)  # Read before converting: float() rounds a tiny negative Decimal to zero.
        dollars = float(value)
    except Exception:  # A caller's own number type can raise anything, and metering must not break the caller.
        raise _Malformed(_TOOL_COST_RULE) from None
    if negative or not math.isfinite(dollars):
        raise _Malformed(_TOOL_COST_RULE)
    return value if isinstance(value, (int, float)) else dollars


def _pricing_tier(value: Any) -> Any:
    if isinstance(value, str) and value.upper() in _PRICING_TIERS:
        return value.upper()
    raise _Malformed("must be STANDARD or BATCH")


def _scalar(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set, frozenset)):
        raise _Malformed("must be text, not a collection")
    return value


_SHARED_RULES: Dict[str, Callable[[Any], Any]] = {
    "pricing_tier": _pricing_tier,
    **{field: _scalar for field in _OPTIONAL_TAG_LENGTHS},
}
# Audio sends its own ``speed``, the text-to-speech rate as a number, so the
# completion-only rules never apply to another operation.
_RULES_BY_OPERATION: Dict[str, Dict[str, Callable[[Any], Any]]] = {
    "completion": {
        **_SHARED_RULES,
        "effort": _slug(_SLUG, 16, _SLUG_CHARACTERS),
        "speed": _slug(_SLUG, 16, _SLUG_CHARACTERS),
        "query_source": _slug(_SOURCE_SLUG, 128, _SOURCE_CHARACTERS),
        "subagent_type": _slug(_SOURCE_SLUG, 128, _SOURCE_CHARACTERS),
        "client_surface": _slug(_SURFACE_SLUG, 64, _SURFACE_CHARACTERS),
        "entrypoint": _slug(_SURFACE_SLUG, 64, _SURFACE_CHARACTERS),
        "ccr_session_id": _slug(_SLUG, 128, _SLUG_CHARACTERS),
        "inference_geo": _slug(_SLUG, 16, _SLUG_CHARACTERS),
        "prompt_id": _slug(_SLUG, 64, _SLUG_CHARACTERS),
        "prompt_length": _prompt_length,
        "response_quality_score": _quality_score,
        "cost_multiplier": _finite_number,
    },
}
_TOOL_EVENT_RULES: Dict[str, Callable[[object], object]] = {"costUsd": _tool_cost}
_SUBSCRIBER_RULES: Dict[str, Callable[[Any], Any]] = {field: _scalar for field in _SUBSCRIBER_STORED_LENGTHS}


def _drop_malformed(record: Mapping[str, Any], rules: Mapping[str, Callable[[Any], Any]], prefix: str) -> Dict[str, Any]:
    checked = dict(record)
    for field, rule in rules.items():
        if checked.get(field) is None:
            continue
        try:
            checked[field] = rule(checked[field])
        except _Malformed as problem:
            del checked[field]
            logger.warning(_DROPPED_MESSAGE, prefix, field, problem)
    return checked


def _refuses(rule: Callable[[Any], Any], value: Any) -> bool:
    try:
        rule(value)
    except _Malformed:
        return True
    return False


COMPLETION_FIELDS_REFUSING_EMPTY = frozenset(
    field for field, rule in _RULES_BY_OPERATION["completion"].items() if _refuses(rule, "")
)


def _stored(value: Any, limit: int) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[:limit]
    return value


def stored_subscriber_value(field: str, value: Any) -> Any:
    """``value`` as Revenium stores a subscriber ``field`` (``id`` or ``email``), without logging."""
    return _stored(value, _SUBSCRIBER_STORED_LENGTHS[field])


def stored_tag_value(field: str, value: Any) -> Any:
    """``value`` as Revenium stores a record ``field`` named in ``STORED_LENGTHS``, without logging."""
    return _stored(value, STORED_LENGTHS[field])


def _cut_overlong(record: Mapping[str, Any], lengths: Mapping[str, int], prefix: str) -> Dict[str, Any]:
    cut = dict(record)
    for field, limit in lengths.items():
        value = cut.get(field)
        shortened = _stored(value, limit)
        if shortened is not value:
            cut[field] = shortened
            logger.warning(_CUT_MESSAGE, prefix, field, len(value), limit)
    return cut


_Pass = Callable[[Mapping[str, Any], Mapping[str, Any], str], Dict[str, Any]]


def _guard_pass(guard: _Pass, args: Mapping[str, Any], fields: Mapping[str, Any],
                subscriber_fields: Mapping[str, Any]) -> Dict[str, Any]:
    """Run one pass over the record and its nested subscriber, copying both."""
    checked = guard(args, fields, "")
    subscriber = checked.get("subscriber")
    if isinstance(subscriber, dict):
        checked["subscriber"] = guard(subscriber, subscriber_fields, "subscriber.")
    return checked


def guard_wire_fields(args: Mapping[str, Any], operation: str) -> Dict[str, Any]:
    """A copy of one ``operation`` record's keyword arguments that Revenium will accept.

    Each optional value that breaks its metering API rule is removed, with one
    WARNING naming the field and the rule (never the value). A lower-case
    pricing tier is sent upper-case. A text tag or model name longer than Revenium
    stores is then cut to that length, with one WARNING naming the field and the
    lengths. The model name is never removed.
    Absent fields and None values are left as they are, and neither ``args``
    nor its nested subscriber is ever changed.
    """
    rules = _RULES_BY_OPERATION.get(operation, _SHARED_RULES)
    kept = _guard_pass(_drop_malformed, args, rules, _SUBSCRIBER_RULES)
    return _guard_pass(_cut_overlong, kept, STORED_LENGTHS, _SUBSCRIBER_STORED_LENGTHS)


def guard_tool_event(event: Mapping[str, object]) -> Dict[str, object]:
    """A copy of one tool event without a ``costUsd`` that is negative or not a finite number.

    A dropped cost logs one WARNING per event naming the tool, never the value,
    and the platform then charges the call as if no cost was sent. Zero is a cost
    and is kept; an absent or None cost is left as it is. ``event`` is never changed.
    """
    tool_id = _text_without_surrogates(str(event.get("toolId")))
    return _drop_malformed(event, _TOOL_EVENT_RULES, f"{tool_id}.")
