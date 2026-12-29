"""Logs warnings about entries of a rules reply that this SDK version cannot read.

It decides no call: an entry named here is judged exactly as it was before.
"""

import logging
import os
import threading
from typing import Callable, Dict, Iterable, NamedTuple, Optional, Set, Tuple, Union

from .log_sanitize import sanitize_for_logging

logger = logging.getLogger(__name__)

_NON_BLOCKING_ACTIONS = frozenset({"WARN_ONLY", "THROTTLE", "NOTIFY"})

_WarningKey = Tuple[str, Union[str, int], str]

_warned_lock = threading.Lock()
_warned_entries: Set[_WarningKey] = set()


def _forget_parent_warning_lock() -> None:
    """Give a forked child a free ``_warned_lock``.

    A parent thread holding the lock at fork time does not exist in the child,
    so nothing there could ever release it.
    """
    global _warned_lock
    _warned_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_parent_warning_lock)


class ServedEntry(NamedTuple):
    """One entry of a rules reply: the list it came in, its 1-based place there and its content."""

    listed_in: str
    position: int
    content: object


def warn_unreadable_entries(
    served: Iterable[ServedEntry],
    action_blocks: Callable[[dict], bool],
    rule_identifier: Callable[[dict], object],
) -> None:
    """Log warnings about the unreadable entries, one for each key not already on record.

    The key is the list, the id (or the place when there is none) and the first
    unreadable part of the entry.

    Args:
        served: The entries to check.
        action_blocks: Whether a rule's action asks for the call to be refused.
        rule_identifier: The id a rule was served with.
    """
    unreadable: Dict[_WarningKey, Tuple[ServedEntry, Optional[str]]] = {}
    for entry in served:
        part = _unreadable_part(entry.content, action_blocks)
        if part is not None:
            rule_id = _id_as_text(entry.content, rule_identifier)
            key = (entry.listed_in, rule_id or entry.position, part)
            unreadable.setdefault(key, (entry, rule_id))
    with _warned_lock:
        new_keys = [key for key in unreadable if key not in _warned_entries]
        _warned_entries.clear()
        _warned_entries.update(unreadable)
    for key in new_keys:
        entry, rule_id = unreadable[key]
        _warn(entry, rule_id, part=key[2])


def forget_warned_entries() -> None:
    """Let every unreadable entry be named again, as after a switch of team."""
    with _warned_lock:
        _warned_entries.clear()


def _unreadable_part(
    content: object, action_blocks: Callable[[dict], bool]
) -> Optional[str]:
    if not isinstance(content, dict):
        return "entry"
    if not action_blocks(content) and not _is_non_blocking(content.get("action")):
        return "action"
    shadow_mode = content.get("shadowMode")
    if shadow_mode and not isinstance(shadow_mode, bool):
        return "shadowMode"
    return None


def _is_non_blocking(action: object) -> bool:
    return isinstance(action, str) and action.strip().upper() in _NON_BLOCKING_ACTIONS


def _id_as_text(
    content: object, rule_identifier: Callable[[dict], object]
) -> Optional[str]:
    rule_id = rule_identifier(content) if isinstance(content, dict) else None
    return str(rule_id) if rule_id else None


def _warn(entry: ServedEntry, rule_id: Optional[str], part: str) -> None:
    name = entry.content.get("name") if isinstance(entry.content, dict) else None
    safe_name = sanitize_for_logging(str(name or "unnamed"))
    safe_id = sanitize_for_logging(rule_id)
    logger.warning(
        "Revenium enforcement rule %s (id %s, entry %d of %s): this SDK version cannot read its %s, "
        "so the SDK does not itself refuse calls by it. "
        "In some cases a department block Revenium reports for it still applies. "
        "Check for a newer revenium-python-sdk",
        safe_name,
        safe_id,
        entry.position,
        entry.listed_in,
        part,
        extra={
            "rule_name": safe_name,
            "rule_id": safe_id,
            "entry_position": entry.position,
            "listed_in": entry.listed_in,
            "unreadable_part": part,
        },
    )
