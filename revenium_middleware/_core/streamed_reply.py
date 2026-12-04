"""A streamed reply's content blocks, held for prompt capture."""

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from .config import Config

logger = logging.getLogger("revenium_middleware.extension")

TOOL_INPUT = "input"

# Anthropic Messages content_block_delta types that feed a structured block:
# delta type -> (the delta's field holding the streamed text, the block field it goes to).
DELTA_FIELDS = {
    "input_json_delta": ("partial_json", TOOL_INPUT),
    "thinking_delta": ("thinking", "thinking"),
    "signature_delta": ("signature", "signature"),
}


def block_shell(read: Callable[[str, Any], Any]) -> Optional[Dict[str, Any]]:
    """The stored JSON shell of an Anthropic Messages tool or thinking block, from its public fields.

    Args:
        read: Reads one field of the content_block_start block, as ``read(name, default)``.

    Returns:
        The shell, or None for a block that is stored as text or left out.
    """
    kind = read("type", None)
    if kind == "tool_use":
        return {"type": kind, "id": read("id", None), "name": read("name", None), TOOL_INPUT: {}}
    if kind == "thinking":
        return {"type": kind, "thinking": read("thinking", ""), "signature": read("signature", "")}
    if kind == "redacted_thinking":
        return {"type": kind, "data": read("data", None)}
    return None


class _Block:
    __slots__ = ("parts", "shell", "holder", "fields")

    def __init__(self, shell: Optional[Dict[str, Any]] = None, holder: Optional[Dict[str, Any]] = None) -> None:
        self.parts: List[str] = []
        self.shell = shell
        self.holder = holder
        self.fields: Dict[str, List[str]] = {}

    @property
    def is_text(self) -> bool:
        return self.shell is None

    def render(self) -> str:
        if self.is_text:
            return "".join(self.parts)
        for field, parts in self.fields.items():
            self.holder[field] = _field_value(field, "".join(parts))
        return json.dumps(self.shell, ensure_ascii=False, default=str)


def _field_value(field: str, raw: str) -> Any:
    if field != TOOL_INPUT:
        return raw
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _text_length(node: Any) -> int:
    if isinstance(node, str):
        return len(node)
    if isinstance(node, dict):
        return sum(_text_length(value) for value in node.values())
    if isinstance(node, (list, tuple)):
        return sum(_text_length(value) for value in node)
    return 0


class StreamedReply:
    """The text and the structured blocks of a streamed reply, by block index.

    Text blocks render as their text. A structured block (a tool call or a
    thinking block) renders as its JSON shell, with the text streamed into its
    fields set in place: a tool's ``input`` is parsed as JSON, or kept as the
    raw text when it does not parse, for example because it was cut. Blocks
    render in index order, joined by a newline, as a non-streamed reply's
    blocks are.

    No more than ``Config.MAX_PROMPT_LENGTH + 1`` characters are held, shell
    text included, which is enough for the capture cap to cut the reply.
    Anything left out past that sets ``was_cut``, since a parsed tool input
    can render shorter than it streamed. When ``enabled`` is false nothing is
    held.

    Args:
        enabled: Whether prompt capture is on for this reply.
    """

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled
        self._blocks: Dict[int, _Block] = {}
        self._held = 0
        self.was_cut = False

    def add_text(self, index: Optional[int], text: Any) -> None:
        """Add streamed text to the text block at ``index``, starting it if this is its first text."""
        if not self._enabled or not isinstance(text, str) or not text:
            return
        block = self._blocks.setdefault(_position(index), _Block())
        if block.is_text:
            self._hold(block.parts, text)

    def start_block(self, index: Optional[int], shell: Dict[str, Any], holder: Dict[str, Any]) -> None:
        """Start the structured block at ``index``; ``holder`` is the dict inside ``shell`` its fields go to.

        A block already started at ``index`` is kept as it is. A shell whose
        text does not fit in what is left of the cap is left out.
        """
        position = _position(index)
        if not self._enabled or position in self._blocks:
            return
        size = _text_length(shell)
        if self._held + size > Config.MAX_PROMPT_LENGTH + 1:
            self.was_cut = True
            return
        self._held += size
        self._blocks[position] = _Block(shell, holder)

    def add_to_block(self, index: Optional[int], field: str, text: Any) -> None:
        """Add streamed text to ``field`` of the structured block at ``index``; dropped if no such block started."""
        if not self._enabled or not isinstance(text, str):
            return
        block = self._blocks.get(_position(index))
        if block is not None and not block.is_text:
            self._hold(block.fields.setdefault(field, []), text)

    def start_messages_block(self, index: Optional[int], read: Callable[[str, Any], Any]) -> None:
        """Start the block of an Anthropic Messages content_block_start, read with ``read(name, default)``."""
        shell = block_shell(read)
        if shell is not None:
            self.start_block(index, shell, shell)

    def add_messages_delta(self, index: Optional[int], read: Callable[[str, Any], Any]) -> None:
        """Add an Anthropic Messages content_block_delta's delta, read with ``read(name, default)``."""
        source_and_field = DELTA_FIELDS.get(read("type", None))
        if source_and_field is None:
            self.add_text(index, read("text", None))
        else:
            source, field = source_and_field
            self.add_to_block(index, field, read(source, None))

    def text(self) -> str:
        """The reply as stored text; the text blocks alone if a structured block cannot be rendered."""
        ordered = [self._blocks[index] for index in sorted(self._blocks)]
        try:
            return "\n".join(block.render() for block in ordered)
        except Exception as exc:  # noqa: BLE001 - rendering must never cost the usage record
            logger.debug("Streamed reply kept its text blocks only: %s", type(exc).__name__)
        try:
            return "\n".join(block.render() for block in ordered if block.is_text)
        except Exception:  # noqa: BLE001
            return ""

    def _hold(self, parts: List[str], text: str) -> None:
        room = Config.MAX_PROMPT_LENGTH + 1 - self._held
        if len(text) > room:
            self.was_cut = True
        if room <= 0 or not text:
            return
        kept = text[:room]
        parts.append(kept)
        self._held += len(kept)


def _position(index: Optional[int]) -> int:
    return index if isinstance(index, int) else 0
