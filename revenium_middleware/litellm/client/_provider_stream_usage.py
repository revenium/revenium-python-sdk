"""The usage a legacy text-completion provider sent on a stream, read as LiteLLM parses each provider chunk.

LiteLLM below 1.63.12 stops reading a ``text-completion-openai`` stream at
the chunk after the finish chunk, which is where OpenAI-compatible servers
put their usage, and fills the stream's usage chunk with its own token
estimate instead. The provider's chunk does pass through
``CustomStreamWrapper.handle_openai_text_completion_chunk`` first, so the
counts are kept there for the stream being read.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar

from revenium_middleware._core.patch_registry import wrap_once

PARSER_MODULE = "litellm.litellm_core_utils.streaming_handler"
PARSER_METHOD = "CustomStreamWrapper.handle_openai_text_completion_chunk"

_stream_being_read: ContextVar = ContextVar("revenium_litellm_provider_stream_usage", default=None)


def _field(obj, name):
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _counts(usage):
    return _field(usage, "prompt_tokens"), _field(usage, "completion_tokens")


def _reports_counts(usage):
    return any(isinstance(count, int) and count > 0 for count in _counts(usage))


class ProviderStreamUsage:
    """The last usage the provider sent on one stream."""

    def __init__(self):
        self._usage = None

    @contextmanager
    def reading(self):
        """Keep the usage of the provider chunks LiteLLM parses inside this block."""
        token = _stream_being_read.set(self)
        try:
            yield
        finally:
            _stream_being_read.reset(token)

    def keep(self, usage):
        if _reports_counts(usage):
            self._usage = usage

    def replacing(self, litellm_usage):
        """The provider's usage when LiteLLM reported other counts for the stream, else None."""
        if self._usage is None or _counts(self._usage) == _counts(litellm_usage):
            return None
        return self._usage


def _keep_parsed_usage(wrapped, _instance, args, kwargs):
    parsed = wrapped(*args, **kwargs)
    stream = _stream_being_read.get()
    if stream is not None:
        stream.keep(_field(parsed, "usage"))
    return parsed


def install():
    """Watch LiteLLM's parser of legacy text-completion chunks; a LiteLLM without it is left alone."""
    try:
        wrap_once(f"litellm.{PARSER_METHOD}", PARSER_MODULE, PARSER_METHOD, _keep_parsed_usage)
    except (ImportError, AttributeError):
        pass
