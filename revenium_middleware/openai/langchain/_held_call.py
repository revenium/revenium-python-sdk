"""A LangChain Bedrock call by a routed ARN, held until the Bedrock
transport's lookup names the model the ARN runs.

The record keeps the run's own small fields, with the reply already cut to
the capture limit: never the LangChain response, the raw messages or the
model's full serialized settings, so a held call costs a few small values.
"""
import datetime
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from revenium_middleware._core.config import Config

# Run fields a held record never keeps whole: the model's full serialized
# settings (only its class path is read) and the run's group of handlers.
_FIELDS_NOT_KEPT = frozenset({'serialized', 'run_group'})


@dataclass(frozen=True)
class HeldLangChainRecord:
    """The callback's record of one call, sent under the model its ARN's lookup names.

    LangChain recorded these calls under the ARN with their token counts
    before the lookup existed, so they are still sent under the ARN when the
    lookup fails or finds a model other than Claude.
    """

    record: Callable[[Any, Dict[str, Any]], bool]
    usage: Any
    run_info: Dict[str, Any]
    sends_when_not_claude: bool = True
    sends_when_unresolved: bool = True

    def send(self, model_id: str) -> bool:
        return self.record(self.usage, dict(self.run_info, response_model=model_id))


def _reply_within_the_capture_limit(reply: Optional[str]) -> Optional[str]:
    """One character over the limit is kept, so the record still marks the reply as cut."""
    return reply[:Config.MAX_PROMPT_LENGTH + 1] if reply else reply


def held_langchain_record(record: Callable[[Any, Dict[str, Any]], bool], usage: Any,
                          run_info: Dict[str, Any]) -> HeldLangChainRecord:
    """The record of the run ``run_info`` describes, ended now, for ``record`` to send later."""
    kept = {field: value for field, value in run_info.items() if field not in _FIELDS_NOT_KEPT}
    serialized = run_info.get('serialized')
    kept.update(
        serialized={'id': list(serialized.get('id') or [])} if isinstance(serialized, dict) else {},
        invocation_params=dict(run_info.get('invocation_params') or {}),
        reply=_reply_within_the_capture_limit(run_info.get('reply')),
        response_time_dt=datetime.datetime.now(datetime.timezone.utc),
    )
    return HeldLangChainRecord(record, dict(usage) if isinstance(usage, dict) else usage, kept)


@dataclass(frozen=True)
class HeldConverseProfileRecord:
    """A ``ChatBedrockConverse`` call by an application inference profile,
    sent under the Claude model its lookup names, which carries the
    profile's geography.

    LangChain names the profile's base model itself, which is priced, so the
    call is sent under that base model whenever it would otherwise go under
    the ARN, which is priced at zero.
    """

    inner: HeldLangChainRecord
    arn: str
    base_model: str
    sends_when_not_claude: bool = True
    sends_when_unresolved: bool = True

    def send(self, model_id: str) -> bool:
        return self.inner.send(self.base_model if model_id == self.arn else model_id)


def hold_until_routed(arn: str, held: HeldLangChainRecord, recorded_model: str) -> None:
    """Hold ``held``, recorded under ``recorded_model`` until now, until ``arn``'s model is known."""
    # Registered only by revenium_middleware.anthropic, so importing the module installs nothing new here.
    from revenium_middleware.anthropic import bedrock_transport

    record = held if recorded_model == arn else HeldConverseProfileRecord(held, arn, recorded_model)
    bedrock_transport.held_records().hold(arn, record)
