"""Offers each async text run's attribution to the model call made for it.

langchain-core's ``BaseLLM.agenerate`` starts a text model's runs with
``asyncio.gather``, so each handler's ``on_llm_start`` publishes its run's
callback metadata in a child task, and that publication is gone when
``_agenerate_helper`` makes the model call in the caller's task. A transport
wrap there would find nothing to take, and the OpenAI text-completion usage
capture would never ask a streamed call for its usage.

This wrap of ``_agenerate_helper`` looks up the publications of the runs it
was handed and offers them to the model call it makes, naming the run being
generated when there is only one. It sends no record, checks no cap and
closes nothing, and with no publication to offer, a batch whose runs carry
different attribution, or run managers it does not recognise, it calls straight
through. It acts for every provider's text model, so it installs on its own,
whatever the OpenAI SDK supports.
"""
import logging
from collections.abc import Sequence
from typing import Any, Optional, Tuple

from revenium_middleware._core.call_ownership import (
    CallbackMetadata, generating_for_run, metadata_of_model_call, offering_model_calls,
)
from revenium_middleware._core.patch_registry import register_patch, unregister_patch

from ._patch_keys import CAPTURE_KEY_PREFIX

logger = logging.getLogger("revenium_middleware.langchain")

_LANGCHAIN_TEXT_MODELS = "langchain_core.language_models.llms"
_AGENERATE_HELPER = "BaseLLM._agenerate_helper"
_RUN_MANAGERS_POSITION = 2


def _publications_to_offer(publications: Tuple[CallbackMetadata, ...]) -> Tuple[CallbackMetadata, ...]:
    """Which of the runs' publications the model call is offered: all of them, whatever the provider."""
    return publications


def _run_managers(args, kwargs) -> Optional[Sequence]:
    if "run_managers" in kwargs:
        run_managers = kwargs["run_managers"]
    elif len(args) > _RUN_MANAGERS_POSITION:
        run_managers = args[_RUN_MANAGERS_POSITION]
    else:
        return None
    if not isinstance(run_managers, Sequence) or isinstance(run_managers, (str, bytes)):
        return None
    if any(getattr(run_manager, "run_id", None) is None for run_manager in run_managers):
        return None
    return run_managers


def _publications_by_run(run_managers: Sequence) -> Tuple[Tuple[CallbackMetadata, ...], ...]:
    from .unified_handler import publications_of_run

    return tuple(publications_of_run(run_manager.run_id) for run_manager in run_managers)


def _runs_attributed_alike(runs: Tuple[Tuple[CallbackMetadata, ...], ...]) -> bool:
    """Whether every run carries the same attribution. A text model that makes one
    call per prompt pairs calls with runs by recency, not identity, so runs that
    differ could each be recorded and checked under another prompt's attribution."""
    return all(metadata_of_model_call(run) == metadata_of_model_call(runs[0]) for run in runs)


async def _agenerate_with_its_runs_offered(wrapped, instance, args, kwargs) -> Any:
    run_managers = _run_managers(args, kwargs)
    if run_managers is None:
        logger.debug("An async text run's attribution is not offered: unexpected run managers in _agenerate_helper")
        return await wrapped(*args, **kwargs)
    runs = _publications_by_run(run_managers)
    if not _runs_attributed_alike(runs):
        logger.debug("Async text runs with different attribution are not offered it: one batch, one offer")
        return await wrapped(*args, **kwargs)
    publications = _publications_to_offer(tuple(publication for run in runs for publication in run))
    if not publications:
        return await wrapped(*args, **kwargs)
    only_run = run_managers[0].run_id if len(run_managers) == 1 else None
    with offering_model_calls(publications), generating_for_run(only_run):
        return await wrapped(*args, **kwargs)


def install_async_text_run_offer() -> None:
    """Wrap langchain-core's ``BaseLLM._agenerate_helper`` when wrapt and langchain-core are installed."""
    try:
        import wrapt
    except ImportError:  # the callback reports the missing wrapt, with its install command, when built
        return
    key = f"{CAPTURE_KEY_PREFIX}{_LANGCHAIN_TEXT_MODELS}.{_AGENERATE_HELPER}"
    if not register_patch(key):
        return
    try:
        wrapt.wrap_function_wrapper(_LANGCHAIN_TEXT_MODELS, _AGENERATE_HELPER, _agenerate_with_its_runs_offered)
    except (ImportError, AttributeError) as error:
        unregister_patch(key)
        logger.debug("Async text runs are not offered their attribution for %s: %s", key, error)
