"""The charge Perplexity reports in ``usage.cost``, mapped to the metering cost fields.

Perplexity's ``total_cost`` already includes its flat per-request fee, which no token count
can rebuild, so it is forwarded as reported and never summed from the parts.

This module lives in ``_core`` because importing ``revenium_middleware.perplexity`` or
``revenium_middleware.openai`` patches provider clients, and both middlewares need it.
"""
import fnmatch
import inspect
import logging
import math
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse

from .litellm_proxy_router import running_proxy_router

PERPLEXITY_UPSTREAM = "perplexity"
PERPLEXITY_HOST = "api.perplexity.ai"
PERPLEXITY_DOMAIN = "perplexity.ai"
OPENAI_COMPATIBLE_UPSTREAMS = frozenset({"openai", "openai_like", "custom_openai"})
# Where LiteLLM 1.110 and later keep an upstream's own usage.cost once they have
# written their own bill into usage.cost.
LITELLM_UPSTREAM_USAGE_COST = "upstream_usage_cost"
LITELLM_PER_REQUEST_DEPLOYMENT_MARKER = "original_model_id"
LITELLM_CACHE_HIT = "cache_hit"

logger = logging.getLogger("revenium_middleware")

# Metering field -> Perplexity's names for it: chat completions first, then the Responses API.
_REPORTED_COST_FIELDS = {
    "input_token_cost": ("input_tokens_cost", "input_cost"),
    "output_token_cost": ("output_tokens_cost", "output_cost"),
    "total_cost": ("total_cost",),
}
REPORTED_COST_FIELD_NAMES = tuple(_REPORTED_COST_FIELDS)


def _cost_value(cost: Any, name: str) -> Any:
    if isinstance(cost, dict):
        return cost.get(name)
    return getattr(cost, name, None)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _usage_cost(carrier: Any) -> Any:
    usage = getattr(carrier, 'usage', None)
    return getattr(usage, 'cost', None) if usage else None


def reported_cost_of(item: Any) -> Any:
    """The ``usage.cost`` Perplexity attached to a response, a stream chunk or
    a Responses stream event (whose response carries it), or None."""
    cost = _usage_cost(item)
    return cost if cost is not None else _usage_cost(getattr(item, 'response', None))


def reported_cost_fields(usage: Any) -> Dict[str, float]:
    """Perplexity's own charge in ``usage.cost``, keyed by metering field; empty when it reported none.
    LiteLLM flattens the cost on a stream's usage chunk to the bare total."""
    cost = getattr(usage, 'cost', None) if usage else None
    if _is_finite_number(cost):
        return {"total_cost": float(cost)}
    if cost is None:
        return {}
    reported = {}
    for field, sources in _REPORTED_COST_FIELDS.items():
        value = next((value for value in (_cost_value(cost, source) for source in sources)
                      if _is_finite_number(value)), None)
        if value is not None:
            reported[field] = float(value)
    return reported


def is_on_perplexity_domain(api_base: Any) -> bool:
    """Whether ``api_base``'s host is ``perplexity.ai`` or one of its subdomains; a path or another host naming
    Perplexity is not."""
    try:
        host = (urlparse(str(api_base or "")).hostname or "").rstrip(".")
    except ValueError:
        return False
    return host == PERPLEXITY_DOMAIN or host.endswith("." + PERPLEXITY_DOMAIN)


def _names_perplexity(api_base: Any) -> bool:
    return PERPLEXITY_UPSTREAM in str(api_base or "").lower()


def _routed_deployment(*litellm_params_sources: Any) -> Mapping:
    """The deployment LiteLLM's router chose, as it recorded it in the call's metadata: the operator's
    ``model`` under ``deployment`` and its ``api_base``. The router writes both over whatever the
    caller's request metadata held, so a caller cannot name them; empty when no router recorded one."""
    for params in litellm_params_sources:
        metadata = params.get("metadata") if isinstance(params, Mapping) else None
        if isinstance(metadata, Mapping) and isinstance(metadata.get("deployment"), str):
            return metadata
    return {}


def _deployment_provider(deployment: Mapping) -> Optional[str]:
    provider, separator, _ = deployment.get("deployment", "").partition("/")
    return provider if separator else None


def _built_from_caller_credentials(deployment: Mapping) -> bool:
    """LiteLLM marks a per-request deployment built from a caller's own ``api_base`` or key with
    the id of the operator's deployment it copied (``model_info.original_model_id``)."""
    model_info = deployment.get("model_info")
    return isinstance(model_info, Mapping) and LITELLM_PER_REQUEST_DEPLOYMENT_MARKER in model_info


def _registered_deployment(router: Any, deployment_id: str) -> Any:
    """LiteLLM 1.110 moved the lookup to ``registry().deployment``; 1.105 has only ``get_deployment``."""
    registry = getattr(router, "registry", None)
    if callable(registry):
        return registry().deployment(deployment_id)
    return router.get_deployment(deployment_id)


def _registered_on_the_proxys_router(deployment: Mapping) -> bool:
    """Whether the record's deployment is one the proxy's own router holds, at the same model and
    address. A router built from a caller's ``user_config`` and a per-request copy made from a
    caller's credentials are never registered there, and a caller who copies a registered id
    into its own ``user_config`` cannot also make its own deployment's address the operator's."""
    model_info = deployment.get("model_info")
    deployment_id = model_info.get("id") if isinstance(model_info, Mapping) else None
    router = running_proxy_router()
    if not isinstance(deployment_id, str) or not deployment_id or router is None:
        return False
    try:
        registered_params = getattr(_registered_deployment(router, deployment_id), "litellm_params", None)
    except Exception:  # noqa: BLE001 - an unreadable router means no cost, never a failed call
        logger.debug("Could not read the LiteLLM proxy's router; the call stays token-priced", exc_info=True)
        return False
    return (registered_params is not None
            and _serves_model(getattr(registered_params, "model", None), deployment.get("deployment"))
            and getattr(registered_params, "api_base", None) == deployment.get("api_base"))


def _serves_model(registered_model: Any, recorded_model: Any) -> bool:
    """A wildcard deployment (``perplexity/*``, ``*``) is recorded under the model the caller asked for."""
    if not isinstance(registered_model, str) or not isinstance(recorded_model, str):
        return False
    return fnmatch.fnmatchcase(recorded_model, registered_model) if "*" in registered_model \
        else registered_model == recorded_model


def _deployment_is_perplexitys(deployment: Mapping) -> bool:
    """Only an operator's own deployment counts: a ``perplexity/`` one, a catch-all included, at no address
    or one naming Perplexity, since it may point at another server; or an OpenAI-compatible one whose address
    names Perplexity anywhere, path included, a looser address rule than client mode's
    ``litellm_provider.perplexity_serves``, which takes Perplexity's domain only. Any other provider is billed
    by its own tokens whatever its address says."""
    if _built_from_caller_credentials(deployment) or not _registered_on_the_proxys_router(deployment):
        return False
    api_base = deployment.get("api_base")
    if api_base and not _names_perplexity(api_base):
        return False
    provider = _deployment_provider(deployment)
    return provider == PERPLEXITY_UPSTREAM or (provider in OPENAI_COMPATIBLE_UPSTREAMS and bool(api_base))


def _same_address(called: Any, recorded: Any) -> bool:
    return isinstance(called, str) and isinstance(recorded, str) and called.rstrip("/") == recorded.rstrip("/")


def _is_perplexity_api_host(address: Any) -> bool:
    return isinstance(address, str) and urlparse(address).hostname == PERPLEXITY_HOST


def _called_the_recorded_address(recorded_api_base: Any, *call_params_sources: Any) -> bool:
    """Whether the address LiteLLM called is the deployment's. The router records the deployment's
    ``api_base``, but LiteLLM calls a deployment's ``base_url`` over it, and a caller's own
    ``user_config`` deployment can carry one; the address LiteLLM resolved is in the call's params.
    A deployment with no address must have been called at Perplexity's own host, which LiteLLM
    logs for it. A test answer (``mock_response``) calls no one and logs no address."""
    for params in call_params_sources:
        if isinstance(params, Mapping) and "api_base" in params:
            called = params["api_base"]
            if recorded_api_base:
                return _same_address(called, recorded_api_base)
            return _is_perplexity_api_host(called)
    return False


def _answered_from_cache(response: Any, model_call_details: Any, logging_obj: Any) -> bool:
    """LiteLLM marks an answer its response cache served in three places: the response's hidden
    params, the call details its logging hands to callbacks once the call is logged, and the logging
    object's ``caching_details`` the moment the cache answers, the only one a streamed answer carries
    by the time the post-call hook runs. A marker can only take a cost away, never add one."""
    sources = (getattr(response, "_hidden_params", None), model_call_details,
               getattr(logging_obj, "caching_details", None))
    return any(isinstance(source, Mapping) and source.get(LITELLM_CACHE_HIT) is True for source in sources)


def litellm_reported_cost_fields(hidden_params: Any, usage: Any) -> Dict[str, float]:
    """The upstream's own charge on a LiteLLM response, keyed by metering field. Once LiteLLM has
    written its bill into ``usage.cost`` only the figure it set aside is the upstream's, and a
    figure it could not keep leaves the call token-priced."""
    if isinstance(hidden_params, Mapping) and LITELLM_UPSTREAM_USAGE_COST in hidden_params:
        return reported_cost_fields(SimpleNamespace(cost=hidden_params[LITELLM_UPSTREAM_USAGE_COST]))
    return reported_cost_fields(usage)


def litellm_bills_streams_itself() -> bool:
    """Whether the installed LiteLLM writes its own bill into a stream's ``usage.cost``, setting the upstream's
    figure aside under ``LITELLM_UPSTREAM_USAGE_COST`` only when that was a bare number, which Perplexity's
    breakdown is not."""
    try:
        from litellm.litellm_core_utils import core_helpers
    except ImportError:
        return False
    return getattr(core_helpers, "UPSTREAM_USAGE_COST", None) == LITELLM_UPSTREAM_USAGE_COST


def perplexity_deployment_called(litellm_params: Any, model_call_details: Any = None) -> bool:
    """Whether LiteLLM's router called the operator's own Perplexity deployment, at that deployment's address.
    The deployment decides, not the caller's ``custom_llm_provider``, which LiteLLM serves over it."""
    nested_params = model_call_details.get("litellm_params") if isinstance(model_call_details, Mapping) else None
    deployment = _routed_deployment(litellm_params, nested_params)
    return _deployment_is_perplexitys(deployment) and \
        _called_the_recorded_address(deployment.get("api_base"), litellm_params, nested_params)


def carries_perplexity_reported_cost(response: Any, litellm_params: Any, model_call_details: Any = None,
                                     logging_obj: Any = None) -> bool:
    """Whether the row for a call LiteLLM served carries Perplexity's reported cost, whichever meter writes
    it: the router called the operator's own Perplexity deployment (``perplexity_deployment_called``), and
    LiteLLM's response cache did not answer the call, since Perplexity charged for the first call only."""
    return perplexity_deployment_called(litellm_params, model_call_details) and \
        not _answered_from_cache(response, model_call_details, logging_obj)


def served_perplexity_cost_fields(response: Any, usage: Any, litellm_params: Any,
                                  model_call_details: Any = None, logging_obj: Any = None) -> Dict[str, float]:
    """Perplexity's own charge for a call LiteLLM served, keyed by metering field. Empty unless
    ``carries_perplexity_reported_cost``, and empty when Perplexity's total is not a positive number: a stream
    that lost its last chunk's charge keeps the zero skeleton of the interim chunks."""
    if not carries_perplexity_reported_cost(response, litellm_params, model_call_details, logging_obj):
        return {}
    reported = litellm_reported_cost_fields(getattr(response, "_hidden_params", None), usage)
    return reported if reported.get("total_cost", 0) > 0 else {}


def extract_reported_cost(response: Any) -> Dict[str, float]:
    """Perplexity's own charge for the call, keyed by metering field; empty when it reported none."""
    return reported_cost_fields(getattr(response, 'usage', None))


class ReportedCostReadingStream:
    """Passes a Perplexity stream through unchanged, handing each item to ``observe`` as it goes by."""

    def __init__(self, stream: Any, observe: Callable[[Any], None]):
        self._stream = stream
        self._observe = observe
        self._iterator = None

    def __iter__(self):
        return self

    def __next__(self):
        if self._iterator is None:
            self._iterator = iter(self._stream)
        item = next(self._iterator)
        self._observe(item)
        return item

    def __enter__(self):
        self._stream.__enter__()
        return self

    def __exit__(self, *exc_info):
        return self._stream.__exit__(*exc_info)

    def __getattr__(self, name):
        return getattr(self._stream, name)


class AsyncReportedCostReadingStream:
    """The async form of ``ReportedCostReadingStream``."""

    def __init__(self, stream: Any, observe: Callable[[Any], None]):
        self._stream = stream
        self._observe = observe
        self._iterator = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._iterator is None:
            self._iterator = self._stream.__aiter__()
        item = await self._iterator.__anext__()
        self._observe(item)
        return item

    async def __aenter__(self):
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *exc_info):
        return await self._stream.__aexit__(*exc_info)

    async def aclose(self):
        """Closes the wrapped stream. openai's ``AsyncStream`` has only ``close``, and a
        caller that stops early (langchain-openai's chunk timeout) looks for ``aclose``."""
        close = getattr(self._stream, "aclose", None) or getattr(self._stream, "close", None)
        if close is None:
            return
        closed = close()
        if inspect.isawaitable(closed):
            await closed

    def __getattr__(self, name):
        return getattr(self._stream, name)


def read_reported_usage(response: Any, observe: Callable[[Any], None]) -> Any:
    """``response`` with each chunk or event it yields handed to ``observe``: a stream comes
    back wrapped, and anything else is observed at once and returned as it is."""
    if hasattr(response, "__next__"):
        return ReportedCostReadingStream(response, observe)
    if hasattr(response, "__anext__"):
        return AsyncReportedCostReadingStream(response, observe)
    observe(response)
    return response
