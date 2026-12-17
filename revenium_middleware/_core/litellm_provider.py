"""The provider a LiteLLM call is metered and capped under.

A LiteLLM call is recorded under the vendor that served it, with the label the
SDK's own integration for that vendor sends, so its spend sits with the
vendor's direct calls and a cap scoped to the vendor holds it. A vendor the
SDK has no integration for, or a call whose vendor LiteLLM did not name, is
recorded under ``LITELLM``.

The record's ``model_host`` keeps the LiteLLM provider name, the host that
invoices the call, so the platform's pricing can follow it where the label
alone does not (Claude on Vertex AI is labelled ANTHROPIC but billed by
Google). LiteLLM's variant spellings are folded onto the names
coding-assistant records already send, so one host groups as one value.
"""
from typing import Any, Dict, Iterable, Mapping, Optional

from revenium_middleware._core.cache_tokens import names_claude_model, serving_provider
from revenium_middleware._core.perplexity_cost import (
    OPENAI_COMPATIBLE_UPSTREAMS, PERPLEXITY_UPSTREAM, is_on_perplexity_domain,
)

LITELLM_PROVIDER = "LITELLM"
ANTHROPIC_PROVIDER = "ANTHROPIC"

_FAMILIES_BY_LITELLM_VARIANT = {
    "text-completion-openai": "openai",
    "azure_text": "azure",
    "anthropic_text": "anthropic",
    "vertex_ai_beta": "vertex_ai",
    "ollama_chat": "ollama",
    "cohere_chat": "cohere",
}
_PROVIDERS_BY_LITELLM_FAMILY = {
    "openai": "OPENAI",
    "azure": "Azure",
    "anthropic": ANTHROPIC_PROVIDER,
    "bedrock": "Bedrock",
    "gemini": "Google",
    "vertex_ai": "Google",
    "xai": "XAI",
    PERPLEXITY_UPSTREAM: "PERPLEXITY",
    "ollama": "OLLAMA",
    "mistral": "MISTRAL",
    "cohere": "COHERE",
    "huggingface": "HUGGINGFACE",
}
# Claude on these hosts carries the label the Anthropic integration sends for its Vertex AI and
# Foundry clients; another model there keeps the host's own label.
_CLAUDE_PROVIDERS_BY_LITELLM_FAMILY = {
    "vertex_ai": ANTHROPIC_PROVIDER,
    "azure_ai": "Foundry",
}
_MODEL_HOSTS_BY_LITELLM_FAMILY = {
    "vertex_ai": "vertex",
    "azure_ai": "foundry",
}
# LiteLLM's provider names are short lower-case slugs; anything else is not sent.
_MODEL_HOST_MAX_LENGTH = 64


def _litellm_family(litellm_provider: Optional[str]) -> str:
    """``litellm_provider`` normalised, with LiteLLM's variant spellings folded onto their family."""
    name = str(litellm_provider or "").strip().lower()
    return _FAMILIES_BY_LITELLM_VARIANT.get(name, name)


def metered_provider(litellm_provider: Optional[str], model: Any) -> str:
    """The provider label for a call LiteLLM sent ``model`` to ``litellm_provider``."""
    family = _litellm_family(litellm_provider)
    if family in _CLAUDE_PROVIDERS_BY_LITELLM_FAMILY and names_claude_model(model):
        return _CLAUDE_PROVIDERS_BY_LITELLM_FAMILY[family]
    return _PROVIDERS_BY_LITELLM_FAMILY.get(family, LITELLM_PROVIDER)


def route_prefix(model: Any) -> Optional[str]:
    """The ``provider/`` segment LiteLLM routes ``model`` by, or None for a bare name."""
    if not isinstance(model, str) or "/" not in model:
        return None
    return model.split("/", 1)[0].strip().lower() or None


def routed_api_base(params: Mapping[str, Any]) -> Any:
    """The address a call is sent to. LiteLLM takes ``base_url`` as an alias
    of ``api_base`` and lets it win when both are given."""
    base_url = params.get("base_url")
    return base_url if base_url is not None else params.get("api_base")


def litellm_routed_provider(params: Mapping[str, Any], model: Any) -> str:
    """The provider LiteLLM sends ``model`` to with ``params``' ``custom_llm_provider`` and address, resolved
    as LiteLLM resolves it; raises whatever LiteLLM raises for a route it cannot resolve."""
    from litellm import get_llm_provider

    return get_llm_provider(model, custom_llm_provider=params.get("custom_llm_provider"),
                            api_base=routed_api_base(params))[1]


def resolved_litellm_provider(params: Any, model: Any) -> Optional[str]:
    """``litellm_routed_provider``, else the provider ``params`` or ``model``'s route prefix names."""
    params = params if hasattr(params, "get") else {}
    try:
        return litellm_routed_provider(params, model)
    except Exception:  # noqa: BLE001 - an unresolvable route falls back to what it names
        return serving_provider(params) or route_prefix(model)


def _is_slug(name: str) -> bool:
    return 0 < len(name) <= _MODEL_HOST_MAX_LENGTH and all(
        c.isascii() and (c.isalnum() or c in "_.-") for c in name)


def model_host(litellm_provider: Optional[str]) -> Optional[str]:
    """The ``model_host`` of a call LiteLLM sent to ``litellm_provider``, or None when it names none."""
    family = _litellm_family(litellm_provider)
    host = _MODEL_HOSTS_BY_LITELLM_FAMILY.get(family, family)
    return host if _is_slug(host) else None


def model_host_field(litellm_provider: Optional[str]) -> Dict[str, str]:
    """``{"model_host": ...}`` for a named provider, else empty: an explicit None would reach the wire as null."""
    host = model_host(litellm_provider)
    return {"model_host": host} if host else {}


def attribution(litellm_provider: Optional[str], model: Any) -> Dict[str, str]:
    """The ``provider`` and ``model_host`` of the record of a call LiteLLM sent to ``litellm_provider``."""
    return {"provider": metered_provider(litellm_provider, model), **model_host_field(litellm_provider)}


def recorded_attribution(sources: Iterable[Any], model: Any = None) -> Dict[str, str]:
    """The ``provider`` and ``model_host`` of the record of a call a LiteLLM gateway served, from the surfaces
    LiteLLM filled. ``model`` never names the provider: until LiteLLM routes a call its logging object still
    holds the model the caller requested."""
    return attribution(serving_provider(*sources), model)


def perplexity_serves(litellm_provider: Optional[str], api_base: Any) -> bool:
    """Whether Perplexity answers a call LiteLLM sends to ``litellm_provider`` at ``api_base``: through LiteLLM's
    Perplexity provider, or through an OpenAI-compatible route at an address on Perplexity's domain. A path or
    another host naming Perplexity is a gateway's address, not Perplexity's. Any other provider is billed by its
    own tokens whatever its address says."""
    if litellm_provider == PERPLEXITY_UPSTREAM:
        return True
    return litellm_provider in OPENAI_COMPATIBLE_UPSTREAMS and is_on_perplexity_domain(api_base)


def invoicing_provider(litellm_provider: Optional[str], perplexity_served: bool) -> Optional[str]:
    """The LiteLLM provider that invoices the call: Perplexity when it served the call, else ``litellm_provider``."""
    return PERPLEXITY_UPSTREAM if perplexity_served else litellm_provider


def served_attribution(litellm_provider: Optional[str], model: Any, api_base: Any) -> Dict[str, str]:
    """The ``provider`` and ``model_host`` of a call LiteLLM sent to ``litellm_provider`` at ``api_base``."""
    return attribution(invoicing_provider(litellm_provider, perplexity_serves(litellm_provider, api_base)), model)
