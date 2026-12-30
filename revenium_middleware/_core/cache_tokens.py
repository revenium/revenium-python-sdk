"""Tolerant field access for provider usage objects (dict or attribute-style).

Cache token fields differ by provider surface:

- Anthropic-style: top-level ``cache_read_input_tokens`` / ``cache_creation_input_tokens``,
  plus the nested per-TTL breakdown under ``cache_creation``.
- OpenAI-style: nested ``prompt_tokens_details.cached_tokens`` for reads and
  ``cache_write_tokens`` for writes, both counted inside the prompt. The
  Responses API nests them in ``input_tokens_details``, whose read, in this
  module, only ``responses_cache_read_tokens`` returns.

See BACK-2391 for the history of this bug class (hardcoded/zeroed cache-token
fields recurring across multiple emitters) and BACK-1925 for the LiteLLM
client's cache-token contract, which this module's defaults must not break.
"""
import logging
import threading
from numbers import Number
from typing import Any, Dict, NamedTuple, Optional, Tuple

from revenium_middleware._core.json_safe import _warn_once
from revenium_middleware._core.package_versions import installed_version, release_of

logger = logging.getLogger("revenium_middleware")

_COUNT_NOT_FINITE = "was NaN or infinite and was not recorded"


class CacheTokens(NamedTuple):
    cache_read_tokens: int
    cache_creation_tokens: int


def _get(source: Any, name: str) -> Any:
    """Read `name` from a dict or an attribute-style object; None if absent."""
    if source is None:
        return None
    if isinstance(source, dict):
        return source.get(name)
    return getattr(source, name, None)


def get_usage_field(usage: Any, name: str, default: int = 0) -> Any:
    """Read a single usage field through the same tolerant accessor as
    `extract_cache_tokens`, so cache fields and base token fields (prompt/
    completion/total) are read consistently from the same dict-or-object
    usage value. Missing or None fields return `default`.

    Normalizing a usage object to a plain dict *before* reading it (e.g. to
    simplify a `.get(...)` call) silently drops every field for
    attribute-style usage objects that fall through that normalization --
    exactly the inconsistency this function exists to prevent. Callers with
    multiple fields to read from the same `usage` value should read all of
    them through this function (or `extract_cache_tokens`) rather than
    normalizing `usage` itself first.
    """
    value = _get(usage, name)
    return default if value is None else value


def extract_cache_tokens(usage: Any) -> CacheTokens:
    """Extract (cache_read_tokens, cache_creation_tokens) from a usage object.

    Tolerates dicts and attribute-style objects (SimpleNamespace, SDK response
    models) and treats missing or None fields as 0. Checked in order:

    1. OpenAI-style nested cache reads: ``usage.prompt_tokens_details.cached_tokens``
    2. Anthropic-style top-level cache reads: ``usage.cache_read_input_tokens``
    3. Anthropic-style top-level cache creation: ``usage.cache_creation_input_tokens``
    4. OpenAI-style nested cache writes: see ``openai_cache_write_tokens``
    """
    prompt_details = _get(usage, "prompt_tokens_details")
    cache_read_tokens = get_usage_field(prompt_details, "cached_tokens", 0)
    if not cache_read_tokens:
        cache_read_tokens = get_usage_field(usage, "cache_read_input_tokens", 0)
    cache_creation_tokens = get_usage_field(usage, "cache_creation_input_tokens", 0)
    if not cache_creation_tokens:
        cache_creation_tokens = openai_cache_write_tokens(usage)

    return CacheTokens(cache_read_tokens=cache_read_tokens, cache_creation_tokens=cache_creation_tokens)


def openai_cache_write_tokens(usage: Any) -> int:
    """The prompt tokens OpenAI reports as written to its cache, or 0.

    OpenAI bills a write at its own rate (1.25x input on GPT-5.6 and later)
    and counts it inside ``prompt_tokens`` / ``input_tokens``. Absent, None,
    non-numeric and non-positive values all mean no write.

    Usage that carries a top-level ``cache_creation_input_tokens`` is
    Anthropic-shaped: LiteLLM mirrors an Anthropic or Bedrock write into the
    nested ``cache_write_tokens`` as well, and that write is already owned by
    the top-level count and ``billable_input_tokens``. Reading the mirror would
    take it out of the prompt a second time.
    """
    if _get(usage, "cache_creation_input_tokens") is not None:
        return 0
    for details_name in ("input_tokens_details", "prompt_tokens_details"):
        written = _optional_token_count(_get(usage, details_name), "cache_write_tokens")
        if written is not None and written > 0:
            return written
    return 0


def responses_cache_read_tokens(usage: Any) -> int:
    """The cache read a Responses usage reports inside its ``input_tokens``, or 0.

    Apart from ``extract_cache_tokens`` because its callers would report this
    read without knowing whether the input beside it must still hold it.
    """
    cached = _optional_token_count(_get(usage, "input_tokens_details"), "cached_tokens")
    return max(cached or 0, 0)


def without_openai_cache_writes(prompt_tokens: int, usage: Any) -> int:
    """``prompt_tokens`` less the OpenAI cache write it contains, never below 0.

    Cache reads stay in: the platform removes them itself for OpenAI-shaped
    rows (see ``billable_input_tokens``). The exception is every other id than
    an in-Region GPT or Grok one on Bedrock's OpenAI-compatible runtime routes,
    whose read ``billable_input_tokens`` removes
    (``_BEDROCK_OPENAI_SHAPED_ROUTES``, BACK-6110).
    """
    written = openai_cache_write_tokens(usage)
    if not prompt_tokens or not written:
        return prompt_tokens
    return max(0, prompt_tokens - written)


def billable_input_tokens(
    prompt_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
    prompt_folds_cache: bool,
) -> int:
    """The part of a prompt count that Revenium prices at the input rate.

    ``prompt_tokens`` is the OpenAI and LiteLLM spelling, and whether the cache
    tokens sit inside it in a way this row may remove depends on which upstream
    served the call, which only the caller knows: hence ``prompt_folds_cache``.
    (Anthropic's own ``input_tokens`` spelling reports the cache buckets beside
    it and never reaches this function.)

    Getting that scope wrong costs money in both directions. Left folded for a
    response whose cache LiteLLM counted inside the prompt, the cache tokens are priced once at the input rate and
    again in ``cache_read_token_count`` / ``cache_creation_token_count``, which
    is the 4.5x this fix exists for (BACK-3334). Taken out for an OpenAI-shaped
    provider, they are taken out twice: hypercurrent's
    ``AICompletionMetricProcessor.normalizeCacheOverlap`` subtracts
    ``cacheReadTokenCount`` from ``inputTokenCount`` itself for catalog models
    whose provider is OPENAI, GROQ, XAI, AZURE or GEMINI (many Gemini names are
    priced from a ``vertex_ai-language-models`` row instead) -- its documented
    invariant is that the stored input count is gross -- so an input sent
    without its read is charged for too few tokens, unless it is smaller than
    the read, which the platform then prices as sent. A mirror of
    that provider set lives in isotope's ``AiMetricsCosted`` SQL. Anthropic is
    deliberately absent from both, which is why the SDK must remove Claude's
    overlap itself, exactly once per record: here for the LiteLLM rows (client
    and gateway), for direct Anthropic and for Claude on Bedrock, Vertex AI or
    Microsoft Foundry (``azure_ai``), and through ``prompt_folds_claude_cache`` for the OpenAI client's records
    of a gateway serving Claude. On Bedrock the cache is also removed for every
    call ``prompt_tokens_fold_cache`` answers True for, whatever the model is
    called, except the read of an in-Region GPT or Grok id, which callers leave
    in through ``cache_read_the_sdk_takes_out``. Every other model's prompt count is
    reported exactly as LiteLLM built it.

    A count that comes out negative contradicts the cache counts reported
    beside it, so it is reported unchanged and said out loud rather than
    clamped to a figure no provider sent.
    """
    if not prompt_tokens or not prompt_folds_cache:
        return prompt_tokens
    billable = prompt_tokens - cache_read_tokens - cache_creation_tokens
    if billable < 0:
        warn_usage_counts_contradict(prompt_tokens, cache_read_tokens, cache_creation_tokens)
        return prompt_tokens
    return billable


def warn_usage_counts_contradict(prompt_tokens: int, cache_read_tokens: int, cache_creation_tokens: int) -> None:
    logger.warning(
        "Usage counts contradict each other: the prompt count %s is smaller than "
        "the cache tokens reported inside it (read %s, creation %s); not taking "
        "the cache read out of it",
        prompt_tokens, cache_read_tokens, cache_creation_tokens,
    )


ANTHROPIC_MESSAGES_CALL_TYPE = "anthropic_messages"
FOUNDRY_UPSTREAM = "azure_ai"

# LiteLLM ``custom_llm_provider`` values whose usage conversion folds the cache
# buckets into ``prompt_tokens`` *and* whose rows the platform stores as sent.
# Anthropic-shaped usage is the one usage shape Revenium never normalizes
# server-side (see billable_input_tokens), so it is the overlap this row
# removes: here for direct Anthropic, and in ``_CLAUDE_HOSTING_PROVIDERS``
# for Claude on Bedrock, Vertex AI and ``azure_ai``, plus the Bedrock conversions that build
# the same shape whatever the model is named. The only OpenAI-shaped overlap
# removed is the read on ``_BEDROCK_OPENAI_SHAPED_ROUTES``, unless the id is an
# in-Region GPT or Grok one.
_CACHE_FOLDING_PROVIDERS = frozenset({"anthropic", "anthropic_text"})

# Providers that fold the same way when the model they serve is Claude, or, on
# Bedrock, when LiteLLM's own routing picked a conversion that folds: its Vertex
# AI and ``azure_ai`` Claude routes and its Bedrock Converse, invoke-Nova and invoke-Anthropic
# conversions all build ``prompt_tokens`` as uncached input plus cache read plus
# cache write. Gemini on Vertex AI is reported gross by Google and left as
# LiteLLM built it, though the platform nets only some Gemini rows.
#
# ``bedrock_mantle`` is LiteLLM's second name for Bedrock's Mantle endpoint
# (``bedrock/mantle/<model>`` reports ``bedrock``). Only Claude is netted there:
# the platform nets the OpenAI-shaped Mantle rows itself, so netting them here
# as well would take the read out twice (BACK-6110, BACK-6099).
_CLAUDE_HOSTING_PROVIDERS = frozenset({FOUNDRY_UPSTREAM, "bedrock", "bedrock_mantle", "vertex_ai"})

# Only the top-level fields LiteLLM fills with the deployment it called.
_MODEL_FIELDS = ("model", "litellm_model_name")


def names_claude_model(model: Any) -> bool:
    """Whether a model id names Claude, the way LiteLLM itself tells on Bedrock and Vertex AI."""
    return "claude" in str(model or "").lower()


_OPENAI_CACHE_DETAILS = ("prompt_tokens_details", "input_tokens_details")
_OPENAI_CACHE_DETAIL_COUNTS = ("cached_tokens", "cache_write_tokens")


def _reports_openai_cache_details(usage: Any) -> bool:
    return any(
        _optional_token_count(_get(usage, details_name), count_name) is not None
        for details_name in _OPENAI_CACHE_DETAILS
        for count_name in _OPENAI_CACHE_DETAIL_COUNTS
    )


def prompt_folds_claude_cache(model: Any, usage: Any) -> bool:
    """Whether an OpenAI-shaped prompt count for Claude has the cache inside it.

    An OpenAI-compatible gateway serving Claude (LiteLLM, OpenRouter) folds
    Anthropic's cache read and write into ``prompt_tokens`` and reports them in
    OpenAI's detail fields, and the platform never nets Claude rows (see
    ``billable_input_tokens``). LangChain's Anthropic records carry no OpenAI
    detail fields and arrive already net, so they are left alone.
    """
    return names_claude_model(model) and _reports_openai_cache_details(usage)


def _level(source: Any) -> Any:
    return source if hasattr(source, "get") else {}


def _first_named_model(sources) -> Any:
    for source in sources:
        level = _level(source)
        for field in _MODEL_FIELDS:
            model = level.get(field)
            if model:
                return model
    return None


def _upstream_provider(sources) -> Optional[str]:
    """The lower-cased ``custom_llm_provider`` of the first source naming one, or None.

    An ``anthropic_messages`` call type met first stands for ``anthropic``.
    """
    for source in sources:
        level = _level(source)
        provider = level.get("custom_llm_provider")
        if provider:
            return str(provider).lower()
        if level.get("call_type") == ANTHROPIC_MESSAGES_CALL_TYPE:
            return "anthropic"
    return None


def upstream_provider(*sources) -> Optional[str]:
    """The LiteLLM provider that served the call, lower-cased, or None.

    ``sources`` are LiteLLM-populated surfaces in lookup order, as for
    ``prompt_tokens_fold_cache``; the first that names a provider decides.
    """
    return _upstream_provider(sources)


def serving_provider(*sources) -> Optional[str]:
    """The LiteLLM provider that served the call, asking every source for a named provider first.

    Only then may an Anthropic-route call type stand for ``anthropic``: on the
    streamed ``/v1/messages`` path the first source carries only the call type,
    and a Claude model LiteLLM served from Bedrock or Vertex is not ``anthropic``.
    """
    naming_a_provider = [source for source in sources if _level(source).get("custom_llm_provider")]
    return _upstream_provider(naming_a_provider) or _upstream_provider(sources)


def _provider_folds_cache(provider: str, sources) -> bool:
    if provider in _CACHE_FOLDING_PROVIDERS:
        return True
    if provider not in _CLAUDE_HOSTING_PROVIDERS:
        return False
    model = _first_named_model(sources)
    if names_claude_model(model):
        return True
    if provider == "bedrock" and model:
        return _bedrock_usage_folds_cache(str(model))
    return False


def prompt_tokens_fold_cache(*sources):
    """True when this call's ``prompt_tokens`` is an Anthropic count plus cache.

    Only the upstream decides, never the numbers: an OpenAI-shaped provider
    reports ``cached_tokens`` inside a prompt count the platform itself nets
    out, so subtracting here would net it out twice and price the input leg at
    zero. See ``billable_input_tokens`` for both failure modes.

    ``custom_llm_provider`` is the field to read, and which surface carries it
    depends on the hook, so every caller hands in the ones it has and the first
    that names a provider decides, in the order the caller passes them. The
    gateway hooks pass the response's own before the request's; the LiteLLM
    client passes the provider it resolved from the request first, because a
    non-streamed response does not name one.
    Only surfaces LiteLLM fills qualify: ``data["metadata"]`` on ``/v1/messages``
    is the caller's request body, so a value there would let a caller pick the
    arithmetic that sets their billed input count (see BACK-3190 for the same
    rule on headers).
    Measured against a live litellm 1.102.0 proxy: the logging event's
    ``kwargs`` and its ``litellm_params`` both carry it (also on 1.93.0),
    while on the non-streamed ``/v1/messages`` route the post-call hook
    is handed a raw provider body with no ``_hidden_params`` and a request dict
    that names no provider -- there it is ``data["litellm_logging_obj"]``'s
    ``model_call_details`` that carries both the provider and the call type.
    An ``anthropic_messages`` call type says the same thing about a route
    LiteLLM only ever serves from an Anthropic-shaped upstream, and covers a
    surface carrying the call type but no provider.

    On ``vertex_ai`` and ``azure_ai`` the model's name decides as well: one that
    contains ``claude`` is folded like Anthropic (BACK-4162, BACK-5800), any other is not.
    On ``bedrock`` Claude is folded by name, and any other model is folded when LiteLLM's own routing for it
    builds usage with a conversion that counts the cache inside the prompt
    (BACK-5780): an application inference profile ARN, Nova, and the
    OpenAI-compatible runtime routes (BACK-6110). ``cache_read_the_sdk_takes_out``
    then says whether the read comes out here. On ``bedrock_mantle`` only Claude is
    folded. The model is the first top-level ``model`` or ``litellm_model_name`` on
    any source, both normally filled by LiteLLM with the deployment it called. On ``azure_ai``, because
    LiteLLM can leave the requested model in ``_hidden_params``, another comes first: in client mode the
    answer's, when it is not Claude, else the fallback's own, when the entry LiteLLM walked names one and the
    client can tell which entry answered; in the guardrail's post-call hook and the callback's success hook
    the one in LiteLLM's call details, when it is not Claude. The caller's alias, in the request body, its
    metadata or a gateway's non-streamed ``response.model``, is never handed in by a gateway hook, so it
    cannot turn a Gemini or Bedrock Mantle GPT deployment's count into a netted one.

    With nothing to read, the prompt count stays as LiteLLM built it: reporting
    a gross count costs the cache overlap twice for Anthropic only, while
    reporting a net one costs the whole input leg for every pool the platform
    normalizes.
    """
    provider = _upstream_provider(sources)
    if provider:
        return _provider_folds_cache(provider, sources)
    logger.debug(
        "No upstream provider on this event; reporting prompt_tokens as LiteLLM "
        "built it rather than assuming the cache tokens are inside it"
    )
    return False


# Release wheels: from 1.66.0 LiteLLM added only the cache read to
# ``prompt_tokens``. ``AnthropicConfig.calculate_usage`` (direct Anthropic, and
# inherited by Vertex AI Claude and Bedrock invoke) added the write again from
# 1.77.3; Bedrock Converse's ``transform_usage`` only from 1.78.0. 1.65 and
# earlier added both on every route.
_ANTHROPIC_STYLE_READ_ONLY_FOLD_RELEASES = ((1, 66, 0), (1, 77, 3))
_CONVERSE_READ_ONLY_FOLD_RELEASES = ((1, 66, 0), (1, 78, 0))

_BEDROCK_CONVERSE_ROUTES = frozenset({"converse", "converse_like"})

# LiteLLM's OpenAI-compatible routes to Bedrock's runtime endpoint: its default
# for GPT 5.6 and, from 1.110, Grok, and the ``chat_completions/`` and
# ``openai/`` prefixes. They report the cache read inside ``prompt_tokens`` the
# way OpenAI does. For every id but an in-Region GPT or Grok one the read comes
# out here, so that these calls and the model's Converse calls are recorded in
# one form (BACK-6110).
_BEDROCK_OPENAI_SHAPED_ROUTES = frozenset({"chat_completions", "openai"})
_OPENAI_SHAPED = "openai"

# An in-Region GPT or Grok id (``openai.gpt-5.6-luna``, no ``us.`` or ``global.``) on the
# platform's own price list is priced from its ``bedrock_mantle/`` row or from a
# ``bedrock_converse`` row of its own. The platform takes the read out on both when the
# row has a cached price (hypercurrent's ``CachePoolShape``), on the second only when
# the total proves that the input holds it. A price the customer set comes first, and
# its provider decides: when it has a cached price, the read comes out under OpenAI and
# stays in under Amazon.
_BEDROCK_PROVIDERS = frozenset({"bedrock", "bedrock_mantle"})
_IN_REGION_OPENAI_SHAPED_ID_PREFIXES = ("openai.", "xai.")


def _platform_nets_the_read(model: str) -> bool:
    return model.rsplit("/", 1)[-1].lower().startswith(_IN_REGION_OPENAI_SHAPED_ID_PREFIXES)


# Stands in for hypercurrent's ``READ_INSIDE_INPUT_CACHE_PROVIDERS``, which goes
# by the provider of the catalog row a model is priced from; only LiteLLM's
# provider name is known here. ``gemini`` is on that list and left out of this
# one: many Gemini names are priced from a ``vertex_ai-language-models`` row,
# whose read the platform leaves in. ``openai`` also names self-hosted servers,
# so there the model decides (``_litellm_lists_as_openai``).
_READ_INSIDE_INPUT_PROVIDERS = frozenset({"azure", "groq", "xai"})


def _litellm_lists_as_openai(model: str) -> bool:
    """Whether the price list LiteLLM loaded has ``model``, less its route prefix, as OpenAI's own.

    A price set in a deployment's ``litellm_params`` is filed under the prefixed
    name and the deployment's id, so it does not normally answer here. A missing
    name is not logged, because it is normal for a self-hosted model.
    """
    try:
        from litellm import model_cost
    except ImportError:
        return False
    for route in ("openai/", "responses/"):
        if model.startswith(route):
            model = model[len(route):]
    return _get(model_cost.get(model), "litellm_provider") == "openai"


def platform_takes_out_the_read(*sources) -> bool:
    """Whether this call is recorded with the cache read inside its input.

    That is the form the platform expects on this provider's own price rows.
    ``sources`` are the ones handed to ``prompt_tokens_fold_cache`` for the same
    call. False means not known, not priced as sent: the platform can also
    take the read out for some Gemini names, for OpenAI names LiteLLM does not
    list, and for a cross-Region GPT or Grok id or a Kimi id on Bedrock whose
    total proves that the input holds it. This function does not cover those.
    Do not negate this to decide that the SDK may take the read out.
    """
    provider = serving_provider(*sources)
    model = str(_first_named_model(sources) or "")
    if provider == "openai":
        return _litellm_lists_as_openai(model)
    if provider in _BEDROCK_PROVIDERS:
        return _platform_nets_the_read(model)
    return provider in _READ_INSIDE_INPUT_PROVIDERS


def cache_read_the_sdk_takes_out(
    cache_read_tokens: int,
    *sources: Any,  # Any: LiteLLM hands in dicts, its own objects or None, with no shared type
) -> int:
    """The part of a cache read that ``billable_input_tokens`` may take out of the prompt count.

    Args:
        cache_read_tokens: The cache read reported for the call.
        *sources: The ones handed to ``prompt_tokens_fold_cache`` for the same call.

    Returns:
        0 for an in-Region GPT or Grok id on Bedrock, whose read is left to the
        platform, otherwise ``cache_read_tokens``.
    """
    if serving_provider(*sources) in _BEDROCK_PROVIDERS and platform_takes_out_the_read(*sources):
        return 0
    return cache_read_tokens


def total_beside_a_kept_read(
    total: int,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
    *sources: Any,  # Any: LiteLLM hands in dicts, its own objects or None, with no shared type
) -> int:
    """The total to record. For a read that an in-Region GPT or Grok id on Bedrock
    keeps in the input, it must prove that the read is there.

    A write equal to the read is left out: with it, the platform cannot tell this
    record from one whose input is already net of the read.

    Args:
        total: The total this record would otherwise carry.
        input_tokens: The recorded input, with the read in it when it was left there.
        output_tokens: The recorded output.
        cache_read_tokens: The recorded cache read.
        cache_creation_tokens: The recorded cache write.
        *sources: The ones handed to ``prompt_tokens_fold_cache`` for the same call.

    Returns:
        ``total``, unless this is a call to an in-Region GPT or Grok id on Bedrock that
        read from the cache. Then input plus output plus write, without a write equal
        to the read.
    """
    if not cache_read_tokens or cache_read_the_sdk_takes_out(cache_read_tokens, *sources):
        return total
    write_in_total = 0 if cache_creation_tokens == cache_read_tokens else cache_creation_tokens
    return input_tokens + output_tokens + write_in_total


def responses_read_can_be_reported(*sources) -> bool:
    """Whether a record may carry the read an unstreamed Responses usage holds inside its input.

    Only when this module or the platform is expected to take it out of the input.
    """
    return prompt_tokens_fold_cache(*sources) or platform_takes_out_the_read(*sources)


def _installed_litellm_version() -> Optional[str]:
    return installed_version("litellm")


def litellm_folds_cache_write(converse: bool) -> bool:
    """Whether the installed LiteLLM counts a cache write inside ``prompt_tokens``.

    ``converse`` says the call went through Bedrock Converse rather than an
    Anthropic-style route. An absent or unreadable version keeps the answer
    every current LiteLLM gives.
    """
    release = release_of(_installed_litellm_version())
    if release is None:
        return True
    first, end = _CONVERSE_READ_ONLY_FOLD_RELEASES if converse else _ANTHROPIC_STYLE_READ_ONLY_FOLD_RELEASES
    return not first <= release < end


_UNKNOWN = object()
_INVOKE_PROVIDER_UNKNOWN = object()

_BEDROCK_ROUTING_WARNED = False
_BEDROCK_ROUTING_WARNED_LOCK = threading.Lock()


def _bedrock_usage_family(model: str) -> Tuple[Any, Optional[BaseException]]:
    """Which usage conversion LiteLLM's own dispatch applies to a Bedrock model.

    Returns ``(family, error)``. ``family`` is ``"converse"`` or ``"anthropic"``,
    both of which count the cache inside ``prompt_tokens`` and differ in when
    LiteLLM started counting the write; ``_OPENAI_SHAPED`` for a route that
    counts the read inside it and whose write ``without_openai_cache_writes``
    has already removed; ``None`` for any other route or
    provider; ``_UNKNOWN`` when LiteLLM cannot route at all; or
    ``_INVOKE_PROVIDER_UNKNOWN`` for an invoke route whose provider it could not
    name. ``error`` is the exception LiteLLM raised for the last two, else
    ``None``. The answer is never cached, so a later call sees LiteLLM as it is
    then.
    """
    try:
        from litellm.llms.bedrock.common_utils import BedrockModelInfo

        route = BedrockModelInfo.get_bedrock_route(model)
    except Exception as error:
        return _UNKNOWN, error
    if route in _BEDROCK_CONVERSE_ROUTES:
        return "converse", None
    if route in _BEDROCK_OPENAI_SHAPED_ROUTES:
        return _OPENAI_SHAPED, None
    if route != "invoke":
        return None, None
    try:
        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        provider = BaseAWSLLM.get_bedrock_invoke_provider(model)
    except Exception as error:
        return _INVOKE_PROVIDER_UNKNOWN, error
    if provider == "nova":
        return "converse", None
    if provider == "anthropic":
        return "anthropic", None
    return None, None


def _warn_bedrock_routing_unavailable_once(error: BaseException) -> None:
    global _BEDROCK_ROUTING_WARNED
    with _BEDROCK_ROUTING_WARNED_LOCK:
        should_log = not _BEDROCK_ROUTING_WARNED
        _BEDROCK_ROUTING_WARNED = True
    if should_log:
        logger.warning(
            "LiteLLM Bedrock routing unavailable (%s); non-Claude Bedrock rows are "
            "reported with cache tokens inside the input count",
            type(error).__name__,
        )


def _bedrock_usage_folds_cache(model: str) -> bool:
    family, error = _bedrock_usage_family(model)
    if family is _UNKNOWN or family is _INVOKE_PROVIDER_UNKNOWN:
        _warn_bedrock_routing_unavailable_once(error)
        return False
    return family is not None


def routes_via_bedrock_converse(*sources) -> bool:
    """Whether the cache write window of this call is Bedrock Converse's.

    Read from the same sources, in the same order, as ``prompt_tokens_fold_cache``,
    and decided by LiteLLM's own Bedrock routing for the deployment's model: Nova
    on invoke is built by LiteLLM's Converse conversion, so it counts as Converse.
    When LiteLLM cannot route, Converse is assumed unless the model names invoke.
    """
    if _upstream_provider(sources) != "bedrock":
        return False
    model = str(_first_named_model(sources) or "")
    family, _ = _bedrock_usage_family(model)
    if family is _UNKNOWN:
        return "invoke/" not in model
    return family == "converse"


def cache_creation_inside_litellm_prompt(cache_creation_tokens: int, *sources) -> int:
    """The part of a cache write still inside a LiteLLM prompt count that has
    been through ``without_openai_cache_writes``.

    What ``billable_input_tokens`` may take out of a folded LiteLLM prompt
    count; the write itself is still reported in full beside it. ``sources``
    are the ones handed to ``prompt_tokens_fold_cache`` for the same call.

    Callers apply ``without_openai_cache_writes`` to ``prompt_tokens`` first.
    On Bedrock's OpenAI-compatible routes (``_BEDROCK_OPENAI_SHAPED_ROUTES``)
    that step has already removed the write, so the answer there is 0.
    """
    if _write_left_the_prompt_as_an_openai_write(sources):
        return 0
    if litellm_folds_cache_write(converse=routes_via_bedrock_converse(*sources)):
        return cache_creation_tokens
    return 0


def _write_left_the_prompt_as_an_openai_write(sources) -> bool:
    if _upstream_provider(sources) != "bedrock":
        return False
    model = _first_named_model(sources)
    if not model or names_claude_model(model):
        return False
    family, _ = _bedrock_usage_family(str(model))
    return family == _OPENAI_SHAPED


def total_priced_tokens(
    input_tokens: int, output_tokens: int, cache_read_tokens: int, cache_creation_tokens: int
) -> int:
    """Every token the platform prices for one call, summed.

    The cache counts are outside ``input_token_count`` once the split above has
    been applied, so a total derived as input + output alone would stop
    matching the total Claude Code's own telemetry reports for the same call --
    the record a gateway row has to agree with.
    """
    return input_tokens + output_tokens + cache_read_tokens + cache_creation_tokens


def finite_integer(
    number: Any,  # Any: callers hold a numbers.Number, which declares no __int__, so SupportsInt refuses it
    name: str = "token count",
) -> Optional[int]:
    """``int(number)``, or None for NaN and infinity, which no integer can hold.

    The first such ``name`` in a process is warned about, without the reply's content.
    """
    try:
        return int(number)
    except (ValueError, OverflowError):
        _warn_once("Usage record", name, _COUNT_NOT_FINITE)
        return None


def _optional_token_count(source: Any, name: str) -> Optional[int]:
    """Read an integral token count, or None when it is absent or unusable.

    Unlike `get_usage_field`, a missing field is reported as None rather than
    coerced to 0, so callers can tell "the provider reported zero" apart from
    "the provider reported nothing". Non-numeric values (including the
    attributes that attribute-style test doubles auto-create on access) count
    as nothing rather than being forwarded into a metering payload, and so do
    NaN and infinity.
    """
    value = _get(source, name)
    if isinstance(value, bool) or not isinstance(value, Number):
        return None
    return finite_integer(value, name)


_SPLIT_PARAMETERS = (
    ("ephemeral_5m_input_tokens", "cache_creation5m_token_count"),
    ("ephemeral_1h_input_tokens", "cache_creation1h_token_count"),
)
_CONVERSE_TTL_PARAMETERS = {
    "5m": "cache_creation5m_token_count",
    "1h": "cache_creation1h_token_count",
}
_TWELVE_HOUR_PARAMETER = "cache_creation12h_token_count"
_OPENAI_TWELVE_HOUR_COUNTS = (
    ("input_tokens_details", "cache_write_tokens_details", "ttl_12h_tokens"),
    (
        "prompt_tokens_details",
        "cache_creation_token_details",
        "ephemeral_12h_input_tokens",
    ),
)


def _reported_split(split: Any) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for provider_name, parameter in _SPLIT_PARAMETERS:
        tokens = _optional_token_count(split, provider_name)
        if tokens is not None:
            counts[parameter] = tokens
    return counts


def _converse_split(usage: Any) -> Dict[str, int]:
    """Bedrock Converse's ``cacheDetails`` list, kept only when it is the whole write.

    The same rule as LiteLLM's own Converse parser (``_parse_cache_details``):
    a list that leaves part of ``cacheWriteInputTokens`` unaccounted for, or
    names a TTL Revenium has no price for, would understate the write.
    """
    details = _get(usage, "cacheDetails")
    if not isinstance(details, list) or not details:
        return {}
    counts = dict.fromkeys(_CONVERSE_TTL_PARAMETERS.values(), 0)
    for detail in details:
        parameter = _CONVERSE_TTL_PARAMETERS.get(_get(detail, "ttl"))
        tokens = _optional_token_count(detail, "inputTokens")
        if parameter is None or tokens is None:
            return {}
        counts[parameter] += tokens
    if sum(counts.values()) != _optional_token_count(usage, "cacheWriteInputTokens"):
        return {}
    return counts


def _reported_twelve_hour_count(usage: Any) -> Optional[float]:
    for details_name, split_name, count_name in _OPENAI_TWELVE_HOUR_COUNTS:
        tokens = _get(_get(_get(usage, details_name), split_name), count_name)
        if isinstance(tokens, (int, float)) and not isinstance(tokens, bool):
            return tokens
    return None


def _openai_twelve_hour_split(usage: Any) -> Dict[str, int]:
    """The 12-hour share of an OpenAI write, kept only when it fits inside the write.

    OpenAI's Responses usage names it ``ttl_12h_tokens``; LiteLLM's chat usage
    for a call it served through the Responses API names it
    ``ephemeral_12h_input_tokens``. The first of the two that holds a count is
    the one checked. Only the 12-hour count has a bucket: the 30-minute count
    stays in the write's unattributed remainder, which the platform prices at
    the five-minute column, where it keeps OpenAI's 30-minute write price. So
    the share need not add up to the write, but it must be a whole number within
    the aggregate ``openai_cache_write_tokens`` reads from the same usage. A
    share with no write to belong to, a negative one, one that is not a whole
    number or one larger than the write is dropped and the aggregate is sent
    alone, as ``_converse_split`` does: the platform rejects a negative or
    oversized bucket and bills the write flat, or at nothing for a model priced
    at the input rate. Anthropic-shaped usage reports no OpenAI write (see
    ``openai_cache_write_tokens``), so it never yields this bucket.
    """
    tokens = _reported_twelve_hour_count(usage)
    written = openai_cache_write_tokens(usage)
    if (
        not written
        or tokens is None
        or not 0 <= tokens <= written
        or tokens != int(tokens)
    ):
        return {}
    return {_TWELVE_HOUR_PARAMETER: int(tokens)}


def extract_cache_creation_ttl_counts(usage: Any) -> Dict[str, int]:
    """Extract the per-TTL cache-creation breakdown as metering parameters.

    Five usage shapes carry the split, and this reads whichever is present:

    - Anthropic, natively and on Bedrock InvokeModel: ``usage.cache_creation``
      (``ephemeral_5m_input_tokens`` / ``ephemeral_1h_input_tokens``).
    - LiteLLM's conversion of an Anthropic response: the same two keys under
      ``usage.prompt_tokens_details.cache_creation_token_details``.
    - Bedrock Converse: ``usage.cacheDetails``, one ``{ttl, inputTokens}``
      entry per TTL.
    - OpenAI Responses: ``usage.input_tokens_details.cache_write_tokens_details``
      (``ttl_12h_tokens`` / ``ttl_30m_tokens``), of which only the 12-hour
      share becomes a bucket.
    - LiteLLM's chat usage for a call it served through OpenAI's Responses API:
      ``ephemeral_12h_input_tokens`` / ``ephemeral_30m_input_tokens`` under
      ``usage.prompt_tokens_details.cache_creation_token_details``, read the
      same way.

    The split is absent on older responses and whenever the extended cache-TTL
    beta is not in play, so it is read defensively.

    Returns metering parameter names mapped to the counts the provider
    actually reported, ready to be merged into a metering payload. A bucket the
    provider did not report is left out entirely instead of being sent as a
    zero: the aggregate ``cache_creation_token_count`` stays authoritative and
    the backend prices the flat fallback from it when no split is present,
    whereas an explicit zero would assert a split that never happened. A
    split that does not fit the aggregate write the same usage reports is
    dropped as a whole and the aggregate is sent alone: a Converse list that
    does not add up to the write or names a TTL Revenium has no price for, and
    an OpenAI 12-hour share that is negative, not a whole number, larger than
    the write, or reported with no write (a reported 0 included). Any other bucket the
    provider reports as 0 is forwarded as 0.
    """
    return (
        _reported_split(_get(usage, "cache_creation"))
        or _reported_split(_get(_get(usage, "prompt_tokens_details"), "cache_creation_token_details"))
        or _converse_split(usage)
        or _openai_twelve_hour_split(usage)
    )


def extract_thinking_token_count(usage: Any) -> Dict[str, int]:
    """The thinking tokens an Anthropic usage reports, as a metering parameter, or empty when it reports none."""
    tokens = _optional_token_count(_get(usage, "output_tokens_details"), "thinking_tokens")
    return {} if tokens is None else {"reasoning_token_count": tokens}
