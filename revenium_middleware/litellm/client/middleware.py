import wrapt
import inspect
import litellm
import logging
import datetime
import sys
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from types import MappingProxyType, SimpleNamespace
from typing import Any, Dict, NamedTuple, Optional
from revenium_middleware import client, get_client, run_async_in_thread, shutdown_event
from revenium_middleware._core.call_ownership import (
    LITELLM, claim_call_for_transport, owned_by_outer_wrapper, peek_callback_metadata, take_callback_metadata
)
from revenium_middleware._core.context import (
    merge_metadata, next_idempotency_key, overlay_metadata, replaced_injected_metadata_scope, snapshot_metadata,
)
from revenium_middleware._core.langchain_settings import langchain_usage_metadata
from revenium_middleware._core.enforcement import (
    check_enforcement, checked_by_outer_wrapper, is_bypass_enabled, is_circuit_breaker_enabled
)
from revenium_middleware._core.subscriber import extract_subscriber_from_metadata, without_subscriber
from revenium_middleware._core.fields import extract_org_and_product, extract_common_metadata, extract_agentic_job_fields, extract_effort_field, extract_prompt_context_fields, extract_skill_fields, merge_extra_body
from revenium_middleware._core.cache_tokens import (
    FOUNDRY_UPSTREAM,
    billable_input_tokens,
    cache_creation_inside_litellm_prompt,
    cache_read_the_sdk_takes_out,
    extract_cache_creation_ttl_counts,
    extract_cache_tokens,
    names_claude_model,
    prompt_tokens_fold_cache,
    serving_provider,
    total_beside_a_kept_read,
    without_openai_cache_writes,
)
from revenium_middleware._core.config import Config, is_capture_prompts_enabled, is_selective_metering_enabled
from revenium_middleware._core.perplexity_cost import (  # noqa: F401  constants re-exported
    OPENAI_COMPATIBLE_UPSTREAMS,
    PERPLEXITY_UPSTREAM,
    carries_perplexity_reported_cost,
    litellm_bills_streams_itself,
    litellm_reported_cost_fields,
    reported_cost_fields,
)
from revenium_middleware._core.usage_iterations import (
    IterationUsage,
    executor_cache_creation_ttl_counts,
    passes_billed_apart,
    submit_iteration_records,
)
from revenium_middleware._core.prompt_extraction import extract_prompt_data_if_enabled
from revenium_middleware._core.failed_calls import ERROR_STOP_REASON, exception_in_flight, failed_transaction_id
from revenium_middleware._core.image_record import image_idempotency_key
from revenium_middleware._core.context import is_inside_decorated_function
from revenium_middleware._core import submit_ai_event
from revenium_middleware._core.exceptions import RedirectedRecordDropped
from revenium_middleware._core.log_sanitize import sanitize_for_logging
from revenium_middleware._core.call_context import CallContext
from revenium_middleware._core.metering import current_client, recorded_under
from revenium_middleware._core.patch_registry import wrap_once
from revenium_middleware._core.selective_metering import reported_if_unmetered
from revenium_middleware._core.litellm_provider import (
    LITELLM_PROVIDER, invoicing_provider, litellm_routed_provider, metered_provider, model_host, model_host_field,
    perplexity_serves, routed_api_base,
)
from revenium_middleware.litellm.proxy._metering_owner import (
    a_guardrail_meters_request, client_wrapper_records_failure_of, guardrail_meters_request, guardrail_records_failure,
    guardrail_records_success, proxy_meters_request,
)
from revenium_middleware.litellm.proxy._health_check import is_litellm_health_check, note_health_check_skipped
from .._failed_calls import litellm_call_failure
from .._gemini_images import (
    counted_images, gemini_image_output, image_count, image_record, response_image_count, submit_image_record,
    without_image_tokens,
)
from . import _provider_stream_usage
from ._provider_stream_usage import ProviderStreamUsage
from .context import metadata_context
from .hooks import execute_metadata_hooks
from . import trace_fields

logger = logging.getLogger("revenium_middleware.extension")

COMPLETION_ENTRY_POINTS = ("completion", "text_completion", "completion_with_retries")
ASYNC_COMPLETION_ENTRY_POINTS = ("acompletion", "atext_completion", "acompletion_with_retries")
TEXT_COMPLETION_ENTRY_POINTS = frozenset({"text_completion", "atext_completion"})
EMBEDDING_ENTRY_POINTS = ("embedding",)
ASYNC_EMBEDDING_ENTRY_POINTS = ("aembedding",)
UNRECORDED_ENTRY_POINTS = (
    "image_generation", "aimage_generation", "image_edit", "aimage_edit",
    "video_generation", "avideo_generation", "search", "asearch",
)
OPENAI_INTEGRATION_MODULE = "revenium_middleware.openai"

PROXY_STRIP_STREAM_USAGE = "_litellm_strip_stream_usage"
FALLBACKS_ATTEMPTED_HEADER = "x-litellm-attempted-fallbacks"
CHAT_OPERATION = "CHAT"
EMBED_OPERATION = "EMBED"

_metered_call_in_progress: ContextVar[bool] = ContextVar("revenium_litellm_metered_call", default=False)
_stream_without_usage_warned = False


class _CallRoute(NamedTuple):
    """Where a call was sent: the LiteLLM provider, its label, the raw provider that invoices it, which only
    ``model_host_field`` turns into the wire ``model_host``, and whether its record sends the cost Perplexity
    reported instead of leaving the call to token pricing. ``answering_model`` is the model that decides the
    cache arithmetic on ``azure_ai`` when ``_hidden_params`` may name another: the one a fallback names, or
    the answer's own when it is not Claude."""
    upstream_provider: Any = None
    provider: Optional[str] = None
    invoicing_provider: Optional[str] = None
    perplexity_cost_applies: bool = False
    answering_model: Optional[str] = None


class _PreparedCall(NamedTuple):
    kwargs: Dict[str, Any]
    usage_metadata: Dict[str, Any]
    request_time_dt: datetime.datetime
    is_streaming: bool
    caller_requested_usage: bool
    model: Any = None
    metering_client: Any = None
    route: _CallRoute = _CallRoute()


def _selectively_unmetered(metered_by_proxy, kwargs):
    skipped = is_selective_metering_enabled() and not is_inside_decorated_function()
    if skipped and not metered_by_proxy(kwargs):
        reported_if_unmetered(True)
    return skipped


def _take_explicit_metadata(kwargs):
    """Pop the Revenium-only ``usage_metadata`` keyword, which LiteLLM would forward to the provider."""
    explicit_metadata = kwargs.pop("usage_metadata", None)
    return explicit_metadata if isinstance(explicit_metadata, Mapping) else {}


def _merged_usage_metadata(explicit_metadata, callback_metadata=None):
    call_metadata = overlay_metadata(metadata_context.get(), explicit_metadata)
    usage_metadata = merge_metadata(overlay_metadata(callback_metadata, call_metadata))
    try:
        usage_metadata = snapshot_metadata(execute_metadata_hooks(usage_metadata))
    except Exception as e:
        logger.error(f"Error executing metadata hooks: {e}. Continuing with unmodified metadata.")
    logger.debug("Usage metadata (merged from context and kwargs, after hooks): %s", sanitize_for_logging(usage_metadata))
    return usage_metadata


def _pinned_subscriber(kwargs):
    """The key owner's subscriber block on a proxied call the operator pinned to it, else None."""
    if not _proxied(kwargs):
        return None
    from revenium_middleware.litellm.proxy.middleware import pinned_subscriber

    return pinned_subscriber(kwargs)


def _with_pinned_subscriber(usage_metadata, kwargs):
    subscriber = _pinned_subscriber(kwargs)
    return usage_metadata if subscriber is None else {**usage_metadata, "subscriber": subscriber}


def _embedding_metadata(call):
    """The attribution of an embedding's row: no subscriber when a guardrail's own row names the pinned key owner."""
    if _pinned_subscriber(call.kwargs) is None or not a_guardrail_meters_request(call.kwargs):
        return call.usage_metadata
    return without_subscriber(call.usage_metadata)


def _with_forced_usage_reporting(kwargs):
    """Return a copy of ``kwargs`` asking LiteLLM to end the stream with a
    usage chunk, plus whether the caller had asked for that chunk themselves.

    LiteLLM exempts ``stream_options`` from provider param validation, so it
    forwards the option to OpenAI-compatible servers instead of dropping it. The
    option is also what makes LiteLLM's own stream wrapper append the usage
    chunk, built from the provider's counts or, without them, from LiteLLM's
    estimate. A server that refuses the option is served by the caller passing
    ``additional_drop_params=["stream_options"]``, which removes it from the
    request and leaves the usage chunk in place. On ``text_completion`` that
    holds from litellm 1.55.4; older releases still send the option.
    """
    caller_options = kwargs.get("stream_options")
    if not isinstance(caller_options, Mapping):
        caller_options = {}
    forced = dict(kwargs)
    forced["stream_options"] = {**caller_options, "include_usage": True}
    return forced, caller_options.get("include_usage") is True


def _with_proxy_usage_read_here(call):
    """A text-completion stream this wrapper meters, unmarked so its usage chunk reaches the meter.

    The LiteLLM proxy marks a usage request it added for the caller to be
    stripped before the caller. From LiteLLM 1.109 a text-completion stream
    drops that chunk itself, before this wrapper reads the counts, so the mark
    is cleared and the chunk is hidden here instead. A chat stream keeps the
    mark: LiteLLM leaves its usage chunk to the proxy, whose stream hooks see
    it before the proxy strips it.
    """
    if call.kwargs.get(PROXY_STRIP_STREAM_USAGE) is not True:
        return call
    return call._replace(kwargs={**call.kwargs, PROXY_STRIP_STREAM_USAGE: False}, caller_requested_usage=False)


def _prepare_call(args, kwargs, callback_metadata=None, model=None):
    explicit_metadata = _take_explicit_metadata(kwargs)
    usage_metadata = _with_pinned_subscriber(_merged_usage_metadata(explicit_metadata, callback_metadata), kwargs)
    route = _call_route(model, kwargs)
    if _checks_caps_here(kwargs):
        check_enforcement(_caps_identity(usage_metadata, explicit_metadata), model=_cap_check_model(model, kwargs),
                          provider=route.provider)
    request_time_dt = datetime.datetime.now(datetime.timezone.utc)
    logger.debug(
        "Calling LiteLLM with args: %s, kwargs: %s",
        sanitize_for_logging(args),
        sanitize_for_logging(kwargs),
    )
    is_streaming = bool(kwargs.get("stream", False))
    caller_requested_usage = True
    if is_streaming:
        kwargs, caller_requested_usage = _with_forced_usage_reporting(kwargs)
    return _PreparedCall(kwargs, usage_metadata, request_time_dt, is_streaming, caller_requested_usage, model,
                         current_client(), route)


def _checks_caps_here(kwargs):
    """Whether this wrapper runs the spending-cap check for the call: the
    circuit breaker is on and the call is not one the LiteLLM proxy is
    serving, whose cap check belongs to the proxy guardrail."""
    if not is_circuit_breaker_enabled() or is_bypass_enabled():
        return False
    return not isinstance(kwargs.get("proxy_server_request"), Mapping)


def _caps_identity(usage_metadata, explicit_metadata):
    """The identity the cap check sees. With no ``usage_metadata`` keyword, a
    caller named in LangChain's per-call settings stands in for it, as in the
    OpenAI wrapper, which stands aside for a LiteLLM call made through it."""
    if explicit_metadata:
        return usage_metadata
    return overlay_metadata(usage_metadata, langchain_usage_metadata())


def _check_unmetered_call(wrapped, args, kwargs):
    """Drop the caller's Revenium metadata from a call selective metering
    leaves unmetered and run the spending-cap check on it. No record is sent,
    so the LangChain caller's attribution is read without being taken."""
    explicit_metadata = _take_explicit_metadata(kwargs)
    if not _checks_caps_here(kwargs):
        return
    usage_metadata = _merged_usage_metadata(explicit_metadata, peek_callback_metadata(LITELLM))
    model = _requested_model(wrapped, args, kwargs)
    check_enforcement(_caps_identity(usage_metadata, explicit_metadata), model=_cap_check_model(model, kwargs),
                      provider=_call_route(model, kwargs).provider)


def _call_unmetered(wrapped, args, kwargs):
    _check_unmetered_call(wrapped, args, kwargs)
    return _call_owning_metering(wrapped, args, kwargs)


async def _await_unmetered(wrapped, args, kwargs):
    _check_unmetered_call(wrapped, args, kwargs)
    return await _await_owning_metering(wrapped, args, kwargs)


def _call_health_check(wrapped, args, kwargs):
    _take_explicit_metadata(kwargs)
    note_health_check_skipped("client")
    return _call_owning_metering(wrapped, args, kwargs)


async def _await_health_check(wrapped, args, kwargs):
    _take_explicit_metadata(kwargs)
    note_health_check_skipped("client")
    return await _await_owning_metering(wrapped, args, kwargs)


def _inner_check_scope(kwargs):
    return checked_by_outer_wrapper() if _checks_caps_here(kwargs) else nullcontext()


def _call_owning_metering(wrapped, args, kwargs):
    token = _metered_call_in_progress.set(True)
    try:
        with owned_by_outer_wrapper(), _inner_check_scope(kwargs):
            return wrapped(*args, **kwargs)
    finally:
        _metered_call_in_progress.reset(token)


async def _await_owning_metering(wrapped, args, kwargs):
    token = _metered_call_in_progress.set(True)
    try:
        with owned_by_outer_wrapper(), _inner_check_scope(kwargs):
            return await wrapped(*args, **kwargs)
    finally:
        _metered_call_in_progress.reset(token)


def _prepare_completion(wrapped, args, kwargs):
    """A completion is the call a LangChain model makes, so it carries the
    attached callback's attribution."""
    call = _prepare_call(args, kwargs, take_callback_metadata(LITELLM), _requested_model(wrapped, args, kwargs))
    if call.is_streaming and getattr(wrapped, "__name__", None) in TEXT_COMPLETION_ENTRY_POINTS:
        return _with_proxy_usage_read_here(call)
    return call


def _requested_model(wrapped, args, kwargs):
    """The ``model`` argument, wherever the entry point takes it: first for
    ``completion``, second for ``text_completion``, keyword-only for the rest.

    A keyword wins before binding, because an entry point taking ``**kwargs``
    binds ``model`` inside that dictionary rather than under its own name."""
    if "model" in kwargs:
        return kwargs["model"]
    try:
        return inspect.signature(wrapped).bind_partial(*args, **kwargs).arguments.get("model")
    except (TypeError, ValueError):
        return None


def _cap_check_model(model, kwargs):
    """The model as LiteLLM routes it: a bare name chosen by ``custom_llm_provider``
    takes that vendor's prefix, so the cap check sees which vendor serves it."""
    vendor = kwargs.get("custom_llm_provider")
    if not (isinstance(vendor, str) and vendor and isinstance(model, str)):
        return model
    if model.lower().startswith(f"{vendor.lower()}/"):
        return model
    return f"{vendor}/{model}"


def _route_for(upstream_provider, served_by_perplexity, model, proxied=False):
    """The one rule that turns where a call went into the label it is checked
    against caps under and recorded under, and the host that invoices it.

    A call the LiteLLM proxy serves takes the label and host the gateway's
    guardrail checks and records it under, the provider LiteLLM routed it to,
    so an OpenAI-compatible deployment at Perplexity's host stays ``OPENAI``;
    whether Perplexity's reported cost is sent is decided apart from the label.
    """
    host = upstream_provider if proxied else invoicing_provider(upstream_provider, served_by_perplexity)
    return _CallRoute(upstream_provider, metered_provider(host, model), host,
                      perplexity_cost_applies=served_by_perplexity and not proxied)


def _proxied(kwargs):
    return isinstance(kwargs.get("proxy_server_request"), Mapping)


def _labelled(route, model):
    """``route`` with any label or host it lacks filled in from ``model`` and the provider it went to."""
    host = route.invoicing_provider or route.upstream_provider
    return route._replace(provider=route.provider or metered_provider(host, model), invoicing_provider=host)


def _loose_route(upstream_provider, served_by_perplexity):
    """The route the loose ``upstream_provider`` and ``served_by_perplexity`` keywords describe, or None when
    they describe none."""
    if upstream_provider is None and not served_by_perplexity:
        return None
    return _CallRoute(upstream_provider, invoicing_provider=invoicing_provider(upstream_provider, served_by_perplexity),
                      perplexity_cost_applies=bool(served_by_perplexity))


def _the_one_route(route, other_route):
    """The single route a caller gave. Given two, one would be dropped unseen, so that is refused."""
    if route is not None and other_route is not None:
        raise TypeError("A LiteLLM record takes one route; got two")
    if route is not None:
        return route
    return other_route if other_route is not None else _CallRoute()


def _call_route(model, kwargs):
    """The routing facts one call is checked against caps under, and recorded under unless a fallback
    answered it (``_served_route``): the metered and the selectively-unmetered paths both read this, so
    they can never check the same call under two labels.

    Whether Perplexity served a call the LiteLLM proxy serves is known only once LiteLLM has resolved the
    address it calls, so ``_served_route`` settles it after the call; the label does not depend on it.
    """
    upstream_provider = _provider_litellm_routes_to(model, kwargs)
    if _proxied(kwargs):
        return _route_for(upstream_provider, False, model, proxied=True)
    return _route_for(upstream_provider, _served_by_perplexity(kwargs, upstream_provider), model)


def _provider_litellm_routes_to(model, kwargs):
    """The LiteLLM provider a call to ``model`` is routed to, resolved from the request as LiteLLM resolves it.

    Read from the request because a non-streamed response does not carry it:
    ``_hidden_params["custom_llm_provider"]`` is set on stream chunks only.
    None when it cannot be resolved; the response's own hidden params then
    decide the cache arithmetic alone.
    """
    if not model:
        return None
    try:
        return litellm_routed_provider(kwargs, model)
    except Exception as e:  # noqa: BLE001 - metering must never break the caller
        logger.debug("Could not resolve the LiteLLM provider for this call: %s", e)
        return None


def _served_by_perplexity(kwargs, upstream_provider):
    """Whether Perplexity answered a call client mode made with ``kwargs``, which decides whether its reported
    cost is sent: client mode's host rule, ``perplexity_serves``."""
    return perplexity_serves(upstream_provider, routed_api_base(kwargs))


def _proxied_row_carries_perplexitys_cost(kwargs, answer):
    """Whether the row for a call the LiteLLM proxy served carries Perplexity's reported cost. Asked after the
    call, of ``answer`` and of the logging object the proxy handed down, with the guardrail's own question,
    ``carries_perplexity_reported_cost``, so the charge does not change with which meter writes the gateway's
    row. The request alone cannot answer it: a deployment with no address of its own names Perplexity's host
    only once LiteLLM has resolved it, and only LiteLLM knows whether its response cache answered."""
    logging_obj = kwargs.get("litellm_logging_obj")
    logged_call_details = getattr(logging_obj, "model_call_details", None)
    return carries_perplexity_reported_cost(answer, None, logged_call_details, logging_obj)


def _fallbacks_attempted(sources):
    """How many fallbacks LiteLLM moved through before one answered, read from the header it stamps on the
    response; 0 when the requested model answered."""
    for source in sources:
        attempted = _field(_field(_field(source, "_hidden_params"), "additional_headers"), FALLBACKS_ATTEMPTED_HEADER)
        if isinstance(attempted, int) and not isinstance(attempted, bool) and attempted > 0:
            return attempted
    return 0


def _made_by_litellms_router(kwargs):
    """Whether LiteLLM's Router made this call, as one attempt of its own fallback walk: it stamps the walk's
    count on the answer it hands back, which names no entry of the request's or LiteLLM's global fallback list.
    The Router marks its calls with their model group, the test LiteLLM's ``completion`` applies itself."""
    return any(isinstance(kwargs.get(key), Mapping) and "model_group" in kwargs[key]
               for key in ("metadata", "litellm_metadata"))


def _fallback_that_answered(kwargs, attempted):
    """The ``attempted``-th entry of the fallback list LiteLLM walked: the request's own, else its global one."""
    fallbacks = kwargs.get("fallbacks") or litellm.model_fallbacks
    if isinstance(fallbacks, (list, tuple)) and attempted <= len(fallbacks):
        return fallbacks[attempted - 1]
    return None


def _served_route(call, *sources):
    """The route of what answered ``call``, with whether Perplexity's reported cost applies settled for a call
    the LiteLLM proxy served (``_proxied_row_carries_perplexitys_cost``). ``sources`` end with the answer itself."""
    route = _route_of_what_answered(call, sources)
    answered = _field(sources[-1], "model")
    if route.upstream_provider == FOUNDRY_UPSTREAM and answered and not names_claude_model(answered):
        route = route._replace(answering_model=answered)
    if _proxied(call.kwargs):
        return route._replace(perplexity_cost_applies=_proxied_row_carries_perplexitys_cost(call.kwargs, sources[-1]))
    return route


def _route_of_what_answered(call, sources):
    """The route of what answered ``call``: its own, unless LiteLLM answered it from one of its fallbacks.

    A fallback's provider is the one LiteLLM names on the response. Its
    address is the fallback's own, else the request's when the fallback stays
    on the request's host: LiteLLM drops the request's address on a switch of
    provider, and the response does not carry the address it used.
    """
    attempted = _fallbacks_attempted(sources)
    if not attempted or _made_by_litellms_router(call.kwargs):
        return call.route
    fallback = _fallback_that_answered(call.kwargs, attempted)
    overrides = fallback if isinstance(fallback, Mapping) else {}
    fallback_model = fallback if isinstance(fallback, str) else overrides.get("model")
    model = fallback_model or _field(sources[-1], "model")
    provider = (serving_provider(*(_field(source, "_hidden_params") for source in sources))
                or _provider_litellm_routes_to(model, overrides))
    address = routed_api_base(overrides)
    if address is None and model_host(provider) == model_host(call.route.upstream_provider):
        address = routed_api_base(call.kwargs)
    route = _route_for(provider, perplexity_serves(provider, address), model, _proxied(call.kwargs))
    return route._replace(answering_model=fallback_model) if provider == FOUNDRY_UPSTREAM else route


def _captured_prompt_fields(request_kwargs, response=None, accumulated_content=None):
    """The prompt capture fields for a chat row, empty when capture is off.

    The same extraction the OpenAI integration records, since LiteLLM takes
    OpenAI-shaped messages and returns OpenAI-shaped responses.
    """
    system_prompt, input_messages, output_response, prompts_truncated = extract_prompt_data_if_enabled(
        request_kwargs, response=response, accumulated_content=accumulated_content
    )
    fields = {
        "system_prompt": system_prompt,
        "input_messages": input_messages,
        "output_response": output_response,
        "prompts_truncated": prompts_truncated,
    }
    return {name: value for name, value in fields.items() if value is not None}


def _iteration_request(request_kwargs):
    """The request fields a pass record reads: the advisor tool names the advisor's model.

    Never the whole LiteLLM call: its ``model`` is the routed name, such as
    ``anthropic/claude-...``, which no price matches.
    """
    tools = (request_kwargs or {}).get("tools")
    return {"tools": tools} if tools else None


def _submit_image_record(chat_payload, image_output, usage_metadata, main_key):
    """Send the image record that goes with ``chat_payload``; a failure is logged, never raised."""
    if current_client() is None or shutdown_event.is_set():
        return
    submit_image_record(submit_ai_event, chat_payload,
                        lambda: image_record(chat_payload, image_output, usage_metadata, "PYTHON"),
                        image_idempotency_key(main_key) if main_key else None)


def _meter_completion(response, call):
    metered_as_stream = call.is_streaming and _is_stream(response)
    if call.is_streaming and not metered_as_stream and guardrail_records_success(call.kwargs):
        return response
    if metered_as_stream:
        with recorded_under(call.metering_client):
            metered = handle_streaming_response(response, call.request_time_dt, call.usage_metadata,
                                                call.caller_requested_usage, request_kwargs=call.kwargs, call=call)
    else:
        metered = handle_response(response, call.request_time_dt, call.usage_metadata, False,
                                  captured_prompts=_captured_prompt_fields(call.kwargs, response=response),
                                  iteration_request=_iteration_request(call.kwargs),
                                  route=_served_route(call, response),
                                  generated_images=response_image_count(response, call.kwargs))
    if get_client() is not None:
        claim_call_for_transport(LITELLM, None if metered_as_stream else getattr(response, "id", None))
    return metered


def _failed_response(model):
    return SimpleNamespace(id=failed_transaction_id(), model=model,
                           usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0))


def _record_failure(failure, call, last_chunk=None, usage=None):
    """Send the ERROR record of a failed call, under the metering client
    current when the call started: from the chunks a broken-off stream
    delivered, or with zero usage when nothing arrived. A failure the proxy
    guardrail's failure hook records sends nothing here."""
    if failure is None or guardrail_records_failure(call.kwargs):
        return
    try:
        with recorded_under(call.metering_client):
            handle_response(last_chunk or _failed_response(call.model), call.request_time_dt, call.usage_metadata,
                            call.is_streaming, usage=usage, failure=failure, route=call.route,
                            reported_cost_applies=False)
    except Exception as e:
        logger.warning("Could not record a failed LiteLLM call: %s", e)


@contextmanager
def _recording_failure(call):
    """Record a call the provider refused, then let the caller's exception through unchanged."""
    outer = exception_in_flight()
    try:
        yield
    except Exception as error:
        _record_failure(litellm_call_failure(error, outer), call)
        raise


def _is_stream(response) -> bool:
    """Whether LiteLLM answered with a stream, tested by the iterator protocol the proxy itself tests."""
    return hasattr(response, "__anext__") or hasattr(response, "__next__")


def _stream_for_caller(stream, caller_requested_usage):
    if caller_requested_usage or not _is_stream(stream):
        return stream
    return _ObservedStream(stream, _ForcedUsageHider())


def _leave_to_guardrail(wrapped, args, kwargs):
    """Make a call the proxy guardrail or the deprecated callback meters, without metering it here.

    Both meter a stream from the response LiteLLM assembles, which holds the
    provider's token counts only if the stream ended with a usage chunk, and
    a proxy configured with ``always_include_stream_usage: false`` does not
    ask for one. So the stream still gets the usage request this wrapper adds
    to the streams it meters itself, hidden from the caller the same way.
    """
    with owned_by_outer_wrapper():
        if not kwargs.get("stream"):
            return wrapped(*args, **kwargs)
        forced_kwargs, caller_requested_usage = _with_forced_usage_reporting(kwargs)
        return _stream_for_caller(wrapped(*args, **forced_kwargs), caller_requested_usage)


async def _aleave_to_guardrail(wrapped, args, kwargs):
    with owned_by_outer_wrapper():
        if not kwargs.get("stream"):
            return await wrapped(*args, **kwargs)
        forced_kwargs, caller_requested_usage = _with_forced_usage_reporting(kwargs)
        return _stream_for_caller(await wrapped(*args, **forced_kwargs), caller_requested_usage)


def _leave_success_to_guardrail(wrapped, args, kwargs):
    """Leave a call's success to the guardrail that records it, and record here the failure it does not."""
    call = _prepare_completion(wrapped, args, kwargs)
    with _recording_failure(call):
        response = _call_owning_metering(wrapped, args, call.kwargs)
    return _recording_stream_failure(response, call)


async def _aleave_success_to_guardrail(wrapped, args, kwargs):
    call = _prepare_completion(wrapped, args, kwargs)
    with _recording_failure(call):
        response = await _await_owning_metering(wrapped, args, call.kwargs)
    return _recording_stream_failure(response, call)


def _recording_stream_failure(response, call):
    if not _is_stream(response):
        return response
    return _ObservedStream(response, _StreamFailureMeter(call.request_time_dt, call.usage_metadata,
                                                         call.caller_requested_usage, stream=response, call=call))


def _left_to_proxy(wrapped, args, kwargs):
    if client_wrapper_records_failure_of(kwargs):
        return _leave_success_to_guardrail(wrapped, args, kwargs)
    return _leave_to_guardrail(wrapped, args, kwargs)


def _aleft_to_proxy(wrapped, args, kwargs):
    if client_wrapper_records_failure_of(kwargs):
        return _aleave_success_to_guardrail(wrapped, args, kwargs)
    return _aleave_to_guardrail(wrapped, args, kwargs)


def completion_wrapper(wrapped, _, args, kwargs):
    if _metered_call_in_progress.get():
        return wrapped(*args, **kwargs)
    if is_litellm_health_check(kwargs):
        return _call_health_check(wrapped, args, kwargs)
    if _selectively_unmetered(proxy_meters_request, kwargs):
        return _call_unmetered(wrapped, args, kwargs)
    if proxy_meters_request(kwargs):
        return _left_to_proxy(wrapped, args, kwargs)
    call = _prepare_completion(wrapped, args, kwargs)
    with _recording_failure(call):
        response = _call_owning_metering(wrapped, args, call.kwargs)
    return _meter_completion(response, call)


def acompletion_wrapper(wrapped, _, args, kwargs):
    if _metered_call_in_progress.get():
        return wrapped(*args, **kwargs)
    if is_litellm_health_check(kwargs):
        return _await_health_check(wrapped, args, kwargs)
    if _selectively_unmetered(proxy_meters_request, kwargs):
        return _await_unmetered(wrapped, args, kwargs)
    if proxy_meters_request(kwargs):
        return _aleft_to_proxy(wrapped, args, kwargs)
    return _metered_acompletion(wrapped, args, kwargs)


async def _metered_acompletion(wrapped, args, kwargs):
    call = _prepare_completion(wrapped, args, kwargs)
    with _recording_failure(call):
        response = await _await_owning_metering(wrapped, args, call.kwargs)
    return _meter_completion(response, call)


def _proxied_request_attribution(kwargs):
    """The caller's attribution for an embedding a callback gateway is serving, else None.

    None on a gateway without the deprecated callback, whose embeddings rows stay
    as they were. None also when a second ``ReveniumGuardrail`` runs post-call on
    an embedding the registered owner left to this wrapper: that guardrail
    writes its own attributed row, so this wrapper's row stays unattributed.
    With no registered owner this wrapper is not reached for such a request,
    because it stands aside for the guardrail.
    """
    from revenium_middleware.litellm.proxy._metering_owner import a_guardrail_meters_request, callback_is_configured
    from revenium_middleware.litellm.proxy.middleware import request_attribution

    if not isinstance(kwargs.get("proxy_server_request"), Mapping):
        return None
    if not callback_is_configured() or a_guardrail_meters_request(kwargs):
        return None
    return request_attribution(kwargs)


def embedding_wrapper(wrapped, _, args, kwargs):
    if _metered_call_in_progress.get():
        return wrapped(*args, **kwargs)
    if is_litellm_health_check(kwargs):
        return _call_health_check(wrapped, args, kwargs)
    if _selectively_unmetered(guardrail_meters_request, kwargs):
        return _call_unmetered(wrapped, args, kwargs)
    if guardrail_meters_request(kwargs):
        return _leave_to_guardrail(wrapped, args, kwargs)
    call = _prepare_call(args, kwargs, _proxied_request_attribution(kwargs), _requested_model(wrapped, args, kwargs))
    response = _call_owning_metering(wrapped, args, call.kwargs)
    return handle_response(response, call.request_time_dt, _embedding_metadata(call), False, EMBED_OPERATION,
                           route=call.route, reported_cost_applies=False)


def aembedding_wrapper(wrapped, _, args, kwargs):
    if _metered_call_in_progress.get():
        return wrapped(*args, **kwargs)
    if is_litellm_health_check(kwargs):
        return _await_health_check(wrapped, args, kwargs)
    if _selectively_unmetered(guardrail_meters_request, kwargs):
        return _await_unmetered(wrapped, args, kwargs)
    if guardrail_meters_request(kwargs):
        return _aleave_to_guardrail(wrapped, args, kwargs)
    return _metered_aembedding(wrapped, args, kwargs)


async def _metered_aembedding(wrapped, args, kwargs):
    call = _prepare_call(args, kwargs, _proxied_request_attribution(kwargs), _requested_model(wrapped, args, kwargs))
    response = await _await_owning_metering(wrapped, args, call.kwargs)
    return handle_response(response, call.request_time_dt, _embedding_metadata(call), False, EMBED_OPERATION,
                           route=call.route, reported_cost_applies=False)


_WRAPPERS_BY_ENTRY_POINT = {
    **{name: completion_wrapper for name in COMPLETION_ENTRY_POINTS},
    **{name: acompletion_wrapper for name in ASYNC_COMPLETION_ENTRY_POINTS},
    **{name: embedding_wrapper for name in EMBEDDING_ENTRY_POINTS},
    **{name: aembedding_wrapper for name in ASYNC_EMBEDDING_ENTRY_POINTS},
}

for _entry_point, _wrapper in _WRAPPERS_BY_ENTRY_POINT.items():
    wrap_once(f"litellm.{_entry_point}", "litellm", _entry_point, _wrapper)


def unrecorded_call_wrapper(wrapped, _, args, kwargs):
    """Drop the Revenium-only ``usage_metadata`` keyword from a call the SDK does not record.

    LiteLLM forwards keywords it does not know inside the provider request.
    """
    kwargs.pop("usage_metadata", None)
    return wrapped(*args, **kwargs)


def _openai_integration_loaded():
    return OPENAI_INTEGRATION_MODULE in sys.modules


def _transcription_metadata(kwargs):
    """The attribution the OpenAI integration's audio record should carry for
    this transcription, or None when the call goes through untouched.

    LiteLLM sends an OpenAI-model transcription through the OpenAI SDK, whose
    audio wrapper reads the injected metadata in force. Nothing records the
    call without that integration, and a gateway call is attributed by the
    proxy guardrail, so neither runs the metadata hooks."""
    explicit_metadata = _take_explicit_metadata(kwargs)
    if not _openai_integration_loaded() or isinstance(kwargs.get("proxy_server_request"), Mapping):
        return None
    if not (explicit_metadata or metadata_context.get()):
        return None
    return _merged_usage_metadata(explicit_metadata)


def transcription_wrapper(wrapped, _, args, kwargs):
    usage_metadata = _transcription_metadata(kwargs)
    if usage_metadata is None:
        return wrapped(*args, **kwargs)
    with replaced_injected_metadata_scope(usage_metadata):
        return wrapped(*args, **kwargs)


async def atranscription_wrapper(wrapped, _, args, kwargs):
    usage_metadata = _transcription_metadata(kwargs)
    if usage_metadata is None:
        return await wrapped(*args, **kwargs)
    with replaced_injected_metadata_scope(usage_metadata):
        return await wrapped(*args, **kwargs)


_TRANSCRIPTION_WRAPPERS = {"transcription": transcription_wrapper, "atranscription": atranscription_wrapper}

# Older LiteLLM releases the package still supports lack some of these calls.
for _entry_point, _wrapper in [*((name, unrecorded_call_wrapper) for name in UNRECORDED_ENTRY_POINTS),
                               *_TRANSCRIPTION_WRAPPERS.items()]:
    if hasattr(litellm, _entry_point):
        wrap_once(f"litellm.{_entry_point}", "litellm", _entry_point, _wrapper)

_provider_stream_usage.install()


def _warn_stream_without_usage():
    global _stream_without_usage_warned
    if _stream_without_usage_warned:
        return
    _stream_without_usage_warned = True
    logger.warning(
        "A LiteLLM stream ended without reporting usage although stream_options.include_usage was "
        "requested, so the call was not metered. Further streams like it are skipped without this warning."
    )


DELTA_CONTENT_FIELDS = ("content", "tool_calls", "function_call", "reasoning_content", "thinking_blocks", "audio")


def _field(obj, name):
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _choice_carries_content(choice):
    if _field(choice, "finish_reason"):
        return True
    delta = _field(choice, "delta")
    return any(_field(delta, name) for name in DELTA_CONTENT_FIELDS)


def _carries_content(chunk):
    return any(_choice_carries_content(choice) for choice in (getattr(chunk, "choices", None) or ()))


def _usage_litellm_attached(chunk):
    """The usage LiteLLM attaches to the final chunk of a stream sent without
    stream_options, or None when it is absent or all zero."""
    hidden_params = getattr(chunk, "_hidden_params", None)
    usage = hidden_params.get("usage") if isinstance(hidden_params, Mapping) else None
    if getattr(usage, "prompt_tokens", 0) or getattr(usage, "completion_tokens", 0):
        return usage
    return None


_NO_HIDDEN_USAGE = object()
_NO_STREAMED_COST = object()
_SEND_NO_COST = MappingProxyType({})


def _cost_litellm_kept(chunk):
    """The cost on the usage LiteLLM keeps hidden on a stream chunk, untouched by
    its own pricing, or ``_NO_HIDDEN_USAGE`` when the chunk keeps no usage."""
    hidden_params = getattr(chunk, "_hidden_params", None)
    usage = hidden_params.get("usage") if isinstance(hidden_params, Mapping) else None
    return _NO_HIDDEN_USAGE if usage is None else _field(usage, "cost")


def _breakdown_cost_fields(cost):
    """Perplexity's charge keyed by metering field when ``cost`` is its breakdown, a mapping
    or object with a numeric ``total_cost``; ``_SEND_NO_COST`` for a bare number or any other shape."""
    total = _field(cost, "total_cost")
    is_number = isinstance(total, (int, float)) and not isinstance(total, bool)
    return reported_cost_fields(SimpleNamespace(cost=cost)) if is_number else _SEND_NO_COST


def _stream_pieces(stream):
    """LiteLLM's own list of the pieces of a stream, or an empty tuple when it keeps none.

    LiteLLM's async chat stream hands the caller no chunk that still holds
    Perplexity's breakdown: it keeps it only on this list. That is a LiteLLM
    internal, measured on LiteLLM 1.105.7 and 1.110.2. A LiteLLM that renames
    it, or keeps something else there, leaves the stream to its usage chunk.
    """
    try:
        pieces = getattr(stream, "chunks", None)
    except Exception:  # noqa: BLE001 - an unreadable LiteLLM internal means no figure, never a failed call
        return ()
    return pieces if isinstance(pieces, list) else ()


def _perplexity_cost_fields(response, reported_usage, is_streaming, streamed_cost_fields):
    """Perplexity's own charge, keyed by metering field; empty unless its total is positive.

    A stream's usage chunk carries LiteLLM's bill, so a stream sends what its
    meter kept: a breakdown, or ``_SEND_NO_COST`` when its hidden usage held
    no breakdown. Only a stream that showed no hidden usage and listed no
    breakdown (``_NO_STREAMED_COST``) reads the usage chunk, unless LiteLLM
    stamped its bill there.
    """
    if streamed_cost_fields is not _NO_STREAMED_COST:
        fields = streamed_cost_fields
    elif is_streaming:
        fields = litellm_reported_cost_fields(getattr(response, "_hidden_params", None), reported_usage)
    else:
        fields = reported_cost_fields(reported_usage)
    return fields if fields.get("total_cost", 0) > 0 else {}


def _belongs_to_caller(chunk, caller_requested_usage):
    if getattr(chunk, "usage", None) is None:
        return True
    # LiteLLM moves provider usage off content chunks and appends it as a
    # chunk of its own only when include_usage is set, so a usage-only chunk
    # exists because we asked for it unless the caller did too.
    return caller_requested_usage or _carries_content(chunk)


class _ForcedUsageHider:
    """Hides the usage chunk this wrapper requested from a stream the proxy guardrail meters."""

    def reading(self):
        return nullcontext()

    def observe(self, chunk):
        return _belongs_to_caller(chunk, False)

    def finish(self, completed, error=None):
        pass


def _reply_text(chunk):
    choices = getattr(chunk, "choices", None) or ()
    content = _field(_field(choices[0], "delta"), "content") if choices else None
    return content if isinstance(content, str) else ""


class _ReplyCollector:
    """Collects a streamed reply for prompt capture, keeping one character past the capture limit.

    The extra character is what tells the extraction the reply was cut, so
    the row is truncated and flagged exactly as an unbounded reply would be.
    """

    def __init__(self):
        self._parts = []
        self._room = Config.MAX_PROMPT_LENGTH + 1

    def add(self, text):
        if self._room > 0 and text:
            kept = text[:self._room]
            self._parts.append(kept)
            self._room -= len(kept)

    def take(self):
        """Return the collected reply and release it."""
        text = "".join(self._parts)
        self._parts = []
        return text


def _iterations_litellm_attached(chunk):
    """The ``usage.iterations`` LiteLLM keeps on a chunk's hidden usage; its usage chunk drops them before 1.114."""
    hidden_params = getattr(chunk, "_hidden_params", None)
    usage = hidden_params.get("usage") if isinstance(hidden_params, Mapping) else None
    iterations = _field(usage, "iterations")
    return iterations if isinstance(iterations, list) and iterations else None


def _provider_iterator(stream):
    """The provider iterator a LiteLLM stream wraps, or None once LiteLLM has released it.

    LiteLLM 1.108 releases it when the async stream ends, before
    ``StopAsyncIteration`` reaches the caller, so it must be taken while chunks arrive.
    """
    return getattr(stream, "completion_stream", None)


def _iterations_the_stream_accumulated(provider_iterator):
    """The ``iterations`` LiteLLM's Anthropic stream iterator gathered from ``message_delta``.

    Before 1.114 an async stream attaches them to no chunk, so this LiteLLM
    internal is the only place they survive. Only the routes that LiteLLM
    streams through its Anthropic handler keep it, and a LiteLLM version that
    renames it, or a meter that never saw the iterator, finds nothing.
    """
    cumulative = getattr(provider_iterator, "_cumulative_usage", None)
    iterations = cumulative.get("iterations") if isinstance(cumulative, Mapping) else None
    return iterations if isinstance(iterations, list) and iterations else None


class _StreamMeter:
    """Collects a LiteLLM stream's chunks and meters the call once.

    With ``call``, the record is filed under the route of what answered it
    (``_served_route``): the call's own, unless a fallback answered, though the
    cap check before the call judged the call's own. ``route`` serves only a
    stream with no call.
    """

    def __init__(self, request_time_dt, usage_metadata, caller_requested_usage, *, request_kwargs=None,
                 stream=None, call=None, route: Optional[_CallRoute] = None):
        self._call = call
        self._route = _the_one_route(call.route if call is not None else None, route)
        self._proxied = call is not None and _proxied(call.kwargs)
        # A fallback's provider shows only on its chunks, so a stream that may be a fallback's keeps any cost
        # Perplexity reports; the record sends it only when the route it is filed under says that cost applies.
        self._watches_perplexity_cost = not self._proxied and (
            self._route.perplexity_cost_applies or bool(_fallbacks_attempted((stream,))))
        self._stream = stream
        self._provider_iterator = _provider_iterator(stream)
        self._iterations = None
        self._request_time_dt = request_time_dt
        self._metering_client = current_client()
        self._call_context = CallContext()
        self._usage_metadata = usage_metadata
        self._caller_requested_usage = caller_requested_usage
        self._request_kwargs = request_kwargs
        self._reply = _ReplyCollector() if request_kwargs and is_capture_prompts_enabled() else None
        self._last_chunk = None
        self._usage_chunk = None
        self._provider_usage = ProviderStreamUsage()
        self._hidden_cost_fields = _NO_STREAMED_COST
        self._listed_cost_fields = _NO_STREAMED_COST
        self._pieces_read = 0
        self._image_counts = {}
        self._finished = False
        self._outer = exception_in_flight()

    def reading(self):
        """The scope in which the stream reads its next chunk from the provider."""
        return self._provider_usage.reading()

    def observe(self, chunk):
        """Record ``chunk`` and return whether it belongs to the caller."""
        self._last_chunk = chunk
        if getattr(chunk, "usage", None) is not None:
            self._usage_chunk = chunk
        if self._watches_perplexity_cost:
            self._keep_hidden_cost(chunk)
            self._keep_listed_cost()
        self._iterations = _iterations_litellm_attached(chunk) or self._iterations
        self._provider_iterator = _provider_iterator(self._stream) or self._provider_iterator
        if self._reply is not None:
            self._reply.add(_reply_text(chunk))
        self._add_images(chunk)
        return _belongs_to_caller(chunk, self._caller_requested_usage)

    def _keep_hidden_cost(self, chunk):
        """Keep the latest cost a chunk's hidden usage holds, captured as it arrives.

        Interim chunks carry Perplexity's zero skeleton and the charge comes on
        the last one, so a later ``None`` never replaces a figure already kept.
        """
        cost = _cost_litellm_kept(chunk)
        if cost is _NO_HIDDEN_USAGE:
            return
        if cost is not None or self._hidden_cost_fields is _NO_STREAMED_COST:
            self._hidden_cost_fields = _breakdown_cost_fields(cost)

    def _keep_listed_cost(self):
        """Keep the latest Perplexity breakdown on the pieces LiteLLM listed since the last chunk."""
        pieces = _stream_pieces(self._stream)
        start = self._pieces_read if self._pieces_read <= len(pieces) else 0
        self._pieces_read = len(pieces)
        try:
            for piece in pieces[start:]:
                fields = _breakdown_cost_fields(_field(getattr(piece, "usage", None), "cost"))
                if fields:
                    self._listed_cost_fields = fields
        except Exception:  # noqa: BLE001 - an unreadable LiteLLM internal means no figure, never a failed call
            logger.debug("Could not read LiteLLM's list of stream pieces", exc_info=True)

    def _streamed_cost_fields(self):
        # A stream the LiteLLM proxy serves is charged from what the gateway's guardrail and callback read, the
        # answer as LiteLLM finished it, so which meter writes the row never changes the charge. A LiteLLM that
        # bills streams itself keeps no Perplexity breakdown there, so the row stays token-priced, as theirs does.
        if self._proxied:
            return _SEND_NO_COST if litellm_bills_streams_itself() else _NO_STREAMED_COST
        if self._hidden_cost_fields is not _NO_STREAMED_COST:
            return self._hidden_cost_fields
        return self._listed_cost_fields

    def _add_images(self, chunk):
        for position, choice in enumerate(getattr(chunk, "choices", None) or ()):
            count = image_count(choice, "delta")
            if count:
                index = _field(choice, "index")
                key = index if isinstance(index, int) else position
                self._image_counts[key] = self._image_counts.get(key, 0) + count

    def _captured_prompts(self):
        if self._reply is None:
            return {}
        return _captured_prompt_fields(self._request_kwargs, accumulated_content=self._reply.take())

    def finish(self, completed, error=None):
        """Meter the call once. A stream left unfinished is metered from what
        arrived; one broken off by ``error`` is recorded as an error."""
        if self._finished:
            return
        self._finished = True
        self._call_context.run(self._meter, completed, error)

    def _usage_iterations(self):
        return self._iterations or _iterations_the_stream_accumulated(self._provider_iterator)

    def _usage(self):
        """The usage to record in place of the usage chunk's: the provider's when LiteLLM
        reported other counts, else what LiteLLM attached to a stream without a usage chunk."""
        attached = None if self._usage_chunk is not None else _usage_litellm_attached(self._last_chunk)
        litellm_usage = attached if attached is not None else getattr(self._usage_chunk, "usage", None)
        return self._provider_usage.replacing(litellm_usage) or attached

    def _answering_route(self, chunk):
        return self._route if self._call is None else _served_route(self._call, self._stream, chunk)

    def _meter(self, completed, error):
        failure = litellm_call_failure(error, self._outer) if error is not None and self._call is not None else None
        usage = self._usage()
        if failure is not None:
            chunk = self._usage_chunk or self._last_chunk
            _record_failure(failure, self._call._replace(route=self._answering_route(chunk)), chunk, usage)
            return
        if self._last_chunk is None:
            return
        if self._usage_chunk is None and usage is None and completed:
            _warn_stream_without_usage()
            return
        recorded_chunk = self._usage_chunk or self._last_chunk
        requested_model = (self._request_kwargs or {}).get("model")
        try:
            with recorded_under(self._metering_client):
                handle_response(recorded_chunk, self._request_time_dt,
                                self._usage_metadata, True, usage=usage, captured_prompts=self._captured_prompts(),
                                route=_labelled(self._answering_route(recorded_chunk),
                                                requested_model or getattr(recorded_chunk, "model", None)),
                                usage_iterations=self._usage_iterations(),
                                iteration_request=_iteration_request(self._request_kwargs),
                                reported_cost_applies=completed or self._usage_chunk is not None,
                                streamed_cost_fields=self._streamed_cost_fields(),
                                generated_images=counted_images(list(self._image_counts.values()),
                                                                self._request_kwargs))
        except Exception as e:
            logger.warning("Error metering interrupted/completed stream: %s", e)


class _StreamFailureMeter(_StreamMeter):
    """Records a stream broken off by an error, and leaves a stream that ends to the guardrail that meters it."""

    def _meter(self, completed, error):
        if error is not None:
            super()._meter(completed, error)


class _ObservedStream(wrapt.ObjectProxy):
    """A LiteLLM stream that shows each chunk to an observer and tells it when the stream ends.

    The observer decides which chunks reach the caller; a ``_StreamMeter``
    meters the call once the stream ends, is closed, or is abandoned.

    It proxies the stream LiteLLM returned, so ``isinstance(stream,
    CustomStreamWrapper)`` still holds for the Router and the Responses bridge.
    """

    def __init__(self, stream, meter):
        super().__init__(stream)
        self._self_meter = meter

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                with self._self_meter.reading():
                    chunk = next(self.__wrapped__)
            except StopIteration:
                self._self_meter.finish(completed=True)
                raise
            except Exception as error:
                self._self_meter.finish(completed=False, error=error)
                raise
            if self._self_meter.observe(chunk):
                return chunk

    def __aiter__(self):
        return self

    async def __anext__(self):
        while True:
            try:
                with self._self_meter.reading():
                    chunk = await self.__wrapped__.__anext__()
            except StopAsyncIteration:
                self._self_meter.finish(completed=True)
                raise
            except Exception as error:
                self._self_meter.finish(completed=False, error=error)
                raise
            if self._self_meter.observe(chunk):
                return chunk

    def close(self):
        self._self_meter.finish(completed=False)
        closer = getattr(self.__wrapped__, "close", None)
        if not callable(closer):
            return
        try:
            closer()
        except Exception as e:
            logger.debug("Error closing LiteLLM stream: %s", e)

    async def aclose(self):
        self._self_meter.finish(completed=False)
        closer = getattr(self.__wrapped__, "aclose", None)
        if not callable(closer):
            return
        try:
            await closer()
        except Exception as e:
            logger.debug("Error closing async LiteLLM stream: %s", e)

    def __del__(self):
        # An abandoned stream (break, then garbage collection) never reaches
        # StopIteration; finish() only schedules the metering thread.
        try:
            self._self_meter.finish(completed=False)
        except Exception:
            pass


def handle_streaming_response(stream, request_time_dt, usage_metadata, caller_requested_usage=True,
                              request_kwargs=None, upstream_provider=None, call=None, served_by_perplexity=False):
    """Wrap a LiteLLM stream so the call is metered once, from its usage chunk.

    With ``call``, a stream broken off by an exception is recorded as an error,
    and the record is filed under the route of what answered the call, a
    fallback's when one did (``_served_route``). Without one, it
    is filed under the route ``upstream_provider`` and ``served_by_perplexity``
    describe, labelled from the requested model, or the streamed model when the
    request is not given. Giving both raises TypeError."""
    return _ObservedStream(
        stream, _StreamMeter(request_time_dt, usage_metadata, caller_requested_usage, request_kwargs=request_kwargs,
                             stream=stream, call=call, route=_loose_route(upstream_provider, served_by_perplexity))
    )


class _MainRecordUsage(NamedTuple):
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    cache_creation_ttl_counts: Dict[str, int]
    billed_passes: Any = None


def _main_record_usage(reported_usage, usage_iterations=None):
    """The counts the main record carries, and the passes to send as records of their own.

    When the usage lists the passes, LiteLLM's totals hold every advisor and
    compaction pass, or from 1.115 all but the advisors that name their model.
    The passes they hold are taken back out, so each pass is priced once, at
    its own model, on its own record. Totals of a shape this cannot account for
    are sent as reported, with no pass records, so a pass is never billed twice.
    """
    cache_read_tokens, cache_creation_tokens = extract_cache_tokens(reported_usage)
    reported = _MainRecordUsage(
        getattr(reported_usage, 'prompt_tokens', 0) or 0,
        getattr(reported_usage, 'completion_tokens', 0) or 0,
        cache_read_tokens,
        cache_creation_tokens,
        extract_cache_creation_ttl_counts(reported_usage),
    )
    iterations = usage_iterations if usage_iterations is not None else getattr(reported_usage, 'iterations', None)
    passes, billed = passes_billed_apart(reported.prompt_tokens, reported.completion_tokens, iterations)
    if billed == IterationUsage():
        return reported._replace(billed_passes=passes)
    return _MainRecordUsage(
        max(reported.prompt_tokens - billed.gross_prompt_tokens, 0),
        max(reported.completion_tokens - billed.output_tokens, 0),
        max(reported.cache_read_tokens - billed.cache_read_tokens, 0),
        max(reported.cache_creation_tokens - billed.cache_creation_tokens, 0),
        executor_cache_creation_ttl_counts(iterations) or reported.cache_creation_ttl_counts,
        passes,
    )


def _submit_main_record(payload, idempotency_key):
    """Send the main record; a key is drawn only when passes are billed, so their keys derive from it.

    Every other call leaves the draw to submit_ai_event, as before.
    """
    if idempotency_key is None:
        return submit_ai_event("completion", payload)
    return submit_ai_event("completion", payload, idempotency_key=idempotency_key)


def handle_response(response, request_time_dt, usage_metadata, is_streaming, operation_type=CHAT_OPERATION,
                    usage=None, captured_prompts=None, upstream_provider=None, usage_iterations=None,
                    iteration_request=None, failure=None, served_by_perplexity=False,
                    generated_images=None, streamed_cost_fields=_NO_STREAMED_COST,
                    route: Optional[_CallRoute] = None, reported_cost_applies=True):
    """
    Process a complete response (either streaming or non-streaming) and send metering data.
    Returns the original response.

    ``captured_prompts`` holds the prompt capture fields for the row, which
    only a chat call with capture on has. ``route`` carries the LiteLLM
    provider the request was routed to, which decides, ahead of the response's
    own hidden params, whether ``prompt_tokens`` holds the cache tokens too;
    the label the record is filed under, which differs from the one the call's
    spending-cap check used when a fallback answered; and the host that
    invoices the call. A caller with no route passes
    the loose ``upstream_provider`` and ``served_by_perplexity``, which build
    one; giving them beside a route raises TypeError. Any label or host
    missing is worked out from the response's model. The record leaves ``model_host`` out when
    that host is None.
    ``usage_iterations``, when given, is read instead of ``usage.iterations``,
    which a stream's usage chunk drops before LiteLLM 1.114; ``iteration_request`` is what the pass records
    read the advisor's model from. ``failure`` marks the record of a failed
    call: stop reason ERROR, with its error reason and its own key.
    A call Perplexity served sends the cost Perplexity reported, whose total
    holds its request and search fees, instead of leaving it to token pricing,
    unless ``reported_cost_applies`` is False: a failed call, an embedding or a
    stream cut off before its usage chunk has no such cost, and keeps the
    route's label.
    ``streamed_cost_fields`` is the breakdown a stream's meter kept from Perplexity's answer.
    ``generated_images`` is the image count of a successful answer: a Gemini
    answer with images and their output tokens then sends a chat record with
    the text tokens only, plus an image record priced per image.
    """
    given_route = _the_one_route(route, _loose_route(upstream_provider, served_by_perplexity))
    if current_client() is None:
        return response  # metering disabled (no API key configured)
    route = _labelled(given_route, getattr(response, "model", None))
    sends_reported_cost = route.perplexity_cost_applies and reported_cost_applies

    response_time_dt = datetime.datetime.now(datetime.timezone.utc)
    response_time = response_time_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    request_duration = (response_time_dt - request_time_dt).total_seconds() * 1000
    request_time = request_time_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    response_id = getattr(response, 'id', None) or f"litellm_client-{response_time_dt.timestamp()}"

    async def metering_call():
        # Extract token counts from LiteLLM response
        reported_usage = usage if usage is not None else getattr(response, 'usage', None)
        main_usage = _main_record_usage(reported_usage, usage_iterations)
        image_output = None if failure else gemini_image_output(route.upstream_provider, generated_images,
                                                                reported_usage)
        prompt_tokens = main_usage.prompt_tokens
        completion_tokens = main_usage.completion_tokens
        if image_output is not None:
            completion_tokens = without_image_tokens(completion_tokens, image_output)
        cache_read_tokens = main_usage.cache_read_tokens
        cache_creation_tokens = main_usage.cache_creation_tokens
        total_tokens = prompt_tokens + completion_tokens
        upstream_sources = (
            # LiteLLM can leave the requested model, not the fallback's, in _hidden_params.
            {"custom_llm_provider": route.upstream_provider, "model": route.answering_model},
            getattr(response, "_hidden_params", None),
            # The caller called LiteLLM directly, so this is the deployment;
            # a stream's usage chunk names it nowhere else.
            {"model": getattr(response, "model", None)},
        )
        input_tokens = billable_input_tokens(
            without_openai_cache_writes(prompt_tokens, reported_usage),
            cache_read_the_sdk_takes_out(cache_read_tokens, *upstream_sources),
            cache_creation_inside_litellm_prompt(cache_creation_tokens, *upstream_sources),
            prompt_tokens_fold_cache(*upstream_sources),
        )
        total_tokens = total_beside_a_kept_read(
            total_tokens, input_tokens, completion_tokens, cache_read_tokens, cache_creation_tokens, *upstream_sources)

        logger.debug(
            "LiteLLM completion token usage - prompt: %d, completion: %d, "
            "cache read: %d, cache creation: %d, total: %d",
            prompt_tokens, completion_tokens, cache_read_tokens,
            cache_creation_tokens, total_tokens
        )

        finish_reason = getattr(response, 'finish_reason', None)

        finish_reason_map = {
            "stop": "END",
            "length": "TOKEN_LIMIT",
            "error": "ERROR",
            "cancelled": "CANCELLED",
            "tool_calls": "END_SEQUENCE",
            "function_calls": "END_SEQUENCE"
        }

        stop_reason = ERROR_STOP_REASON if failure else finish_reason_map.get(finish_reason, "END")  # type: ignore
        main_payload = None
        main_key = None
        try:
            if shutdown_event.is_set():
                logger.warning("Skipping metering call during shutdown")
                return
            logger.debug("Metering call to Revenium for completion %s", response_id)

            # Create subscriber object from usage metadata
            subscriber = extract_subscriber_from_metadata(usage_metadata)

            organization_name, product_name = extract_org_and_product(usage_metadata)
            meta = extract_common_metadata(usage_metadata)
            agentic_fields = extract_agentic_job_fields(usage_metadata)
            extra_body = merge_extra_body(None, agentic_fields)

            completion_args = {
                "cache_creation_token_count": cache_creation_tokens,
                **main_usage.cache_creation_ttl_counts,
                "cache_read_token_count": cache_read_tokens,
                "input_token_cost": None,
                "output_token_cost": None,
                "total_cost": None,
                "output_token_count": completion_tokens,
                "cost_type": "AI",
                "model": getattr(response, 'model', 'litellm-model'),
                "input_token_count": input_tokens,
                "provider": route.provider,
                **model_host_field(route.invoicing_provider),
                "model_source": LITELLM_PROVIDER,
                "reasoning_token_count": 0,
                "request_time": request_time,
                "response_time": response_time,
                "completion_start_time": response_time,
                "request_duration": int(request_duration),
                "stop_reason": stop_reason,
                "total_token_count": total_tokens,
                "transaction_id": response_id,
                "trace_id": meta["trace_id"],
                "task_type": meta["task_type"],
                "subscriber": subscriber if subscriber else None,
                "organization_name": organization_name,
                "subscription_id": meta["subscription_id"],
                "product_name": product_name,
                "agent": meta["agent"],
                "response_quality_score": meta["response_quality_score"],
                "is_streamed": is_streaming,
                "operation_type": operation_type,
                "system_fingerprint": getattr(response, 'system_fingerprint', None),
                "middleware_source": "PYTHON",
                **(captured_prompts or {}),
            }
            if sends_reported_cost:
                completion_args.update(_perplexity_cost_fields(response, reported_usage, is_streaming,
                                                               streamed_cost_fields))

            # Add trace visualization fields (v0.3.0+)
            # These fields support both environment variables and usage_metadata parameters
            # Priority: usage_metadata > environment variable

            # Environment field
            environment = (
                usage_metadata.get("environment") or
                trace_fields.get_environment()
            )
            if environment:
                completion_args["environment"] = environment

            # Region field
            region = (
                usage_metadata.get("region") or
                trace_fields.get_region()
            )
            if region:
                completion_args["region"] = region

            # Credential alias field
            credential_alias = (
                usage_metadata.get("credential_alias") or
                usage_metadata.get("credentialAlias") or
                trace_fields.get_credential_alias()
            )
            if credential_alias:
                completion_args["credential_alias"] = credential_alias

            # Trace type field (with validation)
            trace_type = (
                usage_metadata.get("trace_type") or
                usage_metadata.get("traceType") or
                trace_fields.get_trace_type()
            )
            if trace_type:
                if usage_metadata.get("trace_type") or usage_metadata.get("traceType"):
                    trace_type = trace_fields.validate_trace_type(trace_type)
                if trace_type:
                    completion_args["trace_type"] = trace_type

            # Trace name field (with validation)
            trace_name = (
                usage_metadata.get("trace_name") or
                usage_metadata.get("traceName") or
                trace_fields.get_trace_name()
            )
            if trace_name:
                if usage_metadata.get("trace_name") or usage_metadata.get("traceName"):
                    trace_name = trace_fields.validate_trace_name(trace_name)
                if trace_name:
                    completion_args["trace_name"] = trace_name

            # Ticket ID field (FRONT-1545)
            ticket_id = trace_fields.get_ticket_id(usage_metadata)
            if ticket_id:
                completion_args["ticket_id"] = ticket_id

            agent_version = trace_fields.get_agent_version(usage_metadata)
            if agent_version:
                completion_args["agent_version"] = agent_version

            # Reasoning effort level (caller-supplied, forwarded verbatim)
            completion_args.update(extract_effort_field(usage_metadata))
            completion_args.update(extract_prompt_context_fields(usage_metadata))
            completion_args.update(extract_skill_fields(usage_metadata))

            # Parent transaction ID field
            parent_transaction_id = (
                usage_metadata.get("parent_transaction_id") or
                usage_metadata.get("parentTransactionId") or
                trace_fields.get_parent_transaction_id()
            )
            if parent_transaction_id:
                completion_args["parent_transaction_id"] = parent_transaction_id

            # Transaction name field (with fallback to task_type)
            transaction_name = trace_fields.get_transaction_name(usage_metadata)
            if transaction_name:
                completion_args["transaction_name"] = transaction_name

            # Retry number field
            retry_number = trace_fields.get_retry_number(usage_metadata)
            completion_args["retry_number"] = retry_number

            # Log the arguments at debug level
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Calling client.ai.create_completion with args: %s", sanitize_for_logging(completion_args))

            main_payload = {**completion_args, "extra_body": extra_body}
            if failure is not None:
                main_payload.update(failure.record_fields())
            main_key = failure.idempotency_key if failure else (
                next_idempotency_key() if main_usage.billed_passes or image_output else None)
            result = _submit_main_record(main_payload, main_key)
            logger.debug("Metering call result: %s", result)
        except RedirectedRecordDropped:
            pass
        except Exception as e:
            if not shutdown_event.is_set():
                logger.warning(f"Error in metering call: {str(e)}")
                # Log the full traceback for better debugging
                import traceback
                logger.warning(f"Traceback: {traceback.format_exc()}")
        finally:
            submit_iteration_records(submit_ai_event, main_payload, main_usage.billed_passes, iteration_request,
                                     main_key)
            if image_output is not None and main_payload is not None:
                _submit_image_record(main_payload, image_output, usage_metadata, main_key)

    logger.debug("Handling LiteLLM response: %s", sanitize_for_logging(response))
    thread = run_async_in_thread(metering_call())
    logger.debug("Metering thread started: %s", thread)
    
    # Return the original response
    return response
