"""Deprecated LiteLLM proxy callback.

``MiddlewareHandler`` is a ``CustomLogger`` that meters proxied calls but never
enforces a budget. It is superseded by
``revenium_middleware.litellm.proxy.guardrail.ReveniumGuardrail``, which adds
pre-call budget enforcement and meters the gateway's calls. It keeps working for
this release; see the README's "Pass-through routes" paragraph and "Migrating
from the callback" section.

A proxy that enables both would meter every call twice. When the guardrail is
configured to run on every request it claims metering ownership (see
``_metering_owner``) and this callback stops submitting rows, so a proxy
mid-migration is not double-billed.
"""

import datetime
import logging
import os
import uuid
import warnings
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

from litellm.integrations.custom_logger import CustomLogger
from revenium_middleware import client, get_client, run_async_in_thread
from revenium_middleware._core.fields import extract_skill_fields, merge_extra_body
from revenium_middleware._core.cache_tokens import (  # noqa: F401  re-exported for guardrail.py
    ANTHROPIC_MESSAGES_CALL_TYPE,
    FOUNDRY_UPSTREAM,
    _CACHE_FOLDING_PROVIDERS,
    billable_input_tokens,
    cache_creation_inside_litellm_prompt,
    cache_read_the_sdk_takes_out,
    extract_cache_creation_ttl_counts,
    extract_cache_tokens,
    get_usage_field,
    names_claude_model,
    prompt_tokens_fold_cache,
    serving_provider,
    total_beside_a_kept_read,
    total_priced_tokens,
    without_openai_cache_writes,
)
from revenium_middleware._core.config import (
    is_organization_pinned_to_key_team,
    is_shared_call_id_enabled,
    is_subscriber_pinned_to_key_owner,
    organization_pin_setting_unrecognised,
    subscriber_pin_setting_unrecognised,
)
from revenium_middleware._core import submit_ai_event
from revenium_middleware._core.litellm_provider import LITELLM_PROVIDER, recorded_attribution
from revenium_middleware._core.exceptions import RedirectedRecordDropped
from revenium_middleware._core.log_sanitize import sanitize_for_logging
from revenium_middleware._core.perplexity_cost import served_perplexity_cost_fields
from revenium_middleware._core.usage_iterations import (
    IterationUsage,
    executor_cache_creation_ttl_counts,
    passes_billed_apart,
    submit_iteration_records,
)
from revenium_middleware._core.trace_fields import (
    ENV_REVENIUM_RETRY_NUMBER,
    get_agent_version,
    get_credential_alias,
    get_environment,
    get_parent_transaction_id,
    get_region,
    get_retry_number,
    get_ticket_id,
    get_trace_name,
    get_trace_type,
    get_transaction_name,
    validate_trace_name,
)

from .._failed_calls import proxy_failure_record_fields
from .._gemini_images import (
    gateway_image_record,
    gemini_image_output,
    response_image_count,
    submit_image_record,
    without_image_tokens,
)
from ._health_check import is_litellm_health_check, note_health_check_skipped
from ._metering_owner import guardrail_owns_metering

logger = logging.getLogger("revenium_middleware.extension")

# Revenium's metering API reads these as instants, and the trailing "Z" in the
# pattern is a literal that promises UTC.
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def format_utc_timestamp(value):
    """A metering timestamp, always the UTC instant behind the trailing ``Z``.

    ``strftime`` renders whatever fields the object carries and copies the
    ``Z`` through as a literal, so formatting a naive datetime publishes a
    local wall-clock reading labelled UTC. The proxy hooks receive both kinds:
    the post-call path builds aware UTC values of its own, while LiteLLM hands
    every ``CustomLogger`` event -- the streamed Anthropic route among them --
    naive ``start_time`` and ``end_time`` taken from the proxy machine's local
    clock. On a proxy outside UTC that skewed every gateway row by the machine's
    offset, which was survivable only while the Claude Code row carried the
    right time beside it. Under the shared call id (BACK-2399) the gateway row
    is the one the duplicate check keeps, so the skew becomes the customer's
    only recorded time.

    ``astimezone`` handles both inputs: it converts an aware value, and reads a
    naive one against the platform's local zone, which is precisely what
    LiteLLM's naive values are.

    Args:
        value: A ``datetime``, aware or naive.

    Returns:
        The instant as ``YYYY-MM-DDTHH:MM:SSZ``.
    """
    return value.astimezone(datetime.timezone.utc).strftime(_TIMESTAMP_FORMAT)


def resolve_transaction_id(*candidates):
    """The first usable correlation id, or a fresh UUID -- never a constant.

    A constant sentinel is not a missing id, it is a *colliding* one. Revenium's
    transaction engine dedups on (organization, transactionId) and passes
    non-UUID strings through unchanged, so every failed call from a tenant
    sharing one sentinel after the first is acknowledged as a duplicate and
    never stored -- the failure-rate signal disappears exactly when it matters.
    A per-event UUID keeps each row distinct; correlation is still preferred
    when the request carries something real (LiteLLM's ``litellm_call_id``, or
    the response's own id).

    Args:
        *candidates: Correlation ids in order of preference. Non-strings are
            coerced; empty and ``None`` are skipped.

    Returns:
        A non-empty transaction id string.
    """
    for candidate in candidates:
        if candidate:
            text = str(candidate).strip()
            if text:
                return text
    return str(uuid.uuid4())

DEPRECATION_MESSAGE = (
    "revenium_middleware.litellm.proxy.middleware.MiddlewareHandler (the "
    "litellm_settings.callbacks entry 'proxy_handler_instance') is deprecated. "
    "Use revenium_middleware.litellm.proxy.guardrail.ReveniumGuardrail instead: "
    "it adds pre-call budget enforcement and meters the gateway's calls. The "
    "README's 'Pass-through routes' paragraph lists the pass-through providers "
    "this was measured on. Remove the callback when you enable the guardrail -- "
    "running both meters every call twice. See the 'Migrating from the callback' "
    "section of the README."
)

# Said once per process, not once per metered call: the hazard is a
# configuration mistake, and repeating it per request would bury it.
_dedup_warning_emitted = False


def _warn_metering_is_owned_by_the_guardrail():
    """Log, once, that this callback is deferring to the guardrail."""
    global _dedup_warning_emitted
    if _dedup_warning_emitted:
        return
    _dedup_warning_emitted = True
    logger.warning(
        "MiddlewareHandler: a ReveniumGuardrail configured to run on every "
        "request is active, so this deprecated callback is NOT metering -- "
        "the guardrail meters instead. Running both would double-count every "
        "call. Remove the callbacks entry from litellm_settings."
    )


def _extract_organization_name(headers, metadata):
    organization_name = present_or_none(headers.get("x-revenium-organization-name"))
    if organization_name is None:
        old_value = present_or_none(headers.get("x-revenium-organization-id"))
        if old_value:
            logger.warning(
                "Header 'x-revenium-organization-id' is deprecated. "
                "Use 'x-revenium-organization-name' instead."
            )
        organization_name = old_value
    if organization_name is None:
        organization_name = present_or_none(metadata.get('user_api_key_team_alias'))
    return organization_name


_KEY_TEAM_ALIAS = "user_api_key_team_alias"


def key_team_alias(container):
    """The calling key's team alias as LiteLLM recorded it, or None.

    See ``recorded_key_field``, which this reads ``user_api_key_team_alias``
    through.
    """
    return recorded_key_field(container, _KEY_TEAM_ALIAS)


def recorded_key_field(container, field):
    """A ``user_api_key_*`` field LiteLLM recorded for the calling key, or None.

    On the routes in LiteLLM's ``LITELLM_METADATA_ROUTES`` (``/v1/messages``
    among them) LiteLLM writes the key's fields to ``litellm_metadata``, always
    including the identity ones (None where the key has none), and ``metadata``
    is the caller's own request body. So ``metadata`` is read only when
    ``litellm_metadata`` does not carry the field. LiteLLM 1.105 strips a
    caller's ``user_api_key_*`` keys from the body, so there a body read finds
    nothing; older releases inside the supported range may not strip them.

    Args:
        container: A callback's ``litellm_params`` or a guardrail hook's
            ``data``. A non-mapping at any level yields None.
        field: The flat metadata key, such as ``user_api_key_team_alias``.
    """
    container = container if hasattr(container, "get") else {}
    for key in ("litellm_metadata", "metadata"):
        level = container.get(key)
        level = level if hasattr(level, "get") else {}
        if field in level:
            return present_or_none(level.get(field))
    return None


def pinned_key_team(team_alias):
    """The key's team alias when the operator pinned the organization to it, else None."""
    team_alias = present_or_none(team_alias)
    if team_alias is not None and is_organization_pinned_to_key_team():
        return team_alias
    return None


def log_organization_pin_setting():
    """Say at startup whether the organization is pinned to the key's team.

    An unrecognised value leaves the pin off, so it is named as a warning:
    otherwise an operator who set it learns only when spend lands under
    another organization.
    """
    if is_organization_pinned_to_key_team():
        logger.info(
            "REVENIUM_LITELLM_PIN_ORGANIZATION_TO_KEY_TEAM is on; the organization "
            "is pinned to the calling key's team alias, and the organization "
            "headers apply only to keys with no team."
        )
    elif organization_pin_setting_unrecognised():
        logger.warning(
            "REVENIUM_LITELLM_PIN_ORGANIZATION_TO_KEY_TEAM is set to a value that "
            "is not recognised, so the organization is NOT pinned to the calling "
            "key's team. Use 1, true, yes or on to turn it on."
        )


_KEY_USER_ID = "user_api_key_user_id"
_KEY_USER_EMAIL = "user_api_key_user_email"
_KEY_ALIAS = "user_api_key_alias"
_KEY_HASH = "user_api_key_hash"

_LITELLM_MASTER_KEY_USER_ID = "default_user_id"


def _recorded_key_text(container, field):
    value = recorded_key_field(container, field)
    return value if isinstance(value, str) else None


def pinned_key_owner(user_id, user_email):
    """The key owner's subscriber identity when the operator pinned the subscriber to it, else None.

    It is the email alone when LiteLLM has one, else the LiteLLM user id. The
    user id LiteLLM gives its master key stands for nobody, so it is no owner.
    """
    if not is_subscriber_pinned_to_key_owner():
        return None
    if present_or_none(user_email) is not None:
        return {"email": user_email}
    if present_or_none(user_id) is not None and user_id != _LITELLM_MASTER_KEY_USER_ID:
        return {"id": user_id}
    return None


def pinned_subscriber(container, credential_value_field=_KEY_ALIAS):
    """The subscriber block naming the pinned key owner, from what LiteLLM recorded for the key, else None."""
    owner = pinned_key_owner(
        _recorded_key_text(container, _KEY_USER_ID), _recorded_key_text(container, _KEY_USER_EMAIL)
    )
    if owner is None:
        return None
    return _with_credential(
        owner, _recorded_key_text(container, _KEY_ALIAS), _recorded_key_text(container, credential_value_field)
    )


def _with_credential(subscriber, name, value):
    if not (name or value):
        return subscriber
    return {**subscriber, "credential": {"name": name, "value": value}}


def _callback_subscriber(container, headers, metadata, credential_value_field=_KEY_ALIAS):
    """The subscriber block of a callback gateway's record: the pinned key owner, else whoever the call names."""
    pinned = pinned_subscriber(container, credential_value_field)
    if pinned is not None:
        return pinned
    named = {
        "id": header_then_metadata(headers, metadata, SUBSCRIBER_ID_HEADER),
        "email": (
            header_then_metadata(headers, metadata, SUBSCRIBER_EMAIL_HEADER)
            or metadata.get(_KEY_USER_EMAIL, "")
        ),
    }
    return _with_credential(
        {key: value for key, value in named.items() if value},
        metadata.get(_KEY_ALIAS, ""),
        metadata.get(credential_value_field, ""),
    )


def log_subscriber_pin_setting():
    """Say at startup whether the subscriber is pinned to the key's owner, and warn on an unrecognised value."""
    if is_subscriber_pinned_to_key_owner():
        logger.info(
            "REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER is on; the subscriber "
            "is pinned to the calling key's owner, and the subscriber headers "
            "apply only to keys with no owner."
        )
    elif subscriber_pin_setting_unrecognised():
        logger.warning(
            "REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER is set to a value that "
            "is not recognised, so the subscriber is NOT pinned to the calling "
            "key's owner. Use 1, true, yes or on to turn it on."
        )


def extract_request_headers(container):
    """The inbound request headers, from whichever key this route filled.

    LiteLLM writes them to ``litellm_metadata`` on the routes in its
    ``LITELLM_METADATA_ROUTES`` tuple (``/v1/messages`` among them, which is the
    route Claude Code speaks) and to ``metadata`` everywhere else, and it writes
    ``proxy_server_request`` wholesale on every route. Reading ``metadata``
    alone therefore saw an empty dict on the Anthropic messages route and
    dropped every documented ``x-revenium-*`` header on it.

    ``proxy_server_request`` is preferred over ``metadata`` because LiteLLM
    assigns that dict itself on every route, while on the Anthropic messages
    route ``metadata`` is the caller's own request body and a caller can seed a
    ``headers`` mapping in it. Reading it second would hand a caller the
    subscriber, organization, product, subscription and agentic-job tags of
    their choosing.

    Every level is checked with ``hasattr(value, "get")`` rather than ``or {}``
    because a caller can put a non-dict under either metadata key and LiteLLM's
    own guard admits it. A truthy non-mapping passes ``or {}`` and then raises,
    and neither this callback nor the guardrail's hooks turn that into anything
    an operator sees. They turn it into a missing metering row.

    Public rather than underscored: ``guardrail.py`` imports it. It also stays
    Python 3.8 compatible, because this module does and the guardrail is the
    3.10+ side of that import.

    Args:
        container: A guardrail hook's ``data`` or a callback's
            ``litellm_params``. The first non-empty headers mapping wins.

    Returns:
        The headers mapping, or an empty dict when no tier carries one.
    """
    container = container if hasattr(container, "get") else {}
    for key in ("litellm_metadata", "proxy_server_request", "metadata"):
        level = container.get(key)
        level = level if hasattr(level, "get") else {}
        headers = level.get("headers")
        headers = headers if hasattr(headers, "get") else {}
        if headers:
            return headers
    return {}


SUBSCRIBER_ID_HEADER = "x-revenium-subscriber-id"
SUBSCRIBER_EMAIL_HEADER = "x-revenium-subscriber-email"


def present_or_none(value):
    """``value`` unchanged, or None when it is None or a blank string.

    A filled value keeps its exact text; only an empty or whitespace-only
    string is treated as if it had not been sent, so the next fallback applies.
    """
    if isinstance(value, str) and not value.strip():
        return None
    return value


def header_then_metadata(headers, metadata, name):
    """The caller's non-blank ``name`` value, the captured header ahead of metadata.

    The captured header is what the proxy itself received, so it wins over the
    request-metadata copy of the same key.

    Returns:
        The stripped value, or an empty string when neither source carries a
        non-blank string.
    """
    for source in (headers, metadata):
        value = source.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


# The keys the shared per-call id is stamped under, in both metadata dicts.
# Public rather than underscored: guardrail.py imports all four, the way it
# already imports resolve_transaction_id and extract_request_headers.
REVENIUM_CALL_ID_KEY = "revenium_call_id"
REVENIUM_CALL_TYPE_KEY = "revenium_call_type"
REVENIUM_CALL_MINT_KEY = "revenium_call_mint"

# Minted once per proxy process, and the reason a read can tell a value this
# process minted from one a caller sent. See read_shared_call_id.
_MINT_NONCE = uuid.uuid4().hex


def record_shared_call_id(container, call_id, call_type):
    """Stamp a minted call id, its call type and this process's mint nonce.

    All three are written, because the id alone proves nothing: on
    ``/v1/messages`` the container the proxy hands us is the caller's own
    request body, so a caller can seed the id key themselves (LiteLLM strips
    only a fixed list of keys from the two metadata dicts, and
    ``litellm/proxy/litellm_pre_call_utils.py:2107-2125`` says as much in its
    own comment). The call type and the nonce are what make the read a fact.

    Silently does nothing for a container that is not a writable mapping: a
    caller can put a string or a list under either metadata key, and this runs
    inside a hook that must never raise.

    Args:
        container: The ``metadata`` or ``litellm_metadata`` dict to stamp.
        call_id: The minted id, a fresh uuid4 per request.
        call_type: The LiteLLM call type the mint ran for.
    """
    if not hasattr(container, "get") or not hasattr(container, "__setitem__"):
        return
    container[REVENIUM_CALL_ID_KEY] = call_id
    container[REVENIUM_CALL_TYPE_KEY] = call_type
    container[REVENIUM_CALL_MINT_KEY] = _MINT_NONCE


def read_shared_call_id(container, active):
    """The id this process minted for this request, or ``None``.

    Three gates, all required, because presence is never proof:

    * ``active`` is false unless the flag is on and this proxy's configuration
      can actually mint (the guardrail resolves that once at construction).
      Without it, a ``mode`` that never runs the pre-call hook would read back
      whatever the caller planted.
    * The recorded call type must be the Anthropic messages route. The mint
      never runs elsewhere, so a value found on another route came from the
      caller.
    * The recorded nonce must equal this process's. A caller who guesses both
      key names and the call type still cannot produce 32 hex digits minted at
      startup.

    A forged id that got through would let a caller hand two paid calls one
    transaction id; Revenium's team-scoped duplicate gate would drop the
    second, which is a false merge and a zero bill in one move.

    Every level is checked with ``hasattr(value, "get")`` rather than ``or {}``,
    the same shape ``extract_request_headers`` uses and for the same reason: a
    truthy non-mapping passes ``or {}`` and then raises, and this runs in hooks
    whose only visible failure is a metering row that never happened.

    Args:
        container: A guardrail hook's ``data`` or a callback's
            ``litellm_params``.
        active: Whether the shared call id is live for this proxy.

    Returns:
        The minted id, or ``None``.
    """
    if not active:
        return None
    container = container if hasattr(container, "get") else {}
    for key in ("litellm_metadata", "metadata"):
        level = container.get(key)
        level = level if hasattr(level, "get") else {}
        if level.get(REVENIUM_CALL_MINT_KEY) != _MINT_NONCE:
            continue
        if level.get(REVENIUM_CALL_TYPE_KEY) != ANTHROPIC_MESSAGES_CALL_TYPE:
            continue
        call_id = level.get(REVENIUM_CALL_ID_KEY)
        if call_id:
            return call_id
    return None


def _extract_product_name(headers):
    product_name = present_or_none(headers.get("x-revenium-product-name"))
    if product_name is None:
        old_value = present_or_none(headers.get("x-revenium-product-id"))
        if old_value:
            logger.warning(
                "Header 'x-revenium-product-id' is deprecated. "
                "Use 'x-revenium-product-name' instead."
            )
        product_name = old_value
    return product_name


def call_fields_from_headers(headers):
    """The trace id, task type, subscription id, agent and transaction name a proxied call's headers name.

    The trace id falls back to Claude Code's session id, which Claude Code also
    stamps on its own telemetry rows as their trace id, so one session reads as
    one trace on both. A blank header counts as absent.
    """
    def named(header):
        return present_or_none(headers.get(header))

    return {
        "trace_id": named("x-revenium-trace-id") or named("x-claude-code-session-id"),
        "task_type": named("x-revenium-task-type"),
        "subscription_id": named("x-revenium-subscription-id"),
        "agent": named("x-revenium-agent"),
        "transaction_name": named(_TRACE_FIELD_HEADERS["transaction_name"]),
    }


def request_attribution(container):
    """The caller's attribution and call fields of a proxied request, as usage metadata.

    Covers the subscriber, organization, product, trace id, task type,
    subscription id, agent, transaction name and agentic job. The subscriber,
    organization and product follow the callback's attribution rules: the
    pinned key owner beats any subscriber the call names, the pinned key team
    beats the organization header, a header beats the request metadata, and a
    blank value counts as absent. A blank call-field header
    counts as absent here too, where the callback's own events still keep it
    as sent. A key is present only when it has a value, so a request with no
    headers and no key metadata gives an empty dict.

    Args:
        container: The request's keyword arguments (or a callback's
            ``litellm_params``), carrying ``proxy_server_request`` and ``metadata``.
    """
    headers = extract_request_headers(container)
    metadata = container.get("metadata", {}) if hasattr(container, "get") else {}
    metadata = metadata if hasattr(metadata, "get") else {}
    attribution = {
        "subscriber": _callback_subscriber(container, headers, metadata),
        "organization_name": (
            pinned_key_team(key_team_alias(container)) or _extract_organization_name(headers, metadata)
        ),
        "product_name": _extract_product_name(headers),
        **call_fields_from_headers(headers),
        **_extract_agentic_job_from_headers(headers),
    }
    return {key: value for key, value in attribution.items() if value}


# Each trace field a gateway caller can set per call, and the header it rides
# in. The names are the ones the Griptape driver derives from the snake_case
# metadata keys, so its tags land here unchanged.
_TRACE_FIELD_HEADERS = {
    "environment": "x-revenium-environment",
    "region": "x-revenium-region",
    "credential_alias": "x-revenium-credential-alias",
    "transaction_name": "x-revenium-transaction-name",
    "trace_type": "x-revenium-trace-type",
    "trace_name": "x-revenium-trace-name",
    "ticket_id": "x-revenium-ticket-id",
    "parent_transaction_id": "x-revenium-parent-transaction-id",
    "retry_number": "x-revenium-retry-number",
    "skill_name": "x-revenium-skill-name",
    "skill_source": "x-revenium-skill-source",
    "skill_kind": "x-revenium-skill-kind",
    "skill_plugin_name": "x-revenium-skill-plugin-name",
    "skill_marketplace_name": "x-revenium-skill-marketplace-name",
    "skill_invocation_trigger": "x-revenium-skill-invocation-trigger",
    "agent_version": "x-revenium-agent-version",
}

_TRACE_FIELD_GETTERS = (
    ("environment", get_environment),
    ("region", get_region),
    ("credential_alias", get_credential_alias),
    ("transaction_name", get_transaction_name),
    ("trace_type", get_trace_type),
    ("trace_name", get_trace_name),
    ("parent_transaction_id", get_parent_transaction_id),
    ("ticket_id", get_ticket_id),
    ("agent_version", get_agent_version),
)


def trace_fields_from_headers(headers, litellm_trace_name=None, default_trace_name=None):
    """The trace fields for a gateway record: the call's header, else the host's setting.

    Resolved through the same getters a direct call uses, so precedence,
    validation and the cloud region fallbacks match. Only fields that resolve
    to a value are returned, so a gateway with nothing configured sends the
    record it always sent.

    The trace name's order is the ``x-revenium-trace-name`` header, then
    ``litellm_trace_name``, then the host's ``REVENIUM_TRACE_NAME``, then
    ``default_trace_name``. ``litellm_trace_name`` is the trace name the caller
    gave LiteLLM itself; it is per-call, so it outranks the host's setting.
    ``default_trace_name`` is a derived label, the guardrail's LiteLLM session
    id, so it never overrules a name anyone set.
    """
    per_call = {
        field: present_or_none(headers.get(header))
        for field, header in _TRACE_FIELD_HEADERS.items()
    }
    if per_call["trace_name"] is None:
        per_call["trace_name"] = litellm_trace_name
    fields = {}
    for field, getter in _TRACE_FIELD_GETTERS:
        value = getter(per_call)
        if value:
            fields[field] = value
    if "trace_name" not in fields and default_trace_name:
        default_name = validate_trace_name(default_trace_name)
        if default_name:
            fields["trace_name"] = default_name
    fields.update(extract_skill_fields(per_call))
    if _retry_number_is_set(per_call.get("retry_number")):
        fields["retry_number"] = get_retry_number(per_call)
    return fields


def _retry_number_is_set(retry_header):
    header_is_a_number = isinstance(retry_header, str) and retry_header.isdecimal()
    return header_is_a_number or bool(os.getenv(ENV_REVENIUM_RETRY_NUMBER))


def _extract_agentic_job_from_headers(headers):
    mapping = {
        "agenticJobId": "x-revenium-agentic-job-id",
        "agenticJobName": "x-revenium-agentic-job-name",
        "agenticJobType": "x-revenium-agentic-job-type",
        "agenticJobVersion": "x-revenium-agentic-job-version",
    }
    result = {}
    for wire_name, header_name in mapping.items():
        value = headers.get(header_name)
        if value:
            result[wire_name] = value
    return result


def sources_led_by_an_answering_azure_model(
    call_details: Any,  # Any: LiteLLM hands in its call details dict, or None, with no shared type
    sources: Tuple[Any, ...],  # Any: as for ``prompt_tokens_fold_cache``
) -> Tuple[Any, ...]:
    """``sources`` led by the model LiteLLM's call details name for an ``azure_ai`` call, when it is not Claude.

    When a deployment's own ``fallbacks`` list answers, LiteLLM can leave the requested model in
    ``_hidden_params``, and another model's count would be netted as Claude's. Claude answering a call
    that is not streamed from the ``fallbacks`` list of a deployment that is not Claude is knowingly left as
    it was recorded before (BACK-5800).

    Args:
        call_details: LiteLLM's own details of the call, never the caller's request body.
        sources: The LiteLLM-populated surfaces, in lookup order.

    Returns:
        The surfaces to count the call by, in lookup order.
    """
    model = call_details.get("model") if hasattr(call_details, "get") else None
    if serving_provider(*sources) == FOUNDRY_UPSTREAM and not names_claude_model(model):
        return ({"model": model}, *sources)
    return sources


class MainRecordUsage(NamedTuple):
    """A gateway usage's cache counts with every separately billed pass taken out, and those passes.

    ``prompt_tokens`` and ``completion_tokens`` are the counts the caller
    handed in, with the passes' tokens taken out when the reported totals
    held them, and as handed in otherwise.
    """

    prompt_tokens: Any
    completion_tokens: Any
    cache_read_tokens: int
    cache_creation_tokens: int
    cache_creation_ttl_counts: Dict[str, int]
    billed_passes: Optional[Sequence[object]] = None
    netted: bool = False

    def total_tokens(self, input_tokens, reported_total):
        """The reported total, or, once passes were taken out of it, the main record's own priced total."""
        if not self.netted:
            return reported_total
        return total_priced_tokens(input_tokens, self.completion_tokens, self.cache_read_tokens,
                                   self.cache_creation_tokens)


def main_record_usage(usage, gross_prompt_tokens, completion_tokens):
    """Split an advisor or compaction pass out of a gateway call's usage.

    Anthropic bills each such pass at its own model, outside the executor's
    tokens. ``usage.iterations`` can list them, and the totals LiteLLM converts
    from such a list hold them, from 1.115 all but the advisors that name
    their model. The listed passes come back to be sent as records of their
    own; totals of a shape ``passes_billed_apart`` does not recognise come back
    as reported, with no passes, so a pass is never billed twice.
    """
    cache_read_tokens, cache_creation_tokens = extract_cache_tokens(usage)
    reported_ttl_counts = extract_cache_creation_ttl_counts(usage)
    passes, billed = passes_billed_apart(gross_prompt_tokens, completion_tokens, usage)
    if billed == IterationUsage():
        return MainRecordUsage(gross_prompt_tokens, completion_tokens, cache_read_tokens, cache_creation_tokens,
                               reported_ttl_counts, passes)
    return MainRecordUsage(
        max(gross_prompt_tokens - billed.gross_prompt_tokens, 0),
        max(completion_tokens - billed.output_tokens, 0),
        max(cache_read_tokens - billed.cache_read_tokens, 0),
        max(cache_creation_tokens - billed.cache_creation_tokens, 0),
        executor_cache_creation_ttl_counts(usage) or reported_ttl_counts,
        passes,
        netted=True,
    )


def pass_request(request):
    """The request fields a pass record reads: the advisor tool names the advisor's model.

    Never the whole request: its ``model`` is the operator's alias for a
    deployment, which no price matches.
    """
    tools = request.get("tools") if hasattr(request, "get") else None
    return {"tools": tools} if tools else None


def call_streamed(request: object, hidden_params: object) -> bool:
    """Whether a completed or failed call streamed, for the callback and the guardrail's post-call hooks.

    Args:
        request: The request body or event kwargs. Only a ``stream`` of exactly
            ``True`` counts. Anything that is not a mapping is ignored.
        hidden_params: LiteLLM's hidden parameters for the call. A truthy
            ``stream`` in its ``optional_params`` counts. Anything that is not a
            mapping is ignored.

    Returns:
        True when either source says the call streamed, otherwise False.
    """
    if hasattr(request, "get") and request.get("stream") is True:
        return True
    optional_params = hidden_params.get("optional_params") if hasattr(hidden_params, "get") else None
    return bool(optional_params.get("stream", False)) if hasattr(optional_params, "get") else False


def stream_requested(request: object) -> bool:
    """Whether a request asked for a stream, for deciding which hook meters the call.

    This answers the routing question and counts any truthy ``stream``, as
    LiteLLM routes ``/v1/messages`` and Responses calls. ``call_streamed``
    answers the different recording question, whether the call streamed, and
    counts only ``True`` because LiteLLM's chat handlers stream on nothing else.

    Args:
        request: The request body or event kwargs. Anything that is not a
            mapping is ignored.

    Returns:
        True when the request's ``stream`` is truthy, otherwise False.
    """
    return bool(request.get("stream")) if hasattr(request, "get") else False


def _is_streamed(kwargs, metadata):
    return call_streamed(kwargs, metadata.get("hidden_params") if hasattr(metadata, "get") else None)


class MiddlewareHandler(CustomLogger):
    """Deprecated metering callback. See the module docstring."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # stacklevel=2 points at the line that constructed the handler -- for
        # an operator that is their own config, not this file.
        warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
        # Also logged, because a LiteLLM proxy runs with warnings suppressed
        # more often than not, and its operator reads logs.
        logger.warning(DEPRECATION_MESSAGE)
        log_organization_pin_setting()
        log_subscriber_pin_setting()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if is_litellm_health_check(kwargs.get("litellm_params")):
            note_health_check_skipped("callback")
            return
        if guardrail_owns_metering():
            _warn_metering_is_owned_by_the_guardrail()
            return  # the guardrail meters this call; metering it here would double-count
        if get_client() is None:
            return  # metering disabled (no API key configured)
        # log: key, user, model, prompt, response, tokens, cost
        # Access kwargs passed to litellm.completion()
        # pprint.pprint(kwargs['litellm_params'])

        model = kwargs.get("model", None)

        # Access litellm_params passed to litellm.completion(), example access `metadata`
        litellm_params = kwargs.get("litellm_params", {})
        # Still bound, and still the source for the virtual key's own fields
        # (the subscriber id, user_api_key_* and hidden_params below). Guarded
        # with the same hasattr shape extract_request_headers uses: a caller can
        # put a non-dict here, LiteLLM's own guard admits it, and this callback
        # has no wrapper of its own -- an AttributeError raised here is not an
        # error an operator sees, it is a metering row that never happened.
        metadata = litellm_params.get("metadata", {})
        metadata = metadata if hasattr(metadata, "get") else {}
        # NOT metadata["headers"]: LiteLLM fills litellm_metadata instead on
        # /v1/messages, the route Claude Code speaks. See extract_request_headers.
        headers = extract_request_headers(litellm_params)
        # The id ReveniumGuardrail's pre-call hook minted for this request, when
        # the flag is on. This callback sees it in the configuration where the
        # guardrail does not own metering (no default_on), which is the one
        # configuration where this callback is what writes the row, so leaving
        # the identity on the provider id here would lose the match exactly
        # where it is needed. The nonce and call type the guardrail recorded are
        # what make this safe to read from a container a caller can seed; see
        # read_shared_call_id.
        shared_call_id = read_shared_call_id(
            litellm_params, is_shared_call_id_enabled()
        )

        response = response_obj
        # tokens used in response. Read every field -- cache and base token
        # counts alike -- through the same tolerant accessor (see the
        # failure path below for why: reading some fields directly and
        # others through a tolerant accessor is what caused the two
        # preceding review rounds to each find another zeroed field).
        usage = response_obj["usage"]
        main_usage = main_record_usage(
            usage, get_usage_field(usage, "prompt_tokens", 0), get_usage_field(usage, "completion_tokens", 0)
        )
        cache_read_tokens, cache_creation_tokens = main_usage.cache_read_tokens, main_usage.cache_creation_tokens
        # An unconverted Anthropic body stays unpriced here on purpose: the
        # guardrail owns that route.
        upstream_sources = sources_led_by_an_answering_azure_model(
            kwargs, (getattr(response_obj, "_hidden_params", None), kwargs, litellm_params))
        input_tokens = billable_input_tokens(
            without_openai_cache_writes(main_usage.prompt_tokens, usage),
            cache_read_the_sdk_takes_out(cache_read_tokens, *upstream_sources),
            cache_creation_inside_litellm_prompt(cache_creation_tokens, *upstream_sources),
            prompt_tokens_fold_cache(*upstream_sources),
        )
        completion_tokens = main_usage.completion_tokens
        total_tokens = main_usage.total_tokens(input_tokens, get_usage_field(usage, "total_tokens", 0))
        total_tokens = total_beside_a_kept_read(
            total_tokens, input_tokens, completion_tokens, cache_read_tokens, cache_creation_tokens, *upstream_sources)
        image_output = gemini_image_output(
            serving_provider(*upstream_sources), response_image_count(response_obj, kwargs), usage)
        if image_output is not None:
            completion_tokens = without_image_tokens(completion_tokens, image_output)
            total_tokens = without_image_tokens(total_tokens, image_output)

        subscriber = _callback_subscriber(litellm_params, headers, metadata)

        organization_name = (
            pinned_key_team(key_team_alias(litellm_params))
            or _extract_organization_name(headers, metadata)
        )
        product_name = _extract_product_name(headers)
        agentic_fields = _extract_agentic_job_from_headers(headers)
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
            "model": model,
            "input_token_count": input_tokens,
            **recorded_attribution(upstream_sources, model),
            "model_source": LITELLM_PROVIDER,
            "reasoning_token_count": 0,
            "request_time": format_utc_timestamp(start_time),
            "response_time": format_utc_timestamp(end_time),
            "completion_start_time": format_utc_timestamp(end_time),
            "request_duration": (end_time - start_time).total_seconds() * 1000,
            "time_to_first_token": (end_time - start_time).total_seconds() * 1000,
            "stop_reason": "END",
            "total_token_count": total_tokens,
            # "minted or response.id", never resolve_transaction_id(...): that
            # helper coerces with str(...).strip(), so wrapping this would
            # change the stored value's type for a non-string provider id even
            # with the flag off, and flag-off output has to stay identical.
            "transaction_id": shared_call_id or response.id,
            # Claude Code stamps its session id on its own telemetry rows as
            # their trace id, so reading it here is what makes one session read
            # as one trace on both records. Never the transaction id: a session
            # covers many calls, and keying the duplicate gate on it would fold
            # a whole session into one record and under-bill it.
            "trace_id": (headers.get("x-revenium-trace-id")
                         or headers.get("x-claude-code-session-id")),
            "task_type": headers.get("x-revenium-task-type"),
            "subscriber": subscriber if subscriber else None,
            "organization_name": organization_name,
            "subscription_id": headers.get("x-revenium-subscription-id"),
            "product_name": product_name,
            "agent": headers.get("x-revenium-agent"),
            # Present only when the caller sent the header: create_completion
            # drops NotGiven but keeps an explicit None, which would reach the
            # wire as "effort": null instead of being omitted.
            **({"effort": headers["x-revenium-effort"]}
               if "x-revenium-effort" in headers else {}),
            "response_quality_score": headers.get("x-revenium-response-quality-score"),
            "is_streamed": _is_streamed(kwargs, metadata),
            "operation_type": "CHAT",
            "mediation_latency": metadata.get('hidden_params', {}).get('litellm_overhead_time_ms', 0),
            **trace_fields_from_headers(headers),
            "middleware_source": "PROXY",
        }
        completion_args.update(served_perplexity_cost_fields(response_obj, usage, litellm_params, kwargs))

        logger.debug("Calling client.ai.create_completion with args: %s", sanitize_for_logging(completion_args))

        async def metering_call():
            try:
                result = submit_ai_event("completion", {**completion_args, "extra_body": extra_body})
                logger.debug("Proxy metering call result: %s", result)
            except RedirectedRecordDropped:
                pass
            except Exception as e:
                logger.error("Proxy metering call failed: %s", e)
            finally:
                submit_iteration_records(submit_ai_event, {**completion_args, "extra_body": extra_body},
                                         main_usage.billed_passes, pass_request(kwargs), None)
                if image_output is not None:
                    submit_image_record(submit_ai_event, completion_args, lambda: gateway_image_record(
                        completion_args, extra_body, image_output))

        run_async_in_thread(metering_call())

        return

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        if is_litellm_health_check(kwargs.get("litellm_params")):
            note_health_check_skipped("callback")
            return
        if guardrail_owns_metering():
            _warn_metering_is_owned_by_the_guardrail()
            return  # the guardrail meters this call; metering it here would double-count
        if get_client() is None:
            return  # metering disabled (no API key configured)
        # log: key, user, model, prompt, error, tokens, cost
        # Access kwargs passed to litellm.completion()
        # pprint.pprint(kwargs['litellm_params'])

        model = kwargs.get("model", None)

        # Access litellm_params passed to litellm.completion(), example access `metadata`
        litellm_params = kwargs.get("litellm_params", {})
        # Still bound, and still the source for the virtual key's own fields
        # (the subscriber id, user_api_key_* and hidden_params below). Guarded
        # with the same hasattr shape extract_request_headers uses: a caller can
        # put a non-dict here, LiteLLM's own guard admits it, and this callback
        # has no wrapper of its own -- an AttributeError raised here is not an
        # error an operator sees, it is a metering row that never happened.
        metadata = litellm_params.get("metadata", {})
        metadata = metadata if hasattr(metadata, "get") else {}
        # NOT metadata["headers"]: LiteLLM fills litellm_metadata instead on
        # /v1/messages, the route Claude Code speaks. See extract_request_headers.
        headers = extract_request_headers(litellm_params)

        # For failures, we may not have usage information. Read every field --
        # cache and base token counts alike -- through the same tolerant
        # accessor rather than normalizing `usage` to a dict first: that
        # normalization silently zeroed every field (not just cache) for
        # attribute-style usage objects, producing a payload with real cache
        # counts alongside zeroed prompt/completion/total tokens for the same
        # call.
        usage = getattr(response_obj, "usage", None)
        cache_read_tokens, cache_creation_tokens = extract_cache_tokens(usage)
        # An unconverted Anthropic body stays unpriced here on purpose: the
        # guardrail owns that route.
        upstream_sources = (getattr(response_obj, "_hidden_params", None), kwargs, litellm_params)
        input_tokens = billable_input_tokens(
            without_openai_cache_writes(get_usage_field(usage, "prompt_tokens", 0), usage),
            cache_read_the_sdk_takes_out(cache_read_tokens, *upstream_sources),
            cache_creation_inside_litellm_prompt(cache_creation_tokens, *upstream_sources),
            prompt_tokens_fold_cache(*upstream_sources),
        )
        completion_tokens = get_usage_field(usage, "completion_tokens", 0)
        total_tokens = get_usage_field(usage, "total_tokens", 0)
        total_tokens = total_beside_a_kept_read(
            total_tokens, input_tokens, completion_tokens, cache_read_tokens, cache_creation_tokens, *upstream_sources)

        subscriber = _callback_subscriber(litellm_params, headers, metadata, credential_value_field=_KEY_HASH)

        organization_name = (
            pinned_key_team(key_team_alias(litellm_params))
            or _extract_organization_name(headers, metadata)
        )
        product_name = _extract_product_name(headers)
        agentic_fields = _extract_agentic_job_from_headers(headers)
        extra_body = merge_extra_body(None, agentic_fields)

        completion_args = {
            "cache_creation_token_count": cache_creation_tokens,
            **extract_cache_creation_ttl_counts(usage),
            "cache_read_token_count": cache_read_tokens,
            "input_token_cost": None,
            "output_token_cost": None,
            "total_cost": None,
            "output_token_count": completion_tokens,
            "cost_type": "AI",
            "model": model,
            "input_token_count": input_tokens,
            **recorded_attribution(upstream_sources, model),
            "model_source": LITELLM_PROVIDER,
            "reasoning_token_count": 0,
            "request_time": format_utc_timestamp(start_time),
            "response_time": format_utc_timestamp(end_time),
            "completion_start_time": format_utc_timestamp(end_time),
            "request_duration": (end_time - start_time).total_seconds() * 1000,
            "time_to_first_token": (end_time - start_time).total_seconds() * 1000,
            "stop_reason": "ERROR",
            "total_token_count": total_tokens,
            # Never a constant: a shared sentinel collides in Revenium's
            # (organization, transactionId) dedup and drops every failed call
            # after the first. See resolve_transaction_id.
            #
            # The ":err:<8 hex>" suffix is minted per event, never per handler
            # or per process. Correlation still comes from the prefix, but a
            # router retry hands the failed attempt and the paid attempt the
            # same litellm_call_id, so without the suffix the failure took the
            # success's identity and the paid row was dropped as a duplicate at
            # zero cost. No success identity can contain the marker: those are a
            # provider response id, a litellm_call_id or a bare UUID.
            "transaction_id": "{0}:err:{1}".format(
                resolve_transaction_id(
                    getattr(response_obj, "id", None),
                    kwargs.get("litellm_call_id"),
                    litellm_params.get("litellm_call_id"),
                ),
                uuid.uuid4().hex[:8],
            ),
            # Claude Code stamps its session id on its own telemetry rows as
            # their trace id, so reading it here is what makes one session read
            # as one trace on both records. Never the transaction id: a session
            # covers many calls, and keying the duplicate gate on it would fold
            # a whole session into one record and under-bill it.
            "trace_id": (headers.get("x-revenium-trace-id")
                         or headers.get("x-claude-code-session-id")),
            "task_type": headers.get("x-revenium-task-type"),
            "subscriber": subscriber if subscriber else None,
            "organization_name": organization_name,
            "subscription_id": headers.get("x-revenium-subscription-id"),
            "product_name": product_name,
            "agent": headers.get("x-revenium-agent"),
            # Present only when the caller sent the header: create_completion
            # drops NotGiven but keeps an explicit None, which would reach the
            # wire as "effort": null instead of being omitted.
            **({"effort": headers["x-revenium-effort"]}
               if "x-revenium-effort" in headers else {}),
            "response_quality_score": headers.get("x-revenium-response-quality-score"),
            "is_streamed": _is_streamed(kwargs, metadata),
            "operation_type": "CHAT",
            **trace_fields_from_headers(headers),
            "middleware_source": "PROXY",
            # LiteLLM hands a CustomLogger's failure event the exception in
            # kwargs, never in response_obj, which is always None here.
            **proxy_failure_record_fields(kwargs.get("exception")),
        }

        logger.debug("Calling client.ai.create_completion with args (failure): %s", sanitize_for_logging(completion_args))

        async def metering_call():
            try:
                result = submit_ai_event("completion", {**completion_args, "extra_body": extra_body})
                logger.debug("Result from create_completion (failure): %s", result)
            except RedirectedRecordDropped:
                pass
            except Exception as e:
                logger.error("Error logging failure event: %s", e)

        run_async_in_thread(metering_call())


# Built on first access rather than at import, so merely importing the SDK's
# LiteLLM subpackage does not emit a DeprecationWarning at a guardrail user who
# never asked for the callback. LiteLLM resolves the
# "…middleware.proxy_handler_instance" string in litellm_settings.callbacks by
# importing this module and reading the attribute, which is exactly the moment
# the operator should hear about the deprecation.
_proxy_handler_instance = None


def __getattr__(name):
    global _proxy_handler_instance
    if name == "proxy_handler_instance":
        if _proxy_handler_instance is None:
            _proxy_handler_instance = MiddlewareHandler()
        return _proxy_handler_instance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
