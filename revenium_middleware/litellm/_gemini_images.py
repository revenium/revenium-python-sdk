"""Whether a LiteLLM answer generated Gemini images, and the image record that bills them.

Shared by the client wrapper and both gateway meters, so the three decide the
same way. The gateway cannot import the client package: importing it patches
LiteLLM.
"""

import logging
from collections.abc import Mapping

from revenium_middleware._core.image_record import image_call_args, image_record_args
from revenium_middleware._core.image_split import (
    GOOGLE_IMAGE_PROVIDER,
    ImageOutput,
    image_call_fields,
    image_transaction_id,
    submit_image_record,
    without_image_tokens,
)

__all__ = [
    "GEMINI_ROUTE_PREFIXES",
    "GEMINI_UPSTREAMS",
    "GOOGLE_IMAGE_PROVIDER",
    "ImageOutput",
    "bare_model",
    "counted_images",
    "gateway_image_record",
    "gemini_image_output",
    "image_count",
    "image_record",
    "response_image_count",
    "submit_image_record",
    "without_image_tokens",
]

logger = logging.getLogger("revenium_middleware.extension")

GEMINI_UPSTREAMS = frozenset({"gemini", "vertex_ai", "vertex_ai_beta"})
GEMINI_ROUTE_PREFIXES = tuple(f"{upstream}/" for upstream in sorted(GEMINI_UPSTREAMS))
INCLUDE_THOUGHTS_KEYS = ("include_thoughts", "includeThoughts")
THOUGHTLESS_REASONING_EFFORTS = frozenset({"none", "disable"})

# Who an image record is billed to and which trace it joins, copied onto a
# gateway image record from its chat record, which read them from the request.
# The image record builder would fill them from the gateway host's environment.
REQUEST_ATTRIBUTION_FIELDS = (
    "subscriber", "organization_name", "subscription_id", "product_name", "agent",
    "trace_id", "trace_name", "trace_type", "task_type", "environment", "region",
    "credential_alias", "parent_transaction_id", "transaction_name", "retry_number",
    "ticket_id", "agent_version",
)


def _field(obj, name):
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def image_count(choice, part):
    images = _field(_field(choice, part), "images")
    return len(images) if isinstance(images, list) else 0


def _effort_asks_for_thoughts(value):
    effort = value.get("effort") if isinstance(value, Mapping) else value
    return effort is not None and not (isinstance(effort, str) and effort in THOUGHTLESS_REASONING_EFFORTS)


def _thinking_asks_for_thoughts(value):
    if not isinstance(value, Mapping):
        return bool(value)
    return value.get("type") != "disabled" and value.get("budget_tokens") != 0


def _thinking_config_asks_for_thoughts(value):
    return isinstance(value, Mapping) and any(value.get(key) is True for key in INCLUDE_THOUGHTS_KEYS)


_ASKS_FOR_THOUGHTS = {
    "reasoning_effort": _effort_asks_for_thoughts,
    "thinking": _thinking_asks_for_thoughts,
    "thinking_config": _thinking_config_asks_for_thoughts,
    "thinkingConfig": _thinking_config_asks_for_thoughts,
    **{key: lambda value: value is True for key in INCLUDE_THOUGHTS_KEYS},
}


def _asks_for_thoughts(request_kwargs):
    request_kwargs = request_kwargs if isinstance(request_kwargs, Mapping) else {}
    extra_body = request_kwargs.get("extra_body")
    sources = (request_kwargs, extra_body if isinstance(extra_body, Mapping) else {})
    return any(
        asks(source[key]) for source in sources for key, asks in _ASKS_FOR_THOUGHTS.items()
        if source.get(key) is not None
    )


def _thoughts_requested(request_sources):
    """Whether any of the call's settings asked Gemini for its thoughts, which can include interim images."""
    return any(_asks_for_thoughts(request_kwargs) for request_kwargs in request_sources)


def counted_images(image_counts, *request_sources):
    """The images to count across the answer's choices.

    LiteLLM drops the ``thought`` flag that marks Gemini's interim thought
    images, which Gemini returns only when thoughts were requested. So when
    they were, in any of ``request_sources``, at most one image per choice is
    counted.
    """
    if not _thoughts_requested(request_sources):
        return sum(image_counts)
    if any(count > 1 for count in image_counts):
        logger.debug("Gemini thoughts were requested and LiteLLM does not mark thought images; "
                     "counting one image per choice")
    return sum(1 for count in image_counts if count)


def response_image_count(response, *request_sources):
    choices = getattr(response, "choices", None) or ()
    return counted_images([image_count(choice, "message") for choice in choices], *request_sources)


def _image_output_token_count(usage):
    tokens = _field(_field(usage, "completion_tokens_details"), "image_tokens")
    return tokens if isinstance(tokens, int) and tokens > 0 else 0


def gemini_image_output(upstream_provider, generated_images, usage):
    """The call's Gemini image output, or None when its record stays chat only."""
    if upstream_provider not in GEMINI_UPSTREAMS or not generated_images:
        return None
    image_tokens = _image_output_token_count(usage)
    if not image_tokens:
        logger.debug("LiteLLM reported %d Gemini image(s) without their output tokens; recording the call as chat "
                     "only, so the image is not billed twice", generated_images)
        return None
    return ImageOutput(generated_images, image_tokens)


def bare_model(model):
    model = str(model or "")
    for prefix in GEMINI_ROUTE_PREFIXES:
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def _image_call(chat_payload, image_output):
    return image_call_fields(
        image_transaction_id(chat_payload), bare_model(chat_payload["model"]), image_output,
        chat_payload["request_time"], chat_payload["response_time"], chat_payload["request_duration"],
    )


def image_record(chat_payload, image_output, usage_metadata, middleware_source):
    """The image record that goes with ``chat_payload``, attributed from ``usage_metadata``."""
    return image_record_args(
        **_image_call(chat_payload, image_output),
        usage_metadata=usage_metadata,
        subscriber=chat_payload.get("subscriber") or {},
        middleware_source=middleware_source,
    )


def gateway_image_record(chat_payload, extra_body, image_output):
    """The image record a gateway sends beside ``chat_payload``, attributed exactly as that chat record."""
    record = image_call_args(**_image_call(chat_payload, image_output),
                             middleware_source=chat_payload["middleware_source"])
    record.update({
        field: chat_payload[field] for field in REQUEST_ATTRIBUTION_FIELDS
        if chat_payload.get(field) is not None
    })
    if extra_body is not None:
        record["extra_body"] = extra_body
    return record
