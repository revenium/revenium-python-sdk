"""The image metering record every integration sends for a generated image, and its idempotency key."""

import hashlib
from typing import Any, Dict, Optional

from revenium_middleware._core import trace_fields
from revenium_middleware._core.context import _MAX_IDEMPOTENCY_KEY_LENGTH
from revenium_middleware._core.fields import (
    extract_agentic_job_fields,
    extract_media_lineage_fields,
    extract_service_tier_fields,
    merge_extra_body,
)
from revenium_middleware._core.metadata_args import common_metadata_args


def image_idempotency_key(main_key: str) -> str:
    """The key of the image record that goes with the record sent under ``main_key``."""
    derived = f"{main_key}-image"
    if len(derived) <= _MAX_IDEMPOTENCY_KEY_LENGTH:
        return derived
    return f"{hashlib.sha256(main_key.encode()).hexdigest()}-image"


def image_call_args(
    transaction_id: str,
    model: str,
    requested_image_count: int,
    actual_image_count: int,
    request_time: str,
    response_time: str,
    request_duration: int,
    provider: str = "Google",
    model_source: str = "GOOGLE",
    operation_subtype: str = "generation",
    resolution: Optional[str] = None,
    quality: Optional[str] = None,
    style: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    *,
    middleware_source: str,
) -> Dict[str, Any]:
    """The fields of an image metering record that describe the call itself, with no attribution.

    ``middleware_source`` is the integration that sends the record, the same
    one its chat record names.
    """
    image_args = {
        "model": model,
        "provider": provider,
        "model_source": model_source,
        "request_time": request_time,
        "response_time": response_time,
        "request_duration": int(request_duration),
        "transaction_id": transaction_id,
        "requested_image_count": requested_image_count,
        "actual_image_count": actual_image_count,
        "operation_subtype": operation_subtype,
        "middleware_source": middleware_source,
    }

    if resolution:
        image_args["resolution"] = resolution
    if quality:
        image_args["quality"] = quality
    if style:
        image_args["style"] = style
    if aspect_ratio:
        image_args["aspect_ratio"] = aspect_ratio
    return image_args


def image_record_args(
    transaction_id: str,
    model: str,
    requested_image_count: int,
    actual_image_count: int,
    request_time: str,
    response_time: str,
    request_duration: int,
    usage_metadata: Dict[str, Any],
    provider: str = "Google",
    model_source: str = "GOOGLE",
    operation_subtype: str = "generation",
    resolution: Optional[str] = None,
    quality: Optional[str] = None,
    style: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    subscriber: Optional[Dict[str, Any]] = None,
    *,
    middleware_source: str,
) -> Dict[str, Any]:
    """The payload of an image metering record (``/meter/v2/ai/images``).

    The call's own fields (see ``image_call_args``) plus its attribution, read
    from ``usage_metadata`` with the environment as the fallback.
    ``subscriber`` is the customer the call's other record was billed to; when
    given, the image record names the same one (none when it is empty).
    """
    image_args = image_call_args(
        transaction_id, model, requested_image_count, actual_image_count, request_time, response_time,
        request_duration, provider, model_source, operation_subtype, resolution, quality, style, aspect_ratio,
        middleware_source=middleware_source,
    )

    image_args.update(common_metadata_args(usage_metadata))
    if subscriber is not None:
        image_args.pop("subscriber", None)
        if subscriber:
            image_args["subscriber"] = subscriber

    ticket_id = trace_fields.get_ticket_id(usage_metadata)
    if ticket_id:
        image_args["ticket_id"] = ticket_id

    agent_version = trace_fields.get_agent_version(usage_metadata)
    if agent_version:
        image_args["agent_version"] = agent_version

    # Media lineage fields (source attribution for edit-and-regenerate flows)
    image_args.update(extract_media_lineage_fields(usage_metadata))
    # Service tier and pricing fields
    image_args.update(extract_service_tier_fields(usage_metadata, "image"))

    agentic_fields = extract_agentic_job_fields(usage_metadata)
    extra_body = merge_extra_body(image_args.get("extra_body"), agentic_fields)
    if extra_body:
        image_args["extra_body"] = extra_body

    return image_args
