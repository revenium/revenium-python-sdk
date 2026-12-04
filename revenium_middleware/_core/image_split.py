"""How a chat answer that generated Gemini images is split into a chat record and an image record.

Shared by every integration that reads Gemini's image share of the output
tokens, so they take it out of the chat record and send the image record the
same way.
"""

import logging
from typing import Any, Callable, Dict, NamedTuple, Optional

from revenium_middleware._core.exceptions import RedirectedRecordDropped
from revenium_middleware._core.metering import shutdown_event

__all__ = [
    "GOOGLE_IMAGE_PROVIDER",
    "GOOGLE_MODEL_SOURCE",
    "ImageOutput",
    "image_call_fields",
    "image_transaction_id",
    "submit_image_record",
    "without_image_tokens",
]

logger = logging.getLogger("revenium_middleware.extension")

# Google's per-image prices are listed under provider Google; under LITELLM the image prices at 0.
GOOGLE_IMAGE_PROVIDER = "Google"
GOOGLE_MODEL_SOURCE = "GOOGLE"


class ImageOutput(NamedTuple):
    """The images a Gemini answer generated and the output tokens reported for them."""

    image_count: int
    image_tokens: int


def without_image_tokens(token_count, image_output):
    """``token_count`` with the image's output tokens taken out, never below 0."""
    return token_count - min(image_output.image_tokens, token_count)


def image_transaction_id(chat_payload):
    return f"{chat_payload['transaction_id']}-image"


def image_call_fields(transaction_id, model, image_output, request_time, response_time, request_duration):
    """The fields of the image record that bills ``image_output``, timed as its chat record."""
    return {
        "transaction_id": transaction_id,
        "model": model,
        "requested_image_count": image_output.image_count,
        "actual_image_count": image_output.image_count,
        "request_time": request_time,
        "response_time": response_time,
        "request_duration": request_duration,
        "provider": GOOGLE_IMAGE_PROVIDER,
        "model_source": GOOGLE_MODEL_SOURCE,
    }


def submit_image_record(
    submit: Callable[..., Any],
    chat_payload: Dict[str, Any],
    build_record: Callable[[], Dict[str, Any]],
    idempotency_key: Optional[str] = None,
) -> None:
    """Build the image record of ``chat_payload`` and send it through ``submit``; a failure is logged, never raised.

    Without an ``idempotency_key`` the record keys on its own transaction id.
    """
    transaction_id = image_transaction_id(chat_payload)
    try:
        result = submit("image", build_record(), idempotency_key=idempotency_key or transaction_id)
        logger.debug("Image metering call result: %s", result)
    except RedirectedRecordDropped:
        pass
    except Exception as e:
        if not shutdown_event.is_set():
            logger.warning("Error in image metering call for %s: %s", transaction_id, e)
