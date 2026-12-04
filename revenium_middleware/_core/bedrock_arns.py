"""Bedrock ARNs that do not name their model, and the flag that turns on the
Bedrock transport which looks them up.

Kept apart from ``revenium_middleware.anthropic``, which patches the Anthropic
SDK when imported, so an integration that only needs to recognise these ARNs
or read the flag loads nothing else.
"""
import os
import re
from typing import Any

APPLICATION_PROFILE_ARN = re.compile(
    r"^arn:aws[a-z-]*:bedrock:([a-z0-9-]+):(\d{12}):application-inference-profile/[^/\s]+$"
)
PROVISIONED_MODEL_ARN = re.compile(
    r"^arn:aws[a-z-]*:bedrock:([a-z0-9-]+):(\d{12}):provisioned-model/[^/\s]+$"
)


def is_application_profile_arn(model_id: Any) -> bool:
    return isinstance(model_id, str) and APPLICATION_PROFILE_ARN.match(model_id) is not None


def is_routed_arn(model_id: Any) -> bool:
    """An application inference profile or Provisioned Throughput ARN: one that does not name its model."""
    return is_application_profile_arn(model_id) or (
        isinstance(model_id, str) and PROVISIONED_MODEL_ARN.match(model_id) is not None)


def bedrock_transport_flag_set() -> bool:
    """Re-read the flag on every call: it is also the transport's runtime kill switch."""
    return os.getenv("REVENIUM_BEDROCK_TRANSPORT", "").strip().lower() in ("1", "true")
