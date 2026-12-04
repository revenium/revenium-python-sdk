"""The trace, attribution and customer fields every non-completion metering record carries."""

import logging
from typing import Any, Dict

from revenium_middleware._core import trace_fields
from revenium_middleware._core.fields import extract_common_metadata, extract_org_and_product

logger = logging.getLogger("revenium_middleware.extension")


def common_metadata_args(usage_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build common metadata arguments shared across all metering endpoints.

    Extracts trace fields, subscriber data, organization/product names, etc.
    from usage_metadata and environment variables.

    Returns:
        Dictionary of common keyword arguments for metering API calls.
    """
    args = {}

    organization_name, product_name = extract_org_and_product(usage_metadata)
    if organization_name:
        args["organization_name"] = organization_name
    if product_name:
        args["product_name"] = product_name

    meta = extract_common_metadata(usage_metadata)
    if meta["trace_id"]:
        args["trace_id"] = meta["trace_id"]
    if meta["task_type"]:
        args["task_type"] = meta["task_type"]
    if meta["subscription_id"]:
        args["subscription_id"] = meta["subscription_id"]
    if meta["agent"]:
        args["agent"] = meta["agent"]

    # Trace visualization fields
    environment = usage_metadata.get("environment") or trace_fields.get_environment()
    if environment:
        args["environment"] = environment

    region = usage_metadata.get("region") or trace_fields.get_region()
    if region:
        args["region"] = region

    credential_alias = (
        usage_metadata.get("credential_alias") or
        usage_metadata.get("credentialAlias") or
        trace_fields.get_credential_alias()
    )
    if credential_alias:
        args["credential_alias"] = credential_alias

    trace_type = (
        usage_metadata.get("trace_type") or
        usage_metadata.get("traceType") or
        trace_fields.get_trace_type()
    )
    if trace_type:
        if usage_metadata.get("trace_type") or usage_metadata.get("traceType"):
            trace_type = trace_fields.validate_trace_type(trace_type)
        if trace_type:
            args["trace_type"] = trace_type

    trace_name = (
        usage_metadata.get("trace_name") or
        usage_metadata.get("traceName") or
        trace_fields.get_trace_name()
    )
    if trace_name:
        if usage_metadata.get("trace_name") or usage_metadata.get("traceName"):
            trace_name = trace_fields.validate_trace_name(trace_name)
        if trace_name:
            args["trace_name"] = trace_name

    parent_transaction_id = (
        usage_metadata.get("parent_transaction_id") or
        usage_metadata.get("parentTransactionId") or
        trace_fields.get_parent_transaction_id()
    )
    if parent_transaction_id:
        args["parent_transaction_id"] = parent_transaction_id

    transaction_name = trace_fields.get_transaction_name(usage_metadata)
    if transaction_name:
        args["transaction_name"] = transaction_name

    retry_number = trace_fields.get_retry_number(usage_metadata)
    args["retry_number"] = retry_number

    # Subscriber data
    subscriber_data = {}
    flat_keys_used = []
    if "subscriber" in usage_metadata:
        nested_subscriber = usage_metadata["subscriber"]
        if isinstance(nested_subscriber, dict):
            subscriber_data = nested_subscriber.copy()
    else:
        subscriber_id = usage_metadata.get("subscriber_id")
        subscriber_email = usage_metadata.get("subscriber_email")
        credential_name = usage_metadata.get("subscriber_credential_name")
        credential_value = usage_metadata.get("subscriber_credential")
        if subscriber_id:
            subscriber_data["id"] = subscriber_id
            flat_keys_used.append("subscriber_id")
        if subscriber_email:
            subscriber_data["email"] = subscriber_email
            flat_keys_used.append("subscriber_email")
        credential_data = {}
        if credential_name:
            credential_data["name"] = credential_name
            flat_keys_used.append("subscriber_credential_name")
        if credential_value:
            credential_data["value"] = credential_value
            flat_keys_used.append("subscriber_credential")
        if credential_data:
            subscriber_data["credential"] = credential_data
        if flat_keys_used:
            logger.warning(
                f"Flat subscriber keys are deprecated: {flat_keys_used}. "
                "Please use nested 'subscriber' object format."
            )
    if subscriber_data:
        args["subscriber"] = subscriber_data

    return args
