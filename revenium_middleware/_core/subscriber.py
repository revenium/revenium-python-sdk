"""
Shared subscriber extraction from usage metadata.

This module provides the canonical implementation of subscriber extraction
shared across all provider middlewares.
"""

import logging

logger = logging.getLogger("revenium_middleware")

_SUBSCRIBER_FIELDS = frozenset({
    "subscriber", "subscriber_id", "subscriber_email", "subscriber_credential_name", "subscriber_credential",
    "credential_alias", "credentialAlias",
})


def without_subscriber(usage_metadata: dict) -> dict:
    """``usage_metadata`` without the fields a record's subscriber is built from, the credential alias included."""
    return {field: value for field, value in usage_metadata.items() if field not in _SUBSCRIBER_FIELDS}


def extract_subscriber_from_metadata(usage_metadata: dict) -> dict:
    """
    Extract subscriber from usage_metadata.

    Supports both nested and flat patterns:
    - Nested: usage_metadata["subscriber"]["id"], ["email"], ["credential"]
    - Flat: usage_metadata["subscriber_id"], ["subscriber_email"], etc.

    Args:
        usage_metadata: Dictionary containing usage metadata

    Returns:
        Dictionary containing subscriber information (id, email, credential)
    """
    subscriber = {}

    # Pattern 1: Nested subscriber object (OpenAI, Ollama, Anthropic non-Bedrock, LiteLLM)
    if "subscriber" in usage_metadata and isinstance(usage_metadata["subscriber"], dict):
        nested = usage_metadata["subscriber"]

        if nested.get("id"):
            subscriber["id"] = nested["id"]
        if nested.get("email"):
            subscriber["email"] = nested["email"]
        if nested.get("credential") and isinstance(nested["credential"], dict):
            subscriber["credential"] = {
                "name": nested["credential"].get("name"),
                "value": nested["credential"].get("value"),
            }

    # Pattern 2: Flat field pattern (Anthropic Bedrock legacy)
    if not subscriber:
        if usage_metadata.get("subscriber_id"):
            subscriber["id"] = usage_metadata["subscriber_id"]
        if usage_metadata.get("subscriber_email"):
            subscriber["email"] = usage_metadata["subscriber_email"]
        if usage_metadata.get("subscriber_credential_name") or usage_metadata.get("subscriber_credential"):
            subscriber["credential"] = {
                "name": usage_metadata.get("subscriber_credential_name"),
                "value": usage_metadata.get("subscriber_credential"),
            }

    return subscriber


def subscriber_with_credential_alias(subscriber, credential_alias):
    """
    Return the subscriber to send, carrying the credential alias as its credential name.

    Revenium stores a credential's name only at ``subscriber.credential.name``,
    so the alias travels there. Revenium looks a credential up by that name
    before it looks at the subscriber id or email, so the alias is never sent
    on a subscriber that carries an id or email: each subscriber keeps its own
    credential. A credential the caller named or gave a value for wins over the
    alias. The caller's dicts are never modified.

    Args:
        subscriber: The subscriber as given (a dict, NOT_GIVEN or None)
        credential_alias: The alias; anything other than a non-blank str is ignored

    Returns:
        The subscriber unchanged when there is no usable alias, the subscriber
        has a non-blank id or email, the credential is already named or valued,
        or the caller's subscriber or credential is not a dict; otherwise a copy
        whose credential name is the stripped alias.
    """
    if not isinstance(credential_alias, str) or not credential_alias.strip():
        return subscriber
    alias = credential_alias.strip()

    if _is_absent(subscriber):
        return {"credential": {"name": alias}}
    if not isinstance(subscriber, dict):
        logger.debug("Credential alias not applied: subscriber is not a dict")
        return subscriber
    if _has_subscriber_identity(subscriber):
        return subscriber

    credential = subscriber.get("credential")
    if credential is None:
        credential = {}
    if not isinstance(credential, dict):
        logger.debug("Credential alias not applied: subscriber credential is not a dict")
        return subscriber
    if credential.get("name") or _is_non_empty_str(credential.get("value")):
        return subscriber

    return {**subscriber, "credential": {**credential, "name": alias}}


def subscriber_with_flat_identity(subscriber, subscriber_email, subscriber_id):
    """
    Return the subscriber to send, carrying a flat subscriber email and id inside it.

    The metering API declares only the nested ``subscriber`` object on the media
    endpoints, so a flat ``subscriber_email`` / ``subscriber_id`` travels as
    ``subscriber.email`` / ``subscriber.id``. A non-blank value already on the
    nested subscriber wins over the flat one. The caller's dicts are never
    modified.

    Args:
        subscriber: The subscriber as given (a dict, NOT_GIVEN or None)
        subscriber_email: The flat email; anything other than a non-blank str is ignored
        subscriber_id: The flat id; anything other than a non-blank str or an int is ignored

    Returns:
        The subscriber unchanged when no flat value is usable or the caller's
        subscriber is not a dict; otherwise a copy with each usable flat value
        filling the key the nested subscriber leaves blank.
    """
    flat_identity = {}
    if _is_non_blank_str(subscriber_email):
        flat_identity["email"] = subscriber_email
    if _is_non_blank_str(subscriber_id) or type(subscriber_id) is int:
        flat_identity["id"] = subscriber_id
    if not flat_identity:
        return subscriber

    if _is_absent(subscriber):
        return flat_identity
    if not isinstance(subscriber, dict):
        logger.debug("Flat subscriber email and id not applied: subscriber is not a dict")
        return subscriber

    missing = {key: value for key, value in flat_identity.items() if not _is_identity(subscriber.get(key))}
    return {**subscriber, **missing}


def _is_non_blank_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _is_absent(subscriber) -> bool:
    # Imported here: the metering client imports this module while its own package is initialising.
    from revenium_middleware._metering._types import NotGiven

    return subscriber is None or isinstance(subscriber, NotGiven)


def _is_non_empty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _has_subscriber_identity(subscriber: dict) -> bool:
    return any(_is_identity(subscriber.get(key)) for key in ("id", "email"))


def _is_identity(value) -> bool:
    if isinstance(value, str):
        return value.strip() != ""
    return value is not None
