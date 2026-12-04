import copy
import importlib
import logging
from collections.abc import Mapping
from typing import Any, Callable, Dict, Optional, Tuple

from .client_address import client_base_url

logger = logging.getLogger("revenium_middleware")

_OPTIONS_POSITION = 1


def _as_metadata(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def take_usage_metadata(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Remove the caller's Revenium metadata from a Perplexity request and return it.

    It is accepted as a ``usage_metadata`` keyword or inside ``extra_body``;
    neither may reach Perplexity. Where both carry a field, the keyword wins.
    The caller's own ``extra_body`` dict is left unchanged: ``kwargs`` gets a
    copy without the metadata, so a retry with the same dict keeps its attribution.
    """
    top_level = _as_metadata(kwargs.pop("usage_metadata", None))
    from_extra_body: Dict[str, Any] = {}
    extra_body = kwargs.get("extra_body")
    if isinstance(extra_body, dict):
        extra_body = kwargs["extra_body"] = dict(extra_body)
        from_extra_body = _as_metadata(extra_body.pop("usage_metadata", None))
    return {**from_extra_body, **top_level}


def is_perplexity_base_url(base_url: Any) -> bool:
    """Whether a client with this base URL sends its requests to Perplexity."""
    return base_url is not None and "perplexity" in str(base_url).lower()


def perplexity_bound_client(instance: Any) -> Optional[Any]:
    """The OpenAI client behind ``instance`` when its base URL is Perplexity's, else None.

    Never raises: when the base URL cannot be read, the answer is None, so the
    call is handled as one that does not go to Perplexity.
    """
    try:
        client = getattr(instance, "_client", None)
        if client and is_perplexity_base_url(client_base_url(client)):
            return client
    except Exception as e:
        logger.debug("Could not tell whether a call goes to Perplexity, so it is handled as not going there: %s", e)
    return None


def model_copy_of(client_package: str) -> Optional[Callable[[Any], Any]]:
    """The client package's own copy helper for request options, or None when it cannot be loaded."""
    try:
        return importlib.import_module(f"{client_package}._compat").model_copy
    except Exception as e:
        logger.debug("The client's copy helper for request options is not available: %s", e)
        return None


def _copy_options(options: Any, copy_model: Optional[Callable[[Any], Any]]) -> Any:
    if copy_model is not None:
        try:
            return copy_model(options)
        except Exception as e:
            logger.debug("The provider's copy of the request options failed, so a shallow copy is used: %s", e)
    return copy.copy(options)


def without_usage_metadata(options: Any, copy_model: Optional[Callable[[Any], Any]]) -> Any:
    """The request options without Revenium metadata in their extra body, or ``options`` itself when none is there.

    ``extra_json`` is the caller's own ``extra_body`` mapping, so the options are
    copied and given a new dict rather than edited in place.
    """
    extra_json = getattr(options, "extra_json", None)
    if not isinstance(extra_json, Mapping) or "usage_metadata" not in extra_json:
        return options
    stripped = _copy_options(options, copy_model)
    stripped.extra_json = {key: value for key, value in extra_json.items() if key != "usage_metadata"}
    return stripped


def request_without_usage_metadata(
    args: Tuple[Any, ...], kwargs: Dict[str, Any], copy_model: Optional[Callable[[Any], Any]],
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """The arguments of a client's ``request(cast_to, options, ...)`` call with the metadata removed from its options.

    Never raises: when the options cannot be read or copied, the arguments come
    back unchanged and the request goes out as the caller made it.
    """
    try:
        if "options" in kwargs:
            return args, {**kwargs, "options": without_usage_metadata(kwargs["options"], copy_model)}
        if len(args) > _OPTIONS_POSITION:
            options = without_usage_metadata(args[_OPTIONS_POSITION], copy_model)
            return args[:_OPTIONS_POSITION] + (options,) + args[_OPTIONS_POSITION + 1:], kwargs
    except Exception as e:
        logger.debug("Revenium metadata could not be removed from a Perplexity request: %s", e)
    return args, kwargs


def request_to_send(
    client: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any],
    sends_to_perplexity: Callable[[Any], bool], copy_model: Optional[Callable[[Any], Any]],
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """The arguments a client's ``request`` call goes out with: without Revenium metadata when it goes to Perplexity.

    Never raises: when the SDK cannot tell where the request goes, the
    arguments come back unchanged and the request goes out as the caller made it.
    """
    try:
        bound_for_perplexity = sends_to_perplexity(client)
    except Exception as e:
        logger.debug("Could not tell whether a request goes to Perplexity, so it is sent as made: %s", e)
        return args, kwargs
    if bound_for_perplexity:
        return request_without_usage_metadata(args, kwargs, copy_model)
    return args, kwargs
