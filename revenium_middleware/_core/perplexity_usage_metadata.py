import copy
import importlib
import logging
from collections.abc import Mapping
from typing import Any, Callable, Dict, Optional, Tuple

from .client_address import client_base_url
from .patch_keys import OPENAI_CHAT_CREATE_PATCH
from .patch_registry import is_patched
from .perplexity_cost import is_on_perplexity_domain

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


def base_url_names_perplexity(base_url: Any) -> bool:
    """Whether this base URL names Perplexity anywhere, host or path. Such a client's requests may reach
    Perplexity, so Revenium metadata is kept off them; whether its calls are metered as Perplexity's is
    ``perplexity_bound_client``'s narrower rule."""
    return base_url is not None and "perplexity" in str(base_url).lower()


def _client_whose_base_url(instance: Any, rule: Callable[[Any], bool]) -> Optional[Any]:
    """The OpenAI client behind ``instance`` when ``rule`` accepts its base URL, else None. Never raises: when
    the base URL cannot be read, the answer is None, so the call is handled as one that does not go to Perplexity."""
    try:
        client = getattr(instance, "_client", None)
        if client and rule(client_base_url(client)):
            return client
    except Exception as e:
        logger.debug("Could not tell whether a call goes to Perplexity, so it is handled as not going there: %s", e)
    return None


def perplexity_bound_client(instance: Any) -> Optional[Any]:
    """The OpenAI client behind ``instance`` when its base URL's host is on Perplexity's domain, else None."""
    return _client_whose_base_url(instance, is_on_perplexity_domain)


def client_naming_perplexity(instance: Any) -> Optional[Any]:
    """The OpenAI client behind ``instance`` when its base URL names Perplexity anywhere, else None."""
    return _client_whose_base_url(instance, base_url_names_perplexity)


def perplexity_integration_meters_url(base_url: Any) -> bool:
    """Whether the Perplexity integration meters a call an OpenAI client at ``base_url`` makes: one on
    Perplexity's domain, or, while the OpenAI integration's chat wrap is not installed to meter it as
    OpenAI's, one that names Perplexity only in a gateway's path or host name."""
    if is_patched(OPENAI_CHAT_CREATE_PATCH):
        return is_on_perplexity_domain(base_url)
    return base_url_names_perplexity(base_url)


def client_the_perplexity_integration_meters(instance: Any) -> Optional[Any]:
    """The OpenAI client behind ``instance`` when ``perplexity_integration_meters_url`` accepts its base URL,
    else None."""
    return _client_whose_base_url(instance, perplexity_integration_meters_url)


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
