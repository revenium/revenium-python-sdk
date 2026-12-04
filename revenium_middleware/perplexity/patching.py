"""Apply a registered wrap so the patch registry reports only wraps that took effect."""
import logging

from revenium_middleware._core.patch_registry import wrap_once
from revenium_middleware._core.perplexity_usage_metadata import model_copy_of, request_to_send

logger = logging.getLogger("revenium_middleware.perplexity")


def wrap_registered(function_path: str, module: str, attribute: str, wrapper) -> bool:
    try:
        return wrap_once(function_path, module, attribute, wrapper)
    except ImportError as e:
        logger.debug("%s is not installed, so %s is not wrapped: %s", module, function_path, e)
        return False
    except AttributeError as e:
        logger.warning(
            "Revenium could not wrap %s, so calls through it will NOT be metered: %s",
            function_path, e,
        )
        return False


def wrap_strip_only(function_path: str, module: str, attribute: str, wrapper) -> bool:
    """Apply a wrap that only removes Revenium metadata from a call the SDK never meters,
    so a release without the class loses nothing worth a warning."""
    try:
        return wrap_once(function_path, module, attribute, wrapper)
    except (ImportError, AttributeError) as e:
        logger.debug("%s is not wrapped: %s", function_path, e)
        return False


def request_strip_wrapper(copy_model, sends_to_perplexity):
    def strip_usage_metadata_from_request(wrapped, instance, args, kwargs):
        args, kwargs = request_to_send(instance, args, kwargs, sends_to_perplexity, copy_model)
        return wrapped(*args, **kwargs)
    return strip_usage_metadata_from_request


def wrap_client_requests(key_namespace: str, client_package: str, sends_to_perplexity) -> None:
    """Remove Revenium metadata at the one method every request of a client goes through,
    so an entry point the SDK does not wrap cannot carry it to Perplexity."""
    wrapper = request_strip_wrapper(model_copy_of(client_package),sends_to_perplexity)
    module = f"{client_package}._base_client"
    for class_name in ("SyncAPIClient", "AsyncAPIClient"):
        wrap_strip_only(f"{key_namespace}{module}.{class_name}.request", module, f"{class_name}.request", wrapper)
