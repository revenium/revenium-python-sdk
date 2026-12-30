"""Which LiteLLM proxy integration owns metering for this process.

A proxy that enables both the deprecated ``MiddlewareHandler`` callback and
``ReveniumGuardrail`` would meter every call twice: the callback's
``async_log_success_event`` and the guardrail's ``async_post_call_success_hook``
both fire for the same request and both submit a completion row.

The client wrapper (``revenium_middleware.litellm.client``) is the other
double: importing the guardrail or the callback loads it, it patches
``litellm.acompletion`` process-wide, and the proxy router calls that for every
request. It asks ``proxy_meters_request`` per call rather than
``guardrail_owns_metering`` per process, because the same process can also call
LiteLLM outside any proxied request, and some proxied routes the guardrail
never meters (see ``ReveniumGuardrail.meters_request``).

The callback meters every proxied completion while it is listed in one of
LiteLLM's callback lists, so ownership follows that listing rather than the
handler's construction: building the handler (an import or an introspection
that touches ``proxy_handler_instance``) without configuring it claims nothing.
It never metered embeddings (they carry no ``id`` for its transaction id), so
the client wrapper keeps those whatever the callback says.

The guardrail claims ownership at construction time, but only when its
configuration guarantees it runs on *every* proxied request -- ``default_on``
is true and its event hooks include ``post_call``. Under any other
configuration the guardrail is applied per request (or not at all for
post-call), so suppressing the callback could drop metering entirely, and the
callback keeps metering while its deprecation warning names the hazard.

A guardrail that claimed nothing still records every request that names it, so
with no owner the client wrapper asks each configured guardrail
(``_metering_guardrails``) and stands aside for a request one of them records.

Deliberately dependency-free and Python 3.8-compatible: ``middleware.py``
imports it on every supported interpreter, while ``guardrail.py`` is gated to
3.10+ (see its import guard).
"""

import logging
import sys
import threading
from collections.abc import Mapping

logger = logging.getLogger("revenium_middleware.extension")

_lock = threading.Lock()
_owner = None

_CALLBACK_MODULE = "revenium_middleware.litellm.proxy.middleware"
LITELLM_CALLBACK_LISTS = ("callbacks", "success_callback", "_async_success_callback")


def register_metering_guardrail(guardrail):
    """Record that ``guardrail`` meters every proxied request.

    Args:
        guardrail: The ``ReveniumGuardrail`` instance claiming ownership.
    """
    global _owner
    with _lock:
        _owner = guardrail


def reset_metering_owner():
    """Forget the registered owner. For tests and re-configuration only."""
    global _owner
    with _lock:
        _owner = None


def guardrail_owns_metering():
    """True when a guardrail is registered to meter every proxied request."""
    with _lock:
        return _owner is not None


def is_metering_owner(guardrail):
    """True when ``guardrail`` itself is the one registered to meter every proxied request."""
    with _lock:
        return _owner is guardrail


def _metering_guardrails():
    """The guardrails whose hooks may record a proxied call: the registered owner alone, else every configured one."""
    with _lock:
        owner = _owner
    if owner is not None:
        return [owner]
    return list(_configured_guardrails())


def guardrail_meters_request(request_kwargs):
    """True when a guardrail meters the call ``request_kwargs`` makes.

    The registered owner decides alone; with no owner, any configured guardrail
    that meters the call decides it. ``a_guardrail_meters_request`` is the one
    that always asks every configured guardrail.

    Args:
        request_kwargs: The keyword arguments a patched LiteLLM entry point
            (``litellm.acompletion`` and its siblings) was called with.

    Returns:
        False when no guardrail is registered or configured, so a process
        without one keeps metering every direct call through the client wrapper.
    """
    return any(guardrail.meters_request(request_kwargs) for guardrail in _metering_guardrails())


def guardrail_records_success(request_kwargs):
    """True when a guardrail's success hook records a plain answer to this call.

    The registered owner decides alone; with no owner, any configured guardrail
    whose success hook records the answer decides it.

    Args:
        request_kwargs: The keyword arguments a patched LiteLLM entry point
            was called with.

    Returns:
        False when no guardrail is registered or configured, so a process
        without one keeps metering the answer through the client wrapper.
    """
    return any(guardrail.records_success_of(request_kwargs) for guardrail in _metering_guardrails())


def guardrail_records_failure(request_kwargs):
    """True when a guardrail's failure hook will record this call's failure.

    The registered owner decides alone; with no owner, any configured guardrail
    whose failure hook records the failure decides it.

    Args:
        request_kwargs: The keyword arguments a patched LiteLLM entry point
            was called with.

    Returns:
        False when no guardrail is registered or configured, so a process
        without one keeps recording the failure through the client wrapper.
    """
    return any(guardrail.records_failure_of(request_kwargs) for guardrail in _metering_guardrails())


def callback_is_configured():
    """True while the deprecated ``MiddlewareHandler`` is in one of LiteLLM's callback lists.

    Read through ``sys.modules`` so this module imports neither LiteLLM nor
    the callback: when either is not loaded, the callback is not configured.
    """
    litellm = sys.modules.get("litellm")
    handler_class = getattr(sys.modules.get(_CALLBACK_MODULE), "MiddlewareHandler", None)
    if litellm is None or handler_class is None:
        return False
    return any(
        isinstance(callback, handler_class)
        for callbacks in _callback_lists_of(litellm)
        for callback in callbacks
    )


def _callback_lists_of(litellm):
    for name in LITELLM_CALLBACK_LISTS:
        callbacks = getattr(litellm, name, None)
        if isinstance(callbacks, list):
            yield list(callbacks)


def proxy_meters_request(request_kwargs):
    """True when the proxy layer meters the completion call ``request_kwargs`` makes.

    A registered guardrail decides alone, so a call it leaves to the client
    wrapper (a streamed ``/v1/completions``) keeps its only row even when the
    callback is also configured, since the callback then stands down for the
    guardrail. Otherwise the configured callback meters every proxied call, and
    without the callback a configured guardrail meters the calls that name it.

    Args:
        request_kwargs: The keyword arguments a patched LiteLLM completion
            entry point (``litellm.acompletion`` and its siblings) was called with.
    """
    if guardrail_owns_metering():
        return guardrail_meters_request(request_kwargs)
    return _callback_meters(request_kwargs) or _a_guardrail_that_is_not_the_owner_meters(request_kwargs)


def client_wrapper_records_failure_of(request_kwargs):
    """True when the client wrapper records the failure of a completion it leaves to the proxy layer.

    That is a call a guardrail that is not the owner meters but whose failure
    hook skips it, because no Revenium ``pre_call`` hook stamped the request
    (a mode of ``post_call`` only, or ``scan_raw_request``). The callback
    records its own failures. A registered owner's failures stay its own too,
    so one its failure hook skips goes unrecorded, as the guardrail's startup
    warning says.

    Args:
        request_kwargs: The keyword arguments a patched LiteLLM completion
            entry point was called with.
    """
    return _a_guardrail_that_is_not_the_owner_meters(request_kwargs) and not guardrail_records_failure(request_kwargs)


def _a_guardrail_that_is_not_the_owner_meters(request_kwargs):
    """The last step of the proxy layer's order: no registered owner, the callback does not take the call,
    and a configured guardrail meters it."""
    return (
        not guardrail_owns_metering()
        and not _callback_meters(request_kwargs)
        and guardrail_meters_request(request_kwargs)
    )


def _callback_meters(request_kwargs):
    return isinstance(request_kwargs.get("proxy_server_request"), Mapping) and callback_is_configured()


_GUARDRAIL_MODULE = "revenium_middleware.litellm.proxy.guardrail"


def a_guardrail_meters_request(request_kwargs):
    """True when a configured ``ReveniumGuardrail`` runs post-call on the call ``request_kwargs`` makes.

    Unlike ``guardrail_meters_request`` this asks every configured guardrail
    even when one of them is the registered owner, so it also sees a guardrail
    that is not ``default_on`` beside one that is. Read through ``sys.modules`` so
    this module imports neither LiteLLM nor the guardrail, which is gated to
    Python 3.10+.
    """
    return any(guardrail.meters_request(request_kwargs) for guardrail in _configured_guardrails())


def _configured_guardrails():
    """Every ``ReveniumGuardrail`` in one of LiteLLM's callback lists, read through ``sys.modules``."""
    litellm = sys.modules.get("litellm")
    guardrail_class = getattr(sys.modules.get(_GUARDRAIL_MODULE), "ReveniumGuardrail", None)
    if litellm is None or guardrail_class is None:
        return
    for callbacks in _callback_lists_of(litellm):
        for callback in callbacks:
            if isinstance(callback, guardrail_class):
                yield callback
