"""The provider a proxied request is held to by the spending-cap check.

The guardrail's pre-call hook runs before the proxy's router picks a
deployment, while the request's ``model`` is still the operator's name for a
model group. The provider is read from the deployments that name covers on the
proxy's router, as LiteLLM resolves each of them.
"""
import logging

from revenium_middleware._core.litellm_provider import metered_provider, resolved_litellm_provider, route_prefix
from revenium_middleware._core.litellm_proxy_router import running_proxy_router

logger = logging.getLogger("revenium_middleware.extension")

# LiteLLM's router lays a request's own value for each of these over the
# deployment's when it calls the deployment (``attempt_call`` in
# litellm/router_rust/invoke/endpoints.py on 1.111), so each can move the call
# to another provider.
_REQUEST_ROUTING_KEYS = ("custom_llm_provider", "api_base", "base_url")
_MODEL_SEPARATOR = ","
# LiteLLM's router reads each of these from the request before its own
# settings (``Router.async_function_with_fallbacks``) and serves the call from
# the model groups they name when the requested group fails.
_REQUEST_FALLBACK_KEYS = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
# Each makes the router fail the requested group on purpose, so a fallback
# answers. The proxy refuses them unless the operator allowed them
# (``GATED_MOCK_PARAM_NAMES`` in litellm/proxy/route_llm_request.py).
_FORCED_FALLBACK_KEYS = ("mock_testing_fallbacks", "mock_testing_context_fallbacks",
                         "mock_testing_content_policy_fallbacks")


def _litellm_params(deployment):
    params = deployment.get("litellm_params") if hasattr(deployment, "get") else None
    return params if hasattr(params, "get") else {}


def _provider_label(params):
    """The provider label of a call LiteLLM makes with ``params``, resolved as LiteLLM resolves it.

    None when neither LiteLLM nor ``params`` names a provider, so the call
    stays under every provider-scoped cap.
    """
    model = params.get("model")
    litellm_provider = resolved_litellm_provider(params, model)
    return metered_provider(litellm_provider, model) if litellm_provider else None


def _request_routing(data):
    return {key: data[key] for key in _REQUEST_ROUTING_KEYS if key in data}


def _labels(params, request_routing):
    """The label ``params`` resolve to, and, when the request routes itself, the one its overrides resolve to.

    Both are kept, so the provider is known only when they agree, whether or
    not this LiteLLM honours the request's routing.
    """
    labels = {_provider_label(params)}
    if request_routing:
        labels.add(_provider_label({**params, **request_routing}))
    return labels


def _prefix_label(requested_model):
    prefix = route_prefix(requested_model)
    return metered_provider(prefix, requested_model) if prefix else None


def _deployments(router, requested_model):
    if router is None or not isinstance(requested_model, str):
        return ()
    return router.get_model_list(model_name=requested_model) or ()


def _sends_itself_to_a_fallback(data):
    """Whether the request names model groups of its own to fall back to, or forces a fallback to answer."""
    return any(data.get(key) for key in _REQUEST_FALLBACK_KEYS + _FORCED_FALLBACK_KEYS)


def _bypasses_the_operators_deployments(data, requested_model):
    """Whether LiteLLM's proxy may serve the request from deployments other than the requested model's own: a
    Router built from the caller's ``user_config`` (LiteLLM drops a null one first), each of several models
    a comma-separated ``model`` names (``_route_request_single_attempt`` in litellm/proxy/route_llm_request.py),
    or a fallback the request itself names or forces."""
    names_several_models = isinstance(requested_model, str) and _MODEL_SEPARATOR in requested_model
    return data.get("user_config") is not None or names_several_models or _sends_itself_to_a_fallback(data)


def routed_provider(data):
    """The provider label to check a proxied request's caps under, or None when it is unknown.

    One rule, in one order: the deployments the router holds for the
    requested model, when it holds any; else the provider the requested
    model's route prefix names; else unknown. A request that names its own
    ``custom_llm_provider`` or address is resolved both with and without it.
    The provider is known only when every one of those labels is the same.
    A request that brings its own router config, names several models, or
    names or forces its own fallbacks is unknown. Unknown (None) holds the
    call to every provider-scoped cap, because it may reach a vendor whose cap
    must hold it. The fallbacks the operator configured on the router are not
    read here (BACK-7316).
    """
    requested_model = data.get("model")
    if _bypasses_the_operators_deployments(data, requested_model):
        return None
    request_routing = _request_routing(data)
    try:
        labels = set().union(*(_labels(_litellm_params(deployment), request_routing)
                               for deployment in _deployments(running_proxy_router(), requested_model)))
    except Exception as error:  # noqa: BLE001 - the pre-call hook must neither raise nor weaken a cap
        logger.debug("ReveniumGuardrail: could not read the deployments of the requested model: %s", error)
        return None
    if not labels:
        labels = {_prefix_label(requested_model)}
        if request_routing:
            labels.add(_provider_label({"model": requested_model, **request_routing}))
    return labels.pop() if len(labels) == 1 else None
