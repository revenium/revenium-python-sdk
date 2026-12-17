"""The router of the LiteLLM proxy this process runs, read without importing the proxy."""
import sys

# Read from sys.modules, never imported: only a running LiteLLM proxy has loaded it.
LITELLM_PROXY_SERVER_MODULE = "litellm.proxy.proxy_server"


def running_proxy_router():
    """The running proxy's ``llm_router``, or None outside a proxy or before it loads its config."""
    return getattr(sys.modules.get(LITELLM_PROXY_SERVER_MODULE), "llm_router", None)
