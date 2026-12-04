"""Whether the OpenAI integration may add ``stream_options`` to a streamed request a client sends."""
from collections.abc import Mapping
from typing import Any

from revenium_middleware._core.azure_stream_options import azure_api_version_accepts_stream_options
from revenium_middleware._core.config import is_openai_stream_options_omitted

_API_VERSION_QUERY_KEY = "api-version"


def is_azure_client(client: Any) -> bool:
    import openai

    return isinstance(client, (openai.AzureOpenAI, openai.AsyncAzureOpenAI))


def _api_version_sent(client: Any, request: Mapping) -> str:
    """The api-version the request goes out with: its own ``extra_query`` one, else the client's."""
    extra_query = request.get("extra_query")
    if isinstance(extra_query, Mapping) and extra_query.get(_API_VERSION_QUERY_KEY):
        return str(extra_query[_API_VERSION_QUERY_KEY])
    return str(getattr(client, "_api_version", "") or "")


def server_accepts_stream_options(client: Any, request: Mapping) -> bool:
    """False for an Azure OpenAI request on an api-version that rejects the field."""
    if not is_azure_client(client):
        return True
    return azure_api_version_accepts_stream_options(_api_version_sent(client, request))


def _caller_declined_stream_options(request: Mapping) -> bool:
    return "stream_options" in request and request["stream_options"] is None


def may_add_stream_options(client: Any, request: Mapping) -> bool:
    """Whether ``request``, streamed from ``client``, may carry ``stream_options`` the caller did not write:
    not where the caller passed ``stream_options=None``, not where the server is known to refuse the field,
    and not with ``REVENIUM_OPENAI_OMIT_STREAM_OPTIONS`` on."""
    return (not _caller_declined_stream_options(request)
            and not is_openai_stream_options_omitted()
            and server_accepts_stream_options(client, request))
