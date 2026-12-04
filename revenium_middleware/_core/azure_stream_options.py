"""Which Azure OpenAI api-versions accept a streamed request's ``stream_options``."""

# Azure OpenAI rejects stream_options before api-version 2024-09-01-preview; versions start with their
# date, which sorts as a string.
AZURE_STREAM_OPTIONS_SINCE = "2024-09-01"


def azure_api_version_accepts_stream_options(api_version: str) -> bool:
    return api_version[:len(AZURE_STREAM_OPTIONS_SINCE)] >= AZURE_STREAM_OPTIONS_SINCE
