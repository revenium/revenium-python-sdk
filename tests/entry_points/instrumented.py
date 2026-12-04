"""Import the provider SDKs and middleware of one test environment; a missing extra fails the importing test.

``REVENIUM_MATRIX_ENV`` selects the environment. ``vertex`` runs in a venv of
its own (the ``vertex-matrix`` CI job), so its rows can also run on the oldest
google-cloud-aiplatform the ``google-vertex`` extra allows, with the protobuf
release that version needs.
"""
import importlib
import os
from typing import NamedTuple, Tuple

from packaging.version import Version

MATRIX_ENV_VARIABLE = "REVENIUM_MATRIX_ENV"
DEFAULT_ENVIRONMENT = "default"
VERIFY_VERSION_VARIABLE = "REVENIUM_VERIFY_VERSION"


def metered_after_verified_release(row):
    """Whether ``row`` is first metered by a release later than the one under verification."""
    verified = os.environ.get(VERIFY_VERSION_VARIABLE)
    return bool(verified and row.get("since")) and Version(row["since"]) > Version(verified)


class Environment(NamedTuple):
    provider_sdks: Tuple[str, ...]
    middleware_modules: Tuple[str, ...]


ENVIRONMENTS = {
    DEFAULT_ENVIRONMENT: Environment(
        provider_sdks=(
            "openai",
            "anthropic",
            "google.genai",
            "ollama",
            "litellm",
            "fal_client",
            "perplexity",
        ),
        middleware_modules=(
            "revenium_middleware.openai",
            "revenium_middleware.anthropic",
            "revenium_middleware.google.google_ai",
            "revenium_middleware.ollama",
            "revenium_middleware.litellm",
            "revenium_middleware.fal",
            "revenium_middleware.perplexity",
        ),
    ),
    "vertex": Environment(
        provider_sdks=("vertexai",),
        middleware_modules=("revenium_middleware.google.vertex_ai.middleware",),
    ),
}


def selected_environment_name():
    name = os.environ.get(MATRIX_ENV_VARIABLE, DEFAULT_ENVIRONMENT)
    if name not in ENVIRONMENTS:
        raise ValueError(f"{MATRIX_ENV_VARIABLE}={name!r}; expected one of {sorted(ENVIRONMENTS)}")
    return name


def selected_environment():
    return ENVIRONMENTS[selected_environment_name()]


def import_all_middleware():
    environment = selected_environment()
    for module in environment.provider_sdks + environment.middleware_modules:
        importlib.import_module(module)
