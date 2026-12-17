"""Every patch-registry key one integration registers and another reads is the key the registering integration
actually records, so ``is_patched`` answers for the wrap that is installed (BACK-4338).

Run in a fresh interpreter: the registry is process-wide and the integrations register their wraps on import.
"""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("openai")
pytest.importorskip("wrapt")

KEYS_PROBE = r"""
import importlib
import json
import revenium_middleware.openai
import revenium_middleware.perplexity
from revenium_middleware._core import patch_keys, patch_registry
from revenium_middleware.litellm.client.integrations import crewai
from revenium_middleware.openai.langchain import _model_call


MODULES = [module for name, module in vars(patch_keys).items() if name.endswith("_MODULE")]


def openai_defines(key):
    path = key.removeprefix(patch_keys.PERPLEXITY_WRAP_PREFIX)
    module = next(module for module in MODULES if path.startswith(module + "."))
    target = importlib.import_module(module)
    for name in path[len(module) + 1:].split("."):
        target = getattr(target, name, None)
    return target is not None


shared = {name: key for name, key in vars(patch_keys).items() if name.endswith("_PATCH") and openai_defines(key)}
read_elsewhere = {
    "langchain openai": _model_call._CAP_CHECKING_WRAPS["openai"][0],
    "langchain perplexity": _model_call._CAP_CHECKING_WRAPS["perplexity"][0],
    "crewai openai": crewai._NATIVE_LLM_MIDDLEWARE["OpenAICompletion"][0],
}
print(json.dumps({
    "shared keys unregistered": sorted(name for name, key in shared.items() if not patch_registry.is_patched(key)),
    "read keys unregistered": sorted(name for name, key in read_elsewhere.items()
                                     if not patch_registry.is_patched(key)),
    "shared": len(shared),
}))
"""


def test_every_shared_patch_key_is_one_the_openai_and_perplexity_integrations_register():
    env = {**os.environ, "REVENIUM_METERING_API_KEY": "hak_stub_patch_keys",
           "REVENIUM_METERING_BASE_URL": "http://127.0.0.1:9"}
    completed = subprocess.run([sys.executable, "-c", KEYS_PROBE], capture_output=True, text=True, env=env,
                               timeout=120)

    assert completed.returncode == 0, completed.stderr[-4000:]
    outcome = json.loads(completed.stdout.strip().splitlines()[-1])
    assert outcome["shared"] > 0
    assert (outcome["shared keys unregistered"], outcome["read keys unregistered"]) == ([], [])
