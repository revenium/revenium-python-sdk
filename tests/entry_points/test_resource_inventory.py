"""Every public method in a provider resource tree is registered in the manifest or allow-listed with a reason.

Runs on whatever provider versions are installed, so on a provider bump (and in
release-verify, against the versions customers resolve that day) a new public
method that nobody has classified fails here. With REVENIUM_INVENTORY_DRIFT=report,
which CI sets on a pull request that leaves the inventory alone, it is an expected
failure instead, so a provider release does not fail unrelated work.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import types

import pytest
import yaml

from entry_points import resource_tree
from entry_points.instrumented import selected_environment

HERE = pathlib.Path(__file__).parent
INVENTORY = yaml.safe_load((HERE / "resource_inventory.yaml").read_text())["providers"]
MANIFEST_ROW_IDS = {row["id"] for row in yaml.safe_load((HERE / "manifest.yaml").read_text())["rows"]}
SDKS_IN_THIS_ENVIRONMENT = frozenset(selected_environment().provider_sdks)
IMPLEMENTED_HOOKS_REASON = "LangChain callback hook implemented by UnifiedReveniumCallbackHandler"
DRIFT_MODE_VARIABLE = "REVENIUM_INVENTORY_DRIFT"
REPORT_DRIFT = "report"
# scripts/release_verify_ticket.py reads this JUnit property to name the methods in its ticket.
UNCLASSIFIED_PROPERTY = "unclassified_methods"
# One method per root that the walk must reach, so a root that silently yields
# nothing fails instead of passing with an empty unclassified set.
ANCHORS = {
    "openai": {"OpenAI.chat.completions.create", "OpenAI.chat.completions.with_raw_response.create",
               "AsyncOpenAI.responses.with_streaming_response.create"},
    "anthropic": {"Anthropic.messages.create", "AsyncAnthropic.messages.with_raw_response.create"},
    "perplexity": {"Perplexity.chat.completions.create"},
    "google-genai": {"Client.models.generate_content", "Client.aio.models.generate_content"},
    "ollama": {"Client.chat", "AsyncClient.chat", "ollama.chat"},
    "litellm": {"litellm.completion", "litellm.acreate", "litellm.anthropic_interface.messages.acreate"},
    "fal": {"SyncClient.run", "AsyncClient.run", "SyncRequestHandle.get", "fal_client.run"},
    "vertex": {"generative_models.GenerativeModel.generate_content",
               "generative_models.ChatSession.send_message",
               "preview.generative_models.GenerativeModel.generate_content_async",
               "language_models.TextGenerationModel.predict",
               "language_models.TextEmbeddingModel.get_embeddings",
               "vision_models.ImageCaptioningModel.get_captions",
               "preview.vision_models.ImageCaptioningModel.get_captions",
               "batch_prediction.BatchPredictionJob.submit",
               "tuning.sft.train",
               "preview.caching.CachedContent.create"},
    "bedrock": {"bedrock-runtime.invoke_model", "bedrock-runtime.converse"},
    "langchain": {"AsyncCallbackHandler.on_llm_end"},
    "griptape": {"BasePromptDriver.run", "OpenAiChatPromptDriver.try_run", "OpenAiEmbeddingDriver.try_embed_chunk"},
}


def _registered(provider):
    return set(INVENTORY[provider]["registered"])


def _allowed(provider):
    return {method for group in INVENTORY[provider]["allowed"] for method in group["methods"]}


def _mirror_base(method):
    for mirror in resource_tree.RAW_RESPONSE_MIRRORS:
        segment = f".{mirror}."
        if segment in method:
            return method.replace(segment, ".", 1)
    return None


def _classified(method, registered, allowed):
    if method in registered or method in allowed:
        return True
    # A raw or streaming-response form reaches the same endpoint as its base, so an
    # allowed base covers it. A registered base does not: its raw form is a separate
    # code path through the wrap, and must be named with the rows that execute it.
    return _mirror_base(method) in allowed


def unclassified(provider):
    registered, allowed = _registered(provider), _allowed(provider)
    return {method for method in resource_tree.public_methods(provider)
            if not _classified(method, registered, allowed)}


def _installed(provider):
    package, _roots = resource_tree.PROVIDERS[provider]
    if provider in resource_tree.PACKAGES_FOUND_BY_IMPORT:
        return importlib.util.find_spec(package) is not None
    return package in SDKS_IN_THIS_ENVIRONMENT


def _provider_param(provider):
    marks = [] if _installed(provider) else [pytest.mark.skip(reason=f"{provider} is not installed in this environment")]
    return pytest.param(provider, id=provider, marks=marks)


PROVIDER_PARAMS = [_provider_param(provider) for provider in resource_tree.PROVIDERS]


def _require(provider):
    if not _installed(provider):
        pytest.skip(f"{provider} is not installed in this environment")


def _drift_message(provider, missing):
    return (
        f"{len(missing)} public {provider} method(s) are neither registered nor allow-listed in "
        f"tests/entry_points/resource_inventory.yaml. Add each one to `registered` with the manifest rows "
        f"that execute it, or to an `allowed` group whose reason fits: {missing}"
    )


@pytest.mark.parametrize("provider", PROVIDER_PARAMS)
def test_every_public_method_is_registered_or_allowed(provider, record_property):
    missing = sorted(unclassified(provider))
    if missing and not any(method.endswith(resource_tree.TRUNCATED) for method in missing):
        record_property(UNCLASSIFIED_PROPERTY, json.dumps(missing))
        # Release-verify installs only the SDKs instrumented.py lists, so a provider found by
        # import has no ticket behind it and must keep failing here.
        if (os.environ.get(DRIFT_MODE_VARIABLE) == REPORT_DRIFT
                and provider not in resource_tree.PACKAGES_FOUND_BY_IMPORT):
            pytest.xfail(f"Reported, not failed, on a pull request that leaves the inventory alone; "
                         f"release-verify files a ticket for it. {_drift_message(provider, missing)}")
    assert missing == [], _drift_message(provider, missing)


@pytest.mark.parametrize("provider", PROVIDER_PARAMS)
def test_the_walk_reaches_the_registered_entry_points(provider):
    if not _registered(provider):
        pytest.skip(f"{provider} has no registered methods; no manifest row executes it directly")
    assert resource_tree.public_methods(provider) & _registered(provider)


@pytest.mark.parametrize("provider", PROVIDER_PARAMS)
def test_the_walk_reaches_every_root(provider):
    assert ANCHORS[provider] - resource_tree.public_methods(provider) == set()


def test_every_wrapped_sdk_and_framework_has_anchors():
    assert set(ANCHORS) == set(resource_tree.PROVIDERS)


def _add_unclassified_openai_method(monkeypatch):
    _require("openai")
    import openai.resources.embeddings as embeddings
    monkeypatch.setattr(embeddings.Embeddings, "brand_new_endpoint", lambda self: None, raising=False)


def _run_inventory_check(provider):
    recorded = {}
    try:
        test_every_public_method_is_registered_or_allowed(provider, recorded.__setitem__)
    except (AssertionError, pytest.xfail.Exception) as outcome:
        return outcome, recorded
    return None, recorded


def test_an_unclassified_method_fails_when_no_drift_mode_is_set(monkeypatch):
    monkeypatch.delenv(DRIFT_MODE_VARIABLE, raising=False)
    _add_unclassified_openai_method(monkeypatch)
    outcome, _ = _run_inventory_check("openai")
    assert isinstance(outcome, AssertionError)
    assert "OpenAI.embeddings.brand_new_endpoint" in str(outcome)


def test_report_mode_turns_an_unclassified_method_into_an_expected_failure(monkeypatch):
    monkeypatch.setenv(DRIFT_MODE_VARIABLE, REPORT_DRIFT)
    _add_unclassified_openai_method(monkeypatch)
    outcome, _ = _run_inventory_check("openai")
    assert isinstance(outcome, pytest.xfail.Exception)
    assert "OpenAI.embeddings.brand_new_endpoint" in str(outcome)
    assert "resource_inventory.yaml" in str(outcome)


def test_a_drift_mode_other_than_report_still_fails(monkeypatch):
    monkeypatch.setenv(DRIFT_MODE_VARIABLE, "warn")
    _add_unclassified_openai_method(monkeypatch)
    outcome, _ = _run_inventory_check("openai")
    assert isinstance(outcome, AssertionError)


def test_report_mode_still_fails_a_walk_that_hit_its_depth_limit(monkeypatch):
    monkeypatch.setenv(DRIFT_MODE_VARIABLE, REPORT_DRIFT)
    _require("openai")
    monkeypatch.setattr(resource_tree, "MAX_DEPTH", 1)
    outcome, recorded = _run_inventory_check("openai")
    assert isinstance(outcome, AssertionError)
    assert recorded == {}


def test_report_mode_still_fails_a_provider_release_verify_does_not_install(monkeypatch):
    monkeypatch.setenv(DRIFT_MODE_VARIABLE, REPORT_DRIFT)
    _require("langchain")
    from langchain_core.callbacks.base import AsyncCallbackHandler
    monkeypatch.setattr(AsyncCallbackHandler, "on_brand_new_event", lambda self: None, raising=False)
    outcome, _ = _run_inventory_check("langchain")
    assert isinstance(outcome, AssertionError)
    assert "AsyncCallbackHandler.on_brand_new_event" in str(outcome)


def test_unclassified_methods_are_recorded_for_the_release_verify_ticket(monkeypatch):
    monkeypatch.delenv(DRIFT_MODE_VARIABLE, raising=False)
    _add_unclassified_openai_method(monkeypatch)
    _, recorded = _run_inventory_check("openai")
    assert "OpenAI.embeddings.brand_new_endpoint" in json.loads(recorded[UNCLASSIFIED_PROPERTY])


def _newly_unclassified(monkeypatch, provider, owner, name):
    # Measured against what is already unclassified, so a provider release that
    # drifted today does not fail these controls on every pull request.
    already = unclassified(provider)
    monkeypatch.setattr(owner, name, lambda self: None, raising=False)
    return unclassified(provider) - already


def test_a_new_public_method_fails_the_inventory(monkeypatch):
    _require("openai")
    import openai.resources.embeddings as embeddings
    assert _newly_unclassified(monkeypatch, "openai", embeddings.Embeddings, "brand_new_endpoint") == {
        "OpenAI.embeddings.brand_new_endpoint"}


def test_a_new_method_on_the_client_object_fails_the_inventory(monkeypatch):
    _require("openai")
    import openai
    assert _newly_unclassified(monkeypatch, "openai", openai.OpenAI, "brand_new_root_call") == {
        "OpenAI.brand_new_root_call"}


def test_a_subtree_deeper_than_the_walk_limit_fails_the_inventory(monkeypatch):
    _require("openai")
    monkeypatch.setattr(resource_tree, "MAX_DEPTH", 1)
    assert "OpenAI.chat.completions.<truncated>" in unclassified("openai")


def test_a_new_ollama_method_fails_the_inventory(monkeypatch):
    _require("ollama")
    import ollama
    assert _newly_unclassified(monkeypatch, "ollama", ollama.Client, "brand_new_call") == {"Client.brand_new_call"}


def test_a_new_langchain_callback_hook_fails_the_inventory(monkeypatch):
    _require("langchain")
    from langchain_core.callbacks.base import AsyncCallbackHandler
    assert _newly_unclassified(monkeypatch, "langchain", AsyncCallbackHandler, "on_brand_new_event") == {
        "AsyncCallbackHandler.on_brand_new_event"}


def test_a_raw_form_of_a_metered_method_must_be_classified(monkeypatch):
    _require("openai")
    raw_create = "OpenAI.chat.completions.with_raw_response.create"
    monkeypatch.delitem(INVENTORY["openai"]["registered"], raw_create, raising=False)
    assert raw_create in unclassified("openai")


def test_a_raw_form_inherits_an_allowed_base():
    _require("openai")
    raw_images = "OpenAI.images.with_raw_response.generate"
    assert raw_images in resource_tree.public_methods("openai")
    assert raw_images not in unclassified("openai")


def test_a_registry_module_that_lists_no_names_yields_no_lazy_names():
    emptied_registry = types.ModuleType("emptied_registry")
    exec("", vars(emptied_registry))
    assert "__builtins__" in vars(emptied_registry)
    assert resource_tree.names_listed_by(emptied_registry) == frozenset()


def test_a_registry_module_yields_the_names_it_lists_as_tuples_or_mapping_keys():
    registry = types.ModuleType("registry")
    exec("", vars(registry))
    registry.UTILS_NAMES = ("acreate",)
    registry.LITELLM_ATTRIBUTES = {"completion": (".main", "completion")}
    assert resource_tree.names_listed_by(registry) == {"acreate", "completion"}


def test_a_registry_module_yields_the_names_under_each_host_of_a_host_table():
    registry = types.ModuleType("registry")
    exec("", vars(registry))
    registry.LAZY_ATTRIBUTES = {"litellm": {"acreate": (".utils", "acreate")},
                                "litellm.utils": {"token_counter": (".utils", "token_counter")}}
    assert resource_tree.names_listed_by(registry) == {"acreate", "token_counter"}


def test_the_litellm_walk_does_not_depend_on_which_names_were_touched_first():
    _require("litellm")
    import litellm
    lazy_names = resource_tree.litellm_lazy_names()
    assert lazy_names
    for name in lazy_names:
        try:
            getattr(litellm, name)
        except (AttributeError, ImportError):
            pass
    fresh = subprocess.run(
        [sys.executable, "-c",
         "import json; from entry_points import resource_tree; "
         "print(json.dumps(sorted(resource_tree.public_methods('litellm'))))"],
        cwd=HERE.parent, capture_output=True, text=True, check=True,
    )
    assert set(json.loads(fresh.stdout.splitlines()[-1])) == resource_tree.public_methods("litellm")


def test_hooks_the_inventory_says_we_implement_are_implemented():
    _require("langchain")
    from revenium_middleware.openai.langchain.unified_handler import UnifiedReveniumCallbackHandler
    implemented = {method.rpartition(".")[2]
                   for group in INVENTORY["langchain"]["allowed"]
                   if group["reason"].startswith(IMPLEMENTED_HOOKS_REASON)
                   for method in group["methods"]}
    assert implemented
    assert implemented - set(vars(UnifiedReveniumCallbackHandler)) == set()


class TestInventoryFile:
    def test_every_provider_with_a_resource_tree_has_an_inventory(self):
        assert set(INVENTORY) == set(resource_tree.PROVIDERS)

    def test_registered_methods_name_existing_manifest_rows(self):
        for provider, entry in INVENTORY.items():
            for method, row_ids in entry["registered"].items():
                assert row_ids and set(row_ids) <= MANIFEST_ROW_IDS, (provider, method, row_ids)

    def test_every_allowed_group_has_a_reason_and_methods(self):
        for provider, entry in INVENTORY.items():
            for group in entry["allowed"]:
                assert group["reason"].strip() and group["methods"], (provider, group)

    def test_no_method_is_both_registered_and_allowed(self):
        for provider in INVENTORY:
            assert _registered(provider) & _allowed(provider) == set(), provider

    def test_no_method_is_allowed_twice(self):
        for provider, entry in INVENTORY.items():
            methods = [method for group in entry["allowed"] for method in group["methods"]]
            assert len(methods) == len(set(methods)), provider
