"""Bedrock calls whose cache read stays in the input, and the total that proves it is there."""
import importlib.util

import pytest

from revenium_middleware._core.cache_tokens import (
    billable_input_tokens,
    cache_read_the_sdk_takes_out,
    prompt_tokens_fold_cache,
    total_beside_a_kept_read,
)

pytestmark = pytest.mark.unit
requires_litellm = pytest.mark.skipif(
    importlib.util.find_spec("litellm") is None, reason="asks the real LiteLLM routing")


def served_by(provider, model):
    return {"custom_llm_provider": provider, "model": model}


@pytest.mark.parametrize("model", [
    pytest.param("chat_completions/openai.gpt-5.6-luna", id="chat-completions"),
    pytest.param("openai/openai.gpt-5.6-luna", id="openai-route"),
    pytest.param("bedrock/chat_completions/openai.gpt-5.6-luna", id="provider-prefixed"),
    pytest.param("chat_completions/OPENAI.gpt-5.6-luna", id="upper-case"),
    pytest.param("chat_completions/openai.gpt-oss-120b-1:0", id="gpt-oss"),
    pytest.param("chat_completions/xai.grok-4.7", id="grok"),
])
@requires_litellm
def test_an_in_region_id_on_an_openai_shaped_route_keeps_the_read_in_its_input(model):
    sources = served_by("bedrock", model)
    assert billable_input_tokens(
        100, cache_read_the_sdk_takes_out(40, sources), 0, prompt_tokens_fold_cache(sources)) == 100


@pytest.mark.parametrize("provider, model", [
    pytest.param("azure", "prod-chat", id="azure"),
    pytest.param("xai", "grok-4.5", id="xai"),
    pytest.param("groq", "llama-3.3-70b-versatile", id="groq"),
    pytest.param("openai", "gpt-4o-mini", id="openai", marks=requires_litellm),
])
def test_another_provider_behind_an_anthropic_messages_call_type_loses_its_read(provider, model):
    assert cache_read_the_sdk_takes_out(
        40, {"call_type": "anthropic_messages"}, served_by(provider, model)) == 40


@pytest.mark.parametrize("provider", ["bedrock", "bedrock_mantle"])
def test_bedrock_behind_an_anthropic_messages_call_type_keeps_the_read(provider):
    assert cache_read_the_sdk_takes_out(
        40, {"call_type": "anthropic_messages"}, served_by(provider, "openai.gpt-5.4")) == 0


@pytest.mark.parametrize("total, input_tokens, output, read, write, expected", [
    pytest.param(106, 100, 1, 40, 5, 106, id="write-beside-the-input"),
    pytest.param(103, 100, 1, 40, 0, 101, id="reasoning-outside-the-output"),
    pytest.param(101, 80, 1, 20, 20, 81, id="write-equal-to-the-read"),
    pytest.param(0, 100, 1, 40, 0, 101, id="no-total"),
])
def test_the_total_proves_a_kept_read(total, input_tokens, output, read, write, expected):
    assert total_beside_a_kept_read(
        total, input_tokens, output, read, write, served_by("bedrock", "xai.grok-4.7")) == expected


@pytest.mark.parametrize("total, input_tokens, read, provider, model", [
    pytest.param(103, 100, 0, "bedrock", "xai.grok-4.7", id="nothing-read"),
    pytest.param(0, 100, 0, "bedrock", "xai.grok-4.7", id="nothing-read-and-no-total"),
    pytest.param(103, 60, 40, "bedrock", "us.xai.grok-4.7", id="cross-region"),
    pytest.param(103, 100, 40, "xai", "grok-4.5", id="another-provider"),
])
def test_a_total_is_left_alone(total, input_tokens, read, provider, model):
    assert total_beside_a_kept_read(total, input_tokens, 1, read, 0, served_by(provider, model)) == total
