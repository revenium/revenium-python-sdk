"""Which LiteLLM upstreams are recorded with the cache read inside the input, and how a Responses read is handled."""
import importlib.util
import sys
from types import SimpleNamespace

import pytest

from revenium_middleware._core.cache_tokens import (
    platform_takes_out_the_read,
    responses_cache_read_tokens,
    responses_read_can_be_reported,
)

pytestmark = pytest.mark.unit
requires_litellm = pytest.mark.skipif(
    importlib.util.find_spec("litellm") is None, reason="asks the real LiteLLM routing")

PRICE_LIST = {
    "gpt-4o-mini": {"litellm_provider": "openai"},
    "openai/acme-priced": {"litellm_provider": "openai"},
    "claude-haiku-4-5": {"litellm_provider": "anthropic"},
}


@pytest.fixture
def price_list(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(model_cost=PRICE_LIST))


@pytest.fixture
def without_litellm(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)


def served_by(provider, model):
    return {"custom_llm_provider": provider, "model": model}


@pytest.mark.parametrize("sources", [
    pytest.param((served_by("openai", "gpt-4o-mini"),), id="openai"),
    pytest.param((served_by("openai", "openai/responses/gpt-4o-mini"),), id="openai-with-route-prefixes"),
    pytest.param(({"call_type": "anthropic_messages"}, served_by("openai", "gpt-4o-mini")),
                 id="provider-on-a-later-source"),
    pytest.param((served_by("azure", "prod-chat"),), id="azure-deployment-with-its-own-name"),
    pytest.param((served_by("xai", "grok-4.5"),), id="xai"),
    pytest.param((served_by("groq", "openai/gpt-oss-120b"),), id="groq"),
    pytest.param((served_by("XAI", "grok-4.5"),), id="upper-case-provider"),
    pytest.param((served_by("bedrock", "openai.gpt-5.6-luna"),), id="in-region-gpt-on-bedrock"),
    pytest.param((served_by("bedrock", "converse/xai.grok-4.6"),), id="in-region-grok-on-bedrock-converse"),
    pytest.param((served_by("bedrock_mantle", "openai.gpt-5.6-luna"),), id="gpt-on-mantle"),
    pytest.param((served_by("bedrock_mantle", "xai.grok-4.3"),), id="grok-on-mantle"),
])
def test_the_input_must_hold_the_read(price_list, sources):
    assert platform_takes_out_the_read(*sources) is True


@pytest.mark.parametrize("sources", [
    pytest.param((), id="no-source"),
    pytest.param(({"model": "gpt-4o-mini"},), id="no-provider"),
    pytest.param(({"custom_llm_provider": "openai"},), id="no-model"),
    pytest.param((served_by("openai", "acme-llama"),), id="self-hosted-behind-the-openai-route"),
    pytest.param((served_by("openai", "openai/acme-priced"),), id="self-hosted-with-an-operator-price"),
    pytest.param((served_by("openai", "claude-haiku-4-5"),), id="another-vendors-name"),
    pytest.param((served_by("hosted_vllm", "gpt-4o-mini"),), id="vllm"),
    pytest.param((served_by("gemini", "gemini-2.5-flash"),), id="gemini"),
    pytest.param((served_by("vertex_ai", "gemini-2.5-flash"),), id="vertex-gemini"),
    pytest.param((served_by("bedrock", "us.openai.gpt-5.6-luna"),), id="cross-region-openai-on-bedrock"),
    pytest.param((served_by("bedrock", "global.xai.grok-4.7"),), id="cross-region-grok-on-bedrock"),
    pytest.param((served_by("bedrock", "moonshotai.kimi-k2.5"),), id="another-vendor-in-region"),
    pytest.param((served_by("bedrock_mantle", "anthropic.claude-haiku-4-5"),), id="claude-on-mantle"),
    pytest.param((served_by("anthropic", "claude-haiku-4-5"),), id="anthropic"),
])
def test_the_input_is_not_known_to_need_the_read(price_list, sources):
    assert platform_takes_out_the_read(*sources) is False


@pytest.mark.parametrize("provider, expected", [("openai", False), ("azure", True)])
def test_only_openai_needs_litellms_price_list(without_litellm, provider, expected):
    assert platform_takes_out_the_read(served_by(provider, "gpt-4o-mini")) is expected


@pytest.mark.parametrize("model, expected", [
    pytest.param("chat_completions/xai.grok-4.6", True, id="grok-in-region"),
    pytest.param("chat_completions/XAI.grok-4.6", True, id="grok-in-region-upper-case"),
    pytest.param("converse/openai.gpt-5.6-luna", True, id="gpt-in-region"),
    pytest.param("chat_completions/us.xai.grok-4.7", True, id="grok-cross-region"),
    pytest.param("chat_completions/global.openai.gpt-5.6-luna", True, id="gpt-cross-region"),
])
@requires_litellm
def test_the_responses_read_on_bedrock_is_reported_for_every_gpt_and_grok_id(model, expected):
    assert responses_read_can_be_reported(served_by("bedrock", model)) is expected


@pytest.mark.parametrize("details, expected", [
    ({"cached_tokens": 40}, 40),
    (SimpleNamespace(cached_tokens=40), 40),
    ({"cached_tokens": 0}, 0),
    ({"cached_tokens": None}, 0),
    ({"cached_tokens": -40}, 0),
    ({"cached_tokens": "40"}, 0),
    ({}, 0),
    (None, 0),
])
def test_the_read_of_a_responses_usage(details, expected):
    assert responses_cache_read_tokens({"input_tokens": 100, "input_tokens_details": details}) == expected
