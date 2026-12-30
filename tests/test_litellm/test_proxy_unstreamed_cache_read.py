"""How an unstreamed gateway call records its cache read: beside the input, inside it, or left as LiteLLM sent it.

The guardrail's post-call hook sees the answer LiteLLM shaped for the caller:
a Responses usage counts the read inside ``input_tokens``, an Anthropic one
beside it, whichever provider served the call. Except in the last test, the
Responses usage is built with LiteLLM's own conversion. Expected counts are
worked by hand.
"""
from unittest.mock import patch

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from litellm.responses.litellm_completion_transformation.transformation import (  # noqa: E402
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.utils import Usage  # noqa: E402

from revenium_middleware.litellm.proxy import _metering_owner, guardrail as gateway_guardrail  # noqa: E402
from revenium_middleware.litellm.proxy.guardrail import ReveniumGuardrail  # noqa: E402
from revenium_middleware.litellm.proxy.middleware import MainRecordUsage  # noqa: E402

from .proxy_hook_harness import (  # noqa: E402
    GuardrailResponse, drive_metering, guardrail_data, make_key_dict, submitted_args,
)

pytestmark = pytest.mark.unit

COUNTS = ("input_token_count", "cache_read_token_count", "cache_creation_token_count", "total_token_count")
CONTRADICTION_WARNING = "Usage counts contradict each other"
# The platform prices these records as sent, so the input leaves the read out.
READ_BESIDE_INPUT = {
    "anthropic": ("anthropic", "claude-haiku-4-5"),
    "bedrock_claude": ("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    "bedrock_nova": ("bedrock", "us.amazon.nova-pro-v1:0"),
    "bedrock_inference_profile": (
        "bedrock", "converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"),
    "bedrock_gpt": ("bedrock", "chat_completions/us.openai.gpt-5.6-luna"),
    "bedrock_grok": ("bedrock", "chat_completions/us.xai.grok-4.7"),
    "bedrock_kimi_in_region": ("bedrock", "chat_completions/moonshotai.kimi-k2.5"),
    "vertex_claude": ("vertex_ai", "claude-haiku-4-5"),
    "azure_claude": ("azure_ai", "claude-haiku-4-5"),
}
# Recorded with the read inside the input.
READ_INSIDE_INPUT = {
    "openai": ("openai", "gpt-4o-mini"),
    "openai_through_responses": ("openai", "responses/gpt-4o-mini"),
    "azure": ("azure", "my-deployment"),
    "azure_own_name": ("azure", "prod-chat"),
    "xai": ("xai", "grok-4"),
    "groq": ("groq", "llama-3.3-70b-versatile"),
    "bedrock_gpt_in_region": ("bedrock", "openai.gpt-5.6-luna"),
    "bedrock_gpt_in_region_with_its_own_row": ("bedrock", "openai.gpt-6-sol"),
    "bedrock_grok_in_region": ("bedrock", "xai.grok-4.6"),
    "bedrock_grok_in_region_chat_completions": ("bedrock", "chat_completions/xai.grok-4.6"),
    "bedrock_mantle_gpt": ("bedrock_mantle", "openai.gpt-5.6-luna"),
    "bedrock_mantle_grok": ("bedrock_mantle", "xai.grok-4.3"),
}
# These stay as LiteLLM sent them.
LEFT_ALONE = {
    "vllm": ("hosted_vllm", "acme-llama"),
    "vllm_through_the_openai_route": ("openai", "acme-llama"),
    "azure_ai_gpt_oss": ("azure_ai", "gpt-oss-120b"),
    "deepseek": ("deepseek", "deepseek-chat"),
    "gemini": ("gemini", "gemini-2.5-flash"),
    "vertex_gemini": ("vertex_ai", "gemini-2.5-flash"),
}


@pytest.fixture
def guardrail():
    _metering_owner.reset_metering_owner()
    yield ReveniumGuardrail(guardrail_name="revenium", event_hook=["pre_call", "post_call"], default_on=True)
    _metering_owner.reset_metering_owner()


@pytest.fixture
def submit():
    with patch("revenium_middleware.litellm.proxy.guardrail.submit_ai_event") as mock, \
            patch("revenium_middleware.litellm.proxy.guardrail.run_async_in_thread", side_effect=drive_metering):
        yield mock


def _litellm_responses_conversion():
    """LiteLLM's chat to Responses usage conversion, which 1.105.7 has only under a private name."""
    name = "transform_chat_completion_usage_to_responses_usage"
    public = getattr(LiteLLMCompletionResponsesConfig, name, None)
    return public or getattr(LiteLLMCompletionResponsesConfig, f"_{name}")


def responses_usage(prompt, read, write, output=30):
    """The Responses usage LiteLLM makes of a prompt count that holds the read and the write."""
    details = {"cached_tokens": read, "cache_creation_tokens": write} if read or write else None
    return _litellm_responses_conversion()(Usage(
        prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output, prompt_tokens_details=details))


def messages_usage(rest, read, write, output=30):
    return {"input_tokens": rest, "output_tokens": output,
            "cache_read_input_tokens": read, "cache_creation_input_tokens": write}


async def recorded(guardrail, submit, upstream, usage, call_type="aresponses"):
    """The counts of the one record sent. A Responses answer also names the deployment, with its route prefix."""
    provider, model = upstream
    names = {"litellm_model_name": f"{provider}/{model}", "custom_llm_provider": provider}
    await guardrail.async_post_call_success_hook(
        data=guardrail_data(model="caller-alias", custom_llm_provider=provider, call_type=call_type,
                            upstream_model=model),
        user_api_key_dict=make_key_dict(),
        response=GuardrailResponse(response_id="resp_1", usage=usage,
                                   hidden_params=names if call_type == "aresponses" else None))
    args = submitted_args(submit)
    return tuple(args[name] for name in COUNTS)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", sorted(READ_BESIDE_INPUT))
@pytest.mark.parametrize("prompt, read, write, expected", [
    (2741, 500, 70, (2171, 500, 70, 2771)),
    (2671, 500, 0, (2171, 500, 0, 2701)),
    (100, 90, 0, (10, 90, 0, 130)),
], ids=["read_and_write", "read", "read_larger_than_the_rest"])
async def test_a_responses_call_reports_its_read_beside_the_input(
        guardrail, submit, host, prompt, read, write, expected):
    usage = responses_usage(prompt, read, write)
    assert await recorded(guardrail, submit, READ_BESIDE_INPUT[host], usage) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("host", sorted(READ_INSIDE_INPUT))
@pytest.mark.parametrize("prompt, read, write, expected", [
    (121, 40, 21, (100, 40, 21, 151)),
    (100, 40, 0, (100, 40, 0, 130)),
], ids=["read_and_write", "read"])
async def test_a_responses_call_reports_its_read_inside_the_input(
        guardrail, submit, host, prompt, read, write, expected):
    usage = responses_usage(prompt, read, write)
    assert await recorded(guardrail, submit, READ_INSIDE_INPUT[host], usage) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("host", sorted(READ_INSIDE_INPUT))
@pytest.mark.parametrize("rest, read, write, expected", [
    (60, 40, 21, (100, 40, 21, 151)),
    (60, 40, 0, (100, 40, 0, 130)),
    (10, 90, 0, (100, 90, 0, 130)),
], ids=["read_and_write", "read", "read_larger_than_the_rest"])
async def test_an_anthropic_shaped_answer_from_another_vendor_puts_the_read_back_into_the_input(
        guardrail, submit, host, rest, read, write, expected):
    usage = messages_usage(rest, read, write)
    assert await recorded(guardrail, submit, READ_INSIDE_INPUT[host], usage, "anthropic_messages") == expected


@pytest.mark.asyncio
async def test_the_provider_is_read_from_litellms_own_call_details_first(guardrail, submit):
    data = guardrail_data(model="caller-alias", custom_llm_provider="openai", call_type="anthropic_messages",
                          upstream_model="gpt-4o-mini")
    data["litellm_params"] = {"custom_llm_provider": "anthropic"}
    await guardrail.async_post_call_success_hook(
        data=data, user_api_key_dict=make_key_dict(),
        response=GuardrailResponse(response_id="msg_1", usage=messages_usage(60, 40, 21)))
    args = submitted_args(submit)
    assert args["provider"] == "OPENAI"
    assert tuple(args[name] for name in COUNTS) == (100, 40, 21, 151)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", sorted({**READ_BESIDE_INPUT, **LEFT_ALONE}))
async def test_any_other_anthropic_shaped_answer_keeps_the_read_out_of_the_input(guardrail, submit, host):
    upstream = {**READ_BESIDE_INPUT, **LEFT_ALONE}[host]
    counts = await recorded(guardrail, submit, upstream, messages_usage(60, 40, 21), "anthropic_messages")
    assert counts == (60, 40, 21, 151)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", sorted(LEFT_ALONE))
async def test_a_responses_call_whose_pricing_is_not_known_keeps_the_read_unreported(guardrail, submit, host):
    counts = await recorded(guardrail, submit, LEFT_ALONE[host], responses_usage(100, 40, 0))
    assert counts == (100, 0, 0, 130)


@pytest.mark.asyncio
@pytest.mark.parametrize("answering_model", ["gpt-oss-120b", "mistral-large", "openai/gpt-4o-mini"])
async def test_a_responses_call_another_model_answered_for_claude_on_azure_keeps_the_read_unreported(
        guardrail, submit, answering_model):
    names = {"litellm_model_name": "azure_ai/claude-haiku-4-5", "custom_llm_provider": "azure_ai"}
    await guardrail.async_post_call_success_hook(
        data=guardrail_data(model="caller-alias", custom_llm_provider="azure_ai", call_type="aresponses",
                            upstream_model=answering_model),
        user_api_key_dict=make_key_dict(),
        response=GuardrailResponse(response_id="resp_1", usage=responses_usage(100, 40, 0), hidden_params=names))
    args = submitted_args(submit)
    assert tuple(args[name] for name in COUNTS) == (100, 0, 0, 130)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["anthropic", "openai"])
@pytest.mark.parametrize("prompt, write, expected", [
    (2171, 0, (2171, 0, 0, 2201)),
    (2241, 70, (2171, 0, 70, 2271)),
], ids=["no_cache", "write_only"])
async def test_a_responses_call_that_read_nothing_is_unchanged(guardrail, submit, host, prompt, write, expected):
    upstream = {**READ_BESIDE_INPUT, **READ_INSIDE_INPUT}[host]
    assert await recorded(guardrail, submit, upstream, responses_usage(prompt, 0, write)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["anthropic", "openai"])
async def test_a_read_larger_than_the_input_that_holds_it_is_not_used_and_said_out_loud(
        guardrail, submit, caplog, host):
    upstream = {**READ_BESIDE_INPUT, **READ_INSIDE_INPUT}[host]
    with caplog.at_level("WARNING", logger="revenium_middleware"):
        counts = await recorded(guardrail, submit, upstream, responses_usage(100, 140, 0))
    assert counts == (100, 0, 0, 130)
    assert CONTRADICTION_WARNING in caplog.text


def test_a_read_is_not_added_once_separately_billed_passes_were_taken_out():
    netted = MainRecordUsage(100, 30, 0, 0, {}, netted=True)
    usage = {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40}}
    sources = ({"custom_llm_provider": "anthropic"},)
    assert gateway_guardrail._with_responses_cache_read(netted, usage, sources) is netted
