"""A cached call costs the same whichever leg reports it (BACK-3334).

Revenium prices ``input_token_count`` at the model's input rate and
``cache_read_token_count`` / ``cache_creation_token_count`` at their own rates,
then adds the three up. LiteLLM's Anthropic conversion reports ``prompt_tokens``
as input + cache read + cache creation (``AnthropicConfig.calculate_usage``,
identical on 1.93.0 and 1.102.0), so a gateway row built on ``prompt_tokens``
paid for every cached token twice: on dev, one Claude Code call recorded
$0.0105 on its own telemetry and $0.0470 through the proxy plugin.

What these tests pin is the parity itself: for one Anthropic usage block, the
proxy's payload must carry the same input and cache counts the direct Anthropic
integration (``revenium_middleware.anthropic.middleware``) meters for it, on
every shape the proxy sees that block in -- the provider's own JSON, LiteLLM's
converted usage, and the assembled totals of a stream.

The measured call is the fixture: input 10, output 235, cache read 31,604,
cache creation 4,910 (dev trace 04f209d6-2d8c-4a4d-aa09-76cac15b151e), so a
regression reproduces the customer's 4.5x directly.
"""
import asyncio
import datetime
import uuid
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import MagicMock, patch

import pytest

from revenium_middleware._core import cache_tokens as cache_tokens_module
from revenium_middleware._core.cache_tokens import billable_input_tokens

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from litellm.llms.anthropic.chat.transformation import AnthropicConfig  # noqa: E402
from litellm.llms.azure_ai.anthropic.transformation import AzureAnthropicConfig  # noqa: E402
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig  # noqa: E402
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig  # noqa: E402
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (  # noqa: E402
    VertexAIAnthropicConfig,
)

from revenium_middleware.litellm.proxy import middleware as deprecated_callback  # noqa: E402
from revenium_middleware.litellm.proxy.guardrail import ReveniumGuardrail  # noqa: E402

from .proxy_hook_harness import (  # noqa: E402
    GuardrailResponse,
    SubscriptableResponse,
    after_pre_call,
    base_kwargs,
    drive_metering,
    guardrail_data,
    make_key_dict,
    make_success_response,
    run_hook,
    submitted_args,
)

ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
NOW = datetime.datetime(2026, 9, 22, 14, 45, 41, tzinfo=datetime.timezone.utc)
LATER = NOW + datetime.timedelta(milliseconds=250)

CACHED_USAGE = {
    "input_tokens": 10,
    "output_tokens": 235,
    "cache_read_input_tokens": 31604,
    "cache_creation_input_tokens": 4910,
}
UNCACHED_USAGE = {"input_tokens": 898, "output_tokens": 11}
ONE_HOUR_USAGE = {
    **CACHED_USAGE,
    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 4910},
}
# Uncached input larger than the cache, so an overlap removed twice (or from a
# count that never held it) shows up as a wrong number rather than as the
# negative result the helper refuses to report.
LARGE_INPUT_USAGE = {
    "input_tokens": 9000,
    "output_tokens": 6,
    "cache_read_input_tokens": 2000,
    "cache_creation_input_tokens": 3000,
    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 3000},
}
TTL_FIELDS = ("cache_creation5m_token_count", "cache_creation1h_token_count")
CONTRADICTION_WARNING = "Usage counts contradict each other"

# The row both legs must agree on. The total is every priced bucket summed,
# which is what Claude Code's own telemetry row carried for this call (36,759)
# and what LiteLLM reports as total_tokens for the same usage.
EXPECTED_INPUT_TOKENS = 10
EXPECTED_OUTPUT_TOKENS = 235
EXPECTED_CACHE_READ_TOKENS = 31604
EXPECTED_CACHE_CREATION_TOKENS = 4910
EXPECTED_TOTAL_TOKENS = 36759

PRICED_FIELDS = (
    "input_token_count",
    "cache_read_token_count",
    "cache_creation_token_count",
)


def anthropic_body(usage, response_id="msg_01Back3334CachedCall"):
    """A non-streamed ``/v1/messages`` body, as the proxy is handed it."""
    return {
        "id": response_id,
        "type": "message",
        "role": "assistant",
        "model": ANTHROPIC_MODEL,
        "content": [{"type": "text", "text": "Metered on the Anthropic route."}],
        "stop_reason": "end_turn",
        "usage": dict(usage),
    }


def anthropic_request(**kwargs):
    """The request dict a guardrail hook gets for a call Anthropic served.

    The upstream's identity rides on the logging object, which is where a live
    litellm 1.102.0 proxy puts it on this route -- nothing else the hook is
    handed on ``/v1/messages`` names a provider at all.
    """
    return guardrail_data(
        stream=False,
        model=ANTHROPIC_MODEL,
        custom_llm_provider="anthropic",
        call_type="anthropic_messages",
        **kwargs,
    )


def converted_usage(usage):
    """The usage LiteLLM hands us once it has converted an Anthropic body.

    Built by the vendor's own entry point rather than by hand, so the fixture
    tracks what LiteLLM actually folds into ``prompt_tokens`` instead of what
    we assume it folds.
    """
    return AnthropicConfig().calculate_usage(dict(usage), None)


def direct_anthropic_payload(usage):
    """What ``revenium_middleware.anthropic.middleware`` meters for one usage block.

    Driven through the real ``create_wrapper``, so this is the integration's
    own answer rather than a restatement of it. ``total_tokens`` is supplied
    because that path reads it off the usage object; the total is asserted
    against the priced buckets rather than against this value, which no
    provider sends.
    """
    from revenium_middleware.anthropic.middleware import create_wrapper

    wrapper = getattr(create_wrapper, "_self_wrapper", create_wrapper)
    response = MagicMock()
    response.id = "msg_direct_anthropic"
    response.model = ANTHROPIC_MODEL
    response.stop_reason = "end_turn"
    response.usage.input_tokens = usage["input_tokens"]
    response.usage.output_tokens = usage["output_tokens"]
    response.usage.cache_read_input_tokens = usage.get("cache_read_input_tokens", 0)
    response.usage.cache_creation_input_tokens = usage.get("cache_creation_input_tokens", 0)
    response.usage.cache_creation = usage.get("cache_creation")
    response.usage.total_tokens = sum(
        value for value in usage.values() if isinstance(value, int)
    )

    with patch("revenium_middleware.anthropic.middleware.submit_ai_event") as submit, \
            patch("revenium_middleware.run_async_in_thread", side_effect=drive_metering):
        wrapper(
            MagicMock(return_value=response),
            None,
            (),
            {"messages": [{"role": "user", "content": "Hello"}], "model": ANTHROPIC_MODEL},
        )
        return submitted_args(submit)


@pytest.fixture
def guardrail():
    from revenium_middleware.litellm.proxy import _metering_owner

    _metering_owner.reset_metering_owner()
    instance = ReveniumGuardrail(
        guardrail_name="revenium", event_hook=["pre_call", "post_call"], default_on=True
    )
    yield instance
    _metering_owner.reset_metering_owner()


@pytest.fixture
def submit():
    with patch("revenium_middleware.litellm.proxy.guardrail.submit_ai_event") as mock, \
            patch("revenium_middleware.litellm.proxy.guardrail.run_async_in_thread",
                  side_effect=drive_metering):
        yield mock


def assert_priced_like_the_direct_integration(args, usage):
    direct = direct_anthropic_payload(usage)
    assert {field: args[field] for field in PRICED_FIELDS} == {
        field: direct[field] for field in PRICED_FIELDS
    }
    assert args["output_token_count"] == direct["output_token_count"]


class TestOneCallIsPricedTheSameOnBothLegs:
    """Each shape the proxy meets a cached Anthropic call in."""

    @pytest.mark.asyncio
    async def test_the_providers_own_json_is_priced_like_the_direct_integration(
        self, guardrail, submit
    ):
        await guardrail.async_post_call_success_hook(
            data=anthropic_request(),
            user_api_key_dict=make_key_dict(),
            response=anthropic_body(CACHED_USAGE),
        )

        args = submitted_args(submit)
        assert_priced_like_the_direct_integration(args, CACHED_USAGE)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS
        assert args["output_token_count"] == EXPECTED_OUTPUT_TOKENS
        assert args["total_token_count"] == EXPECTED_TOTAL_TOKENS

    @pytest.mark.asyncio
    async def test_litellms_converted_usage_is_priced_like_the_direct_integration(
        self, guardrail, submit
    ):
        """The shape that carried the defect: ``prompt_tokens`` is 36,524 here."""
        usage = converted_usage(CACHED_USAGE)
        assert usage.prompt_tokens == (
            EXPECTED_INPUT_TOKENS + EXPECTED_CACHE_READ_TOKENS + EXPECTED_CACHE_CREATION_TOKENS
        )

        await guardrail.async_post_call_success_hook(
            data=anthropic_request(),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-converted", usage=usage),
        )

        args = submitted_args(submit)
        assert_priced_like_the_direct_integration(args, CACHED_USAGE)
        assert args["total_token_count"] == EXPECTED_TOTAL_TOKENS

    @pytest.mark.asyncio
    async def test_an_assembled_stream_is_priced_like_the_direct_integration(
        self, guardrail, submit
    ):
        """The streamed ``/v1/messages`` route meters from the logging event."""
        response = GuardrailResponse(
            response_id="msg_streamed", usage=converted_usage(CACHED_USAGE)
        )
        kwargs = {
            "model": ANTHROPIC_MODEL,
            "call_type": "anthropic_messages",
            "custom_llm_provider": "anthropic",
            "stream": True,
            "litellm_call_id": "litellm-call-id-parity",
            "litellm_params": {
                "metadata": {
                    "headers": {},
                    "hidden_params": {"optional_params": {"stream": True}},
                }
            },
        }

        await guardrail.async_log_success_event(kwargs, response, NOW, LATER)

        args = submitted_args(submit)
        assert args["is_streamed"] is True
        assert_priced_like_the_direct_integration(args, CACHED_USAGE)
        assert args["total_token_count"] == EXPECTED_TOTAL_TOKENS

    @pytest.mark.asyncio
    async def test_a_call_without_cache_tokens_is_priced_exactly_as_before(
        self, guardrail, submit
    ):
        """The 898-token call: both legs already agreed, and still do."""
        await guardrail.async_post_call_success_hook(
            data=anthropic_request(),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(
                response_id="chatcmpl-uncached", usage=converted_usage(UNCACHED_USAGE)
            ),
        )

        args = submitted_args(submit)
        assert args["input_token_count"] == 898
        assert args["output_token_count"] == 11
        assert args["total_token_count"] == 909
        assert args["cache_read_token_count"] == 0
        assert args["cache_creation_token_count"] == 0


@patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering)
@patch.object(deprecated_callback, "get_client", return_value=object())
@patch.object(deprecated_callback, "submit_ai_event")
class TestTheDeprecatedCallbackPricesItTheSameWay:
    """The callback a proxy mid-migration still runs gets the same split.

    It only ever sees LiteLLM's converted usage (see
    ``test_proxy_anthropic_route_metering``), so the conversion fixture is the
    whole of its exposure to this defect.
    """

    def test_converted_usage_is_priced_like_the_direct_integration(
        self, mock_submit, _get_client, _run
    ):
        response = make_success_response(converted_usage(CACHED_USAGE))

        run_hook(deprecated_callback.proxy_handler_instance.async_log_success_event(
            base_kwargs(model=ANTHROPIC_MODEL, custom_llm_provider="anthropic"), response, NOW, LATER
        ))

        args = submitted_args(mock_submit)
        assert_priced_like_the_direct_integration(args, CACHED_USAGE)
        assert args["total_token_count"] == EXPECTED_TOTAL_TOKENS

    def test_a_failed_call_carrying_cached_usage_is_priced_the_same(
        self, mock_submit, _get_client, _run
    ):
        error = RuntimeError("upstream failure")
        error.usage = converted_usage(CACHED_USAGE)

        run_hook(deprecated_callback.proxy_handler_instance.async_log_failure_event(
            base_kwargs(model=ANTHROPIC_MODEL, custom_llm_provider="anthropic"), error, NOW, LATER
        ))

        args = submitted_args(mock_submit)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS
        assert args["cache_read_token_count"] == EXPECTED_CACHE_READ_TOKENS
        assert args["cache_creation_token_count"] == EXPECTED_CACHE_CREATION_TOKENS


class TestOnlyAnAnthropicUpstreamHasItsCacheOverlapRemoved:
    """Who served the call decides the arithmetic -- never the counts.

    The platform removes the overlap itself for the OpenAI-shaped cache pool
    (``AICompletionMetricProcessor.normalizeCacheOverlap``: OPENAI, GROQ, XAI,
    AZURE, GEMINI, decided from the catalog model, not from this row's
    ``provider=LITELLM``), and it expects the stored input count to be gross.
    Subtracting here as well would net those tokens out twice, clamp to zero
    and price the input leg at nothing -- the same class of billing bug as the
    one being fixed, with the sign flipped. Anthropic is deliberately outside
    that set, so the gateway row is the only place its overlap can go.
    """

    OPENAI_CACHED_USAGE = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=50,
        total_tokens=1050,
        prompt_tokens_details=SimpleNamespace(cached_tokens=800, cache_creation_tokens=0),
    )

    @pytest.mark.asyncio
    async def test_an_openai_shaped_row_keeps_its_gross_prompt_count(
        self, guardrail, submit
    ):
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model="gpt-4o", custom_llm_provider="openai"),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(
                response_id="chatcmpl-openai", usage=self.OPENAI_CACHED_USAGE
            ),
        )

        args = submitted_args(submit)
        assert args["input_token_count"] == 1000
        assert args["cache_read_token_count"] == 800
        assert args["cache_creation_token_count"] == 0

    @pytest.mark.asyncio
    async def test_an_event_naming_no_upstream_keeps_its_gross_prompt_count(
        self, guardrail, submit
    ):
        """Unknown is treated as not-Anthropic: the recoverable failure."""
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model="gpt-4o"),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(
                response_id="chatcmpl-unknown", usage=self.OPENAI_CACHED_USAGE
            ),
        )

        assert submitted_args(submit)["input_token_count"] == 1000

    @pytest.mark.asyncio
    async def test_a_caller_cannot_name_the_upstream_from_its_own_request_body(
        self, guardrail, submit
    ):
        """metadata.hidden_params is the caller's JSON on /v1/messages."""
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(
                stream=False,
                model="gpt-4o",
                metadata={"hidden_params": {"custom_llm_provider": "anthropic",
                                             "call_type": "anthropic_messages"}},
            ),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(
                response_id="chatcmpl-spoof", usage=self.OPENAI_CACHED_USAGE
            ),
        )

        assert submitted_args(submit)["input_token_count"] == 1000

    @pytest.mark.asyncio
    async def test_an_anthropic_row_has_its_overlap_removed(self, guardrail, submit):
        await guardrail.async_post_call_success_hook(
            data=anthropic_request(),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(
                response_id="chatcmpl-anthropic", usage=converted_usage(CACHED_USAGE)
            ),
        )

        assert submitted_args(submit)["input_token_count"] == EXPECTED_INPUT_TOKENS

    def test_the_deprecated_callback_keeps_an_openai_shaped_count_gross(self):
        with patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering), \
                patch.object(deprecated_callback, "get_client", return_value=object()), \
                patch.object(deprecated_callback, "submit_ai_event") as mock_submit:
            run_hook(deprecated_callback.proxy_handler_instance.async_log_success_event(
                base_kwargs(model="gpt-4o", custom_llm_provider="openai"),
                make_success_response(self.OPENAI_CACHED_USAGE),
                NOW, LATER,
            ))

            args = submitted_args(mock_submit)
            assert args["input_token_count"] == 1000
            assert args["cache_read_token_count"] == 800

    def test_the_deprecated_callbacks_failure_path_keeps_it_gross_too(self):
        error = RuntimeError("upstream failure")
        error.usage = self.OPENAI_CACHED_USAGE
        with patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering), \
                patch.object(deprecated_callback, "get_client", return_value=object()), \
                patch.object(deprecated_callback, "submit_ai_event") as mock_submit:
            run_hook(deprecated_callback.proxy_handler_instance.async_log_failure_event(
                base_kwargs(model="gpt-4o", custom_llm_provider="openai"), error, NOW, LATER
            ))

            args = submitted_args(mock_submit)
            assert args["input_token_count"] == 1000
            assert args["cache_read_token_count"] == 800

    def test_the_helper_takes_a_folded_count_apart_only_when_told_to(self):
        assert billable_input_tokens(1000, 800, 0, True) == 200
        assert billable_input_tokens(1000, 800, 0, False) == 1000

    @pytest.mark.asyncio
    async def test_anthropics_own_count_is_taken_as_it_stands_beside_its_cache(
        self, guardrail, submit
    ):
        """The raw ``/v1/messages`` body: no prompt count to take anything out of."""
        await guardrail.async_post_call_success_hook(
            data=anthropic_request(),
            user_api_key_dict=make_key_dict(),
            response=anthropic_body({"input_tokens": 100, "output_tokens": 5,
                                     "cache_read_input_tokens": 20,
                                     "cache_creation_input_tokens": 0}),
        )

        args = submitted_args(submit)
        assert args["input_token_count"] == 100
        assert args["cache_read_token_count"] == 20

    @pytest.mark.asyncio
    async def test_contradictory_counts_are_reported_unchanged_and_said_out_loud(
        self, guardrail, submit, caplog
    ):
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=235,
            total_tokens=None,
            cache_read_input_tokens=31604,
            cache_creation_input_tokens=4910,
        )

        with caplog.at_level("WARNING", logger="revenium_middleware"):
            await guardrail.async_post_call_success_hook(
                data=anthropic_request(),
                user_api_key_dict=make_key_dict(),
                response=GuardrailResponse(response_id="chatcmpl-odd", usage=usage),
            )

        args = submitted_args(submit)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS
        assert args["total_token_count"] == EXPECTED_TOTAL_TOKENS
        assert "Usage counts contradict each other" in caplog.text


def ttl_counts(args):
    return {field: args.get(field, "<absent>") for field in TTL_FIELDS}


def assert_split_like_the_direct_integration(args, usage):
    direct = direct_anthropic_payload(usage)
    assert ttl_counts(direct) == {
        "cache_creation5m_token_count": usage["cache_creation"]["ephemeral_5m_input_tokens"],
        "cache_creation1h_token_count": usage["cache_creation"]["ephemeral_1h_input_tokens"],
    }
    assert ttl_counts(args) == ttl_counts(direct)
    assert {field: args[field] for field in PRICED_FIELDS} == {
        field: direct[field] for field in PRICED_FIELDS
    }


def streamed_logging_kwargs():
    return {
        "model": ANTHROPIC_MODEL,
        "call_type": "anthropic_messages",
        "custom_llm_provider": "anthropic",
        "stream": True,
        "litellm_call_id": "litellm-call-id-one-hour",
        "litellm_params": {
            "metadata": {
                "headers": {},
                "hidden_params": {"optional_params": {"stream": True}},
            }
        },
    }


class TestAOneHourWriteIsSplitOnEveryLeg:
    """A one-hour write is priced at the one-hour rate whichever leg reports it (BACK-3992)."""

    @pytest.mark.asyncio
    async def test_the_providers_own_json_carries_the_split(self, guardrail, submit):
        await guardrail.async_post_call_success_hook(
            data=anthropic_request(),
            user_api_key_dict=make_key_dict(),
            response=anthropic_body(ONE_HOUR_USAGE),
        )

        args = submitted_args(submit)
        assert_split_like_the_direct_integration(args, ONE_HOUR_USAGE)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS

    @pytest.mark.asyncio
    async def test_litellms_converted_usage_carries_the_split(self, guardrail, submit):
        await guardrail.async_post_call_success_hook(
            data=anthropic_request(),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(
                response_id="chatcmpl-one-hour", usage=converted_usage(ONE_HOUR_USAGE)
            ),
        )

        args = submitted_args(submit)
        assert_split_like_the_direct_integration(args, ONE_HOUR_USAGE)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS

    @pytest.mark.asyncio
    async def test_an_assembled_stream_carries_the_split(self, guardrail, submit):
        response = GuardrailResponse(
            response_id="msg_streamed_one_hour", usage=converted_usage(ONE_HOUR_USAGE)
        )

        await guardrail.async_log_success_event(streamed_logging_kwargs(), response, NOW, LATER)

        args = submitted_args(submit)
        assert args["is_streamed"] is True
        assert_split_like_the_direct_integration(args, ONE_HOUR_USAGE)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS

    @pytest.mark.asyncio
    async def test_a_failed_gateway_call_sends_no_split(self, guardrail, submit):
        """No usage on the failure hook, so no split is invented for it."""
        await guardrail.async_post_call_failure_hook(
            request_data=after_pre_call(anthropic_request()),
            original_exception=RuntimeError("upstream failure"),
            user_api_key_dict=make_key_dict(),
        )

        args = submitted_args(submit)
        assert args["stop_reason"] == "ERROR"
        for field in TTL_FIELDS:
            assert field not in args

    @pytest.mark.asyncio
    async def test_a_large_uncached_input_is_netted_once_on_the_gateway(
        self, guardrail, submit, caplog
    ):
        with caplog.at_level("WARNING", logger="revenium_middleware"):
            await guardrail.async_post_call_success_hook(
                data=anthropic_request(),
                user_api_key_dict=make_key_dict(),
                response=GuardrailResponse(
                    response_id="chatcmpl-large", usage=converted_usage(LARGE_INPUT_USAGE)
                ),
            )
            await guardrail.async_post_call_success_hook(
                data=anthropic_request(),
                user_api_key_dict=make_key_dict(),
                response=anthropic_body(LARGE_INPUT_USAGE, response_id="msg_large"),
            )

        assert submit.call_count == 2
        for call in submit.call_args_list:
            args = call[0][1]
            assert args["input_token_count"] == 9000
            assert args["cache_read_token_count"] == 2000
            assert args["cache_creation_token_count"] == 3000
            assert ttl_counts(args) == {
                "cache_creation5m_token_count": 0,
                "cache_creation1h_token_count": 3000,
            }
        assert CONTRADICTION_WARNING not in caplog.text

    def test_the_deprecated_callback_carries_the_split(self):
        with patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering), \
                patch.object(deprecated_callback, "get_client", return_value=object()), \
                patch.object(deprecated_callback, "submit_ai_event") as mock_submit:
            run_hook(deprecated_callback.proxy_handler_instance.async_log_success_event(
                base_kwargs(model=ANTHROPIC_MODEL, custom_llm_provider="anthropic"),
                make_success_response(converted_usage(ONE_HOUR_USAGE)),
                NOW, LATER,
            ))

            args = submitted_args(mock_submit)
        assert_split_like_the_direct_integration(args, ONE_HOUR_USAGE)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS

    def test_the_deprecated_callbacks_failure_path_carries_the_split(self):
        error = RuntimeError("upstream failure")
        error.usage = converted_usage(ONE_HOUR_USAGE)
        with patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering), \
                patch.object(deprecated_callback, "get_client", return_value=object()), \
                patch.object(deprecated_callback, "submit_ai_event") as mock_submit:
            run_hook(deprecated_callback.proxy_handler_instance.async_log_failure_event(
                base_kwargs(model=ANTHROPIC_MODEL, custom_llm_provider="anthropic"), error, NOW, LATER
            ))

            args = submitted_args(mock_submit)
        assert_split_like_the_direct_integration(args, ONE_HOUR_USAGE)
        assert args["input_token_count"] == EXPECTED_INPUT_TOKENS

    def test_the_deprecated_callback_nets_a_large_uncached_input_once(self, caplog):
        with patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering), \
                patch.object(deprecated_callback, "get_client", return_value=object()), \
                patch.object(deprecated_callback, "submit_ai_event") as mock_submit, \
                caplog.at_level("WARNING", logger="revenium_middleware"):
            run_hook(deprecated_callback.proxy_handler_instance.async_log_success_event(
                base_kwargs(model=ANTHROPIC_MODEL, custom_llm_provider="anthropic"),
                make_success_response(converted_usage(LARGE_INPUT_USAGE)),
                NOW, LATER,
            ))

            args = submitted_args(mock_submit)
        assert args["input_token_count"] == 9000
        assert ttl_counts(args) == {
            "cache_creation5m_token_count": 0,
            "cache_creation1h_token_count": 3000,
        }
        assert CONTRADICTION_WARNING not in caplog.text


# --- Claude on LiteLLM's Bedrock, Vertex AI and azure_ai routes (BACK-4162, BACK-5800) ---------

BEDROCK_CLAUDE = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
BEDROCK_NOVA = "us.amazon.nova-micro-v1:0"
BEDROCK_NOVA_INVOKE = "invoke/us.amazon.nova-pro-v1:0"
BEDROCK_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
BEDROCK_GPT_OSS = "chat_completions/openai.gpt-oss-120b-1:0"
BEDROCK_MANTLE_ROUTE_GPT = "mantle/openai.gpt-5.5"
BEDROCK_RUNTIME_GPT = "us.openai.gpt-5.6-luna"
MANTLE_PROVIDER = "bedrock_mantle"
MANTLE_CLAUDE = "anthropic.claude-haiku-4-5"
VERTEX_CLAUDE = "claude-haiku-4-5@20251001"
VERTEX_GEMINI = "gemini-2.5-flash-lite"

# Uncached input 12, read 2,000, write 3,000: the same call on every route.
ROUTE_INPUT, ROUTE_READ, ROUTE_WRITE = 12, 2000, 3000


def bedrock_converse_usage(input_tokens=ROUTE_INPUT, cache_read=ROUTE_READ, cache_write=ROUTE_WRITE):
    """LiteLLM's own Converse conversion, as the gateway is handed it."""
    return AmazonConverseConfig().transform_usage({
        "inputTokens": input_tokens,
        "outputTokens": 5,
        "totalTokens": input_tokens + cache_read + cache_write + 5,
        "cacheReadInputTokens": cache_read,
        "cacheWriteInputTokens": cache_write,
    })


def anthropic_shaped_usage(litellm_config):
    return litellm_config().calculate_usage({
        "input_tokens": ROUTE_INPUT,
        "output_tokens": 5,
        "cache_read_input_tokens": ROUTE_READ,
        "cache_creation_input_tokens": ROUTE_WRITE,
    }, None)


def vertex_claude_usage():
    """LiteLLM's own Vertex AI Claude conversion."""
    return anthropic_shaped_usage(VertexAIAnthropicConfig)


def azure_claude_usage():
    """LiteLLM's own conversion for Claude on Microsoft Foundry."""
    return anthropic_shaped_usage(AzureAnthropicConfig)


def vertex_gemini_usage():
    return VertexGeminiConfig._calculate_usage({"usageMetadata": {
        "promptTokenCount": 4911, "candidatesTokenCount": 1, "totalTokenCount": 4912,
        "cachedContentTokenCount": 4084,
    }})


OPENAI_SHAPED_PROMPT = 5012


def openai_shaped_usage(cache_write=0):
    return SimpleNamespace(
        prompt_tokens=OPENAI_SHAPED_PROMPT, completion_tokens=5, total_tokens=OPENAI_SHAPED_PROMPT + 5,
        prompt_tokens_details=SimpleNamespace(cached_tokens=ROUTE_READ, cache_write_tokens=cache_write),
    )


CLAUDE_ROUTES = {
    "azure-claude": ("azure_ai", "claude-haiku-4-5", azure_claude_usage),
    "bedrock-claude": ("bedrock", BEDROCK_CLAUDE, bedrock_converse_usage),
    "vertex-claude": ("vertex_ai", VERTEX_CLAUDE, vertex_claude_usage),
}


def assert_netted(args, read=ROUTE_READ, write=ROUTE_WRITE):
    assert args["input_token_count"] == ROUTE_INPUT
    assert args["cache_read_token_count"] == read
    assert args["cache_creation_token_count"] == write


def priced(args):
    return {field: args[field] for field in PRICED_FIELDS}


def logging_kwargs(provider, model):
    """What a live proxy's logging event carries for a streamed ``/v1/messages`` call,
    the one chat route the guardrail meters from that event (Claude Code's)."""
    return {
        "model": model,
        "call_type": "anthropic_messages",
        "custom_llm_provider": provider,
        "stream": True,
        "litellm_call_id": "litellm-call-id-" + provider,
        "litellm_params": {
            "custom_llm_provider": provider,
            "metadata": {"headers": {}, "hidden_params": {"optional_params": {"stream": True}}},
        },
    }


def callback_success(kwargs, response):
    with patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering), \
            patch.object(deprecated_callback, "get_client", return_value=object()), \
            patch.object(deprecated_callback, "submit_ai_event") as mock_submit:
        run_hook(deprecated_callback.proxy_handler_instance.async_log_success_event(
            kwargs, response, NOW, LATER
        ))
        return submitted_args(mock_submit)


def callback_failure(kwargs, error):
    with patch.object(deprecated_callback, "run_async_in_thread", side_effect=drive_metering), \
            patch.object(deprecated_callback, "get_client", return_value=object()), \
            patch.object(deprecated_callback, "submit_ai_event") as mock_submit:
        run_hook(deprecated_callback.proxy_handler_instance.async_log_failure_event(
            kwargs, error, NOW, LATER
        ))
        return submitted_args(mock_submit)


def without_the_guardrail(submitted):
    """Rows the guardrail sent; afterwards the proxy runs the callback alone,
    since the callback steps aside while a guardrail owns the metering."""
    from revenium_middleware.litellm.proxy import _metering_owner

    _metering_owner.reset_metering_owner()
    return [call[0][1] for call in submitted.call_args_list]


def client_row(provider, model, usage, litellm_model_name=None):
    from revenium_middleware.litellm.client import middleware as client

    response = SimpleNamespace(id="chatcmpl-client", model=model, usage=usage, finish_reason="stop",
                               _hidden_params={"litellm_model_name": litellm_model_name})
    with patch.object(client, "run_async_in_thread", side_effect=drive_metering), \
            patch.object(client, "get_client", return_value=object()), \
            patch.object(client, "submit_ai_event") as mock_submit:
        client.handle_response(response, NOW, {}, False, upstream_provider=provider)
        return submitted_args(mock_submit)


class TestClaudeOnBedrockAndVertexIsNettedOnEveryLeg:
    """Each leg tested here nets a straight Claude call on Bedrock, Vertex AI or ``azure_ai`` like a direct one."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", sorted(CLAUDE_ROUTES))
    @pytest.mark.parametrize("where", ["model_call_details", "litellm_model_name"])
    async def test_the_guardrail_nets_bedrock_and_vertex_claude(self, guardrail, submit, route, where):
        """The non-streamed hook finds the deployment on either LiteLLM-filled source."""
        provider, model, usage = CLAUDE_ROUTES[route]
        in_details = where == "model_call_details"
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model="caller-alias", custom_llm_provider=provider,
                                upstream_model=model if in_details else None),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(
                response_id="chatcmpl-" + route, usage=usage(),
                hidden_params={} if in_details else {"litellm_model_name": provider + "/" + model},
            ),
        )

        assert_netted(submitted_args(submit))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", sorted(CLAUDE_ROUTES))
    async def test_the_guardrails_streamed_hook_nets_bedrock_and_vertex_claude(self, guardrail, submit, route):
        provider, model, usage = CLAUDE_ROUTES[route]
        response = GuardrailResponse(response_id="msg-" + route, usage=usage())

        await guardrail.async_log_success_event(logging_kwargs(provider, model), response, NOW, LATER)

        args = submitted_args(submit)
        assert args["is_streamed"] is True
        assert_netted(args)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider, model", [
        ("bedrock", BEDROCK_CLAUDE), ("bedrock", BEDROCK_ARN), ("vertex_ai", VERTEX_CLAUDE),
        ("azure_ai", "claude-haiku-4-5"),
    ])
    async def test_a_raw_messages_body_is_not_netted_a_second_time(self, guardrail, submit, provider, model):
        """Non-streamed ``/v1/messages`` hands over Anthropic's own count, already net."""
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model=model, custom_llm_provider=provider,
                                call_type="anthropic_messages", upstream_model=model),
            user_api_key_dict=make_key_dict(),
            response=anthropic_body({"input_tokens": ROUTE_INPUT, "output_tokens": 5,
                                     "cache_read_input_tokens": ROUTE_READ,
                                     "cache_creation_input_tokens": ROUTE_WRITE}),
        )

        assert_netted(submitted_args(submit))

    @pytest.mark.asyncio
    async def test_the_guardrail_keeps_claude_gross_when_no_source_names_a_model(self, guardrail, submit):
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model=BEDROCK_CLAUDE, custom_llm_provider="bedrock"),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-no-model", usage=bedrock_converse_usage()),
        )

        args = submitted_args(submit)
        assert args["input_token_count"] == ROUTE_INPUT + ROUTE_READ + ROUTE_WRITE
        assert args["cache_read_token_count"] == ROUTE_READ
        assert args["cache_creation_token_count"] == ROUTE_WRITE

    @pytest.mark.asyncio
    async def test_the_guardrails_failure_hook_nets_bedrock_claude(self, guardrail, submit):
        error = RuntimeError("upstream failure")
        error.usage = bedrock_converse_usage()
        data = guardrail_data(stream=False, model="caller-alias", custom_llm_provider="bedrock",
                              upstream_model=BEDROCK_CLAUDE)

        await guardrail.async_post_call_failure_hook(
            request_data=after_pre_call(data), original_exception=error, user_api_key_dict=make_key_dict(),
        )

        args = submitted_args(submit)
        assert args["stop_reason"] == "ERROR"
        assert_netted(args)

    @pytest.mark.parametrize("route", sorted(CLAUDE_ROUTES))
    def test_the_deprecated_callback_nets_bedrock_and_vertex_claude(self, route):
        provider, model, usage = CLAUDE_ROUTES[route]

        assert_netted(callback_success(base_kwargs(model=model, custom_llm_provider=provider),
                                       make_success_response(usage())))

    @pytest.mark.parametrize("route", sorted(CLAUDE_ROUTES))
    def test_the_deprecated_callbacks_failure_path_nets_bedrock_and_vertex_claude(self, route):
        provider, model, usage = CLAUDE_ROUTES[route]
        error = RuntimeError("upstream failure")
        error.usage = usage()

        assert_netted(callback_failure(base_kwargs(model=model, custom_llm_provider=provider), error))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", sorted(CLAUDE_ROUTES))
    async def test_every_leg_stores_the_same_input_for_the_same_call(self, guardrail, submit, route):
        provider, model, usage = CLAUDE_ROUTES[route]
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model="caller-alias", custom_llm_provider=provider,
                                upstream_model=model),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-parity", usage=usage()),
        )
        await guardrail.async_log_success_event(logging_kwargs(provider, model), GuardrailResponse(
            response_id="msg-parity", usage=usage()), NOW, LATER)

        rows = without_the_guardrail(submit) + [
            callback_success(base_kwargs(model=model, custom_llm_provider=provider), make_success_response(usage())),
            client_row(provider, model, usage(), litellm_model_name=provider + "/" + model),
            client_row(provider, model, usage()),
        ]
        assert len(rows) == 5
        assert [priced(row) for row in rows] == [{
            "input_token_count": ROUTE_INPUT,
            "cache_read_token_count": ROUTE_READ,
            "cache_creation_token_count": ROUTE_WRITE,
        }] * 5

    @pytest.mark.asyncio
    async def test_vertex_gemini_stays_gross_on_every_leg(self, guardrail, submit):
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model="caller-alias", custom_llm_provider="vertex_ai",
                                upstream_model=VERTEX_GEMINI),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-gemini", usage=vertex_gemini_usage(),
                                       hidden_params={"litellm_model_name": "vertex_ai/" + VERTEX_GEMINI}),
        )
        await guardrail.async_log_success_event(logging_kwargs("vertex_ai", VERTEX_GEMINI), GuardrailResponse(
            response_id="msg-gemini", usage=vertex_gemini_usage()), NOW, LATER)

        rows = without_the_guardrail(submit) + [
            callback_success(base_kwargs(model=VERTEX_GEMINI, custom_llm_provider="vertex_ai"),
                             make_success_response(vertex_gemini_usage())),
            client_row("vertex_ai", VERTEX_GEMINI, vertex_gemini_usage()),
        ]
        assert [priced(row) for row in rows] == [{
            "input_token_count": 4911,
            "cache_read_token_count": 4084,
            "cache_creation_token_count": 0,
        }] * 4

    @pytest.mark.asyncio
    async def test_a_caller_alias_naming_claude_does_not_net_a_gemini_deployment(self, guardrail, submit):
        """The alias the caller picked appears in the request, the metadata and a
        non-streamed ``response.model``; only the deployment decides."""
        data = guardrail_data(
            stream=False, model="claude-haiku-alias", custom_llm_provider="vertex_ai",
            upstream_model=VERTEX_GEMINI, metadata={"model_group": "claude-haiku-alias"},
        )
        data["litellm_params"] = {"custom_llm_provider": "vertex_ai",
                                  "metadata": {"model_group": "claude-haiku-alias"}}
        response = GuardrailResponse(response_id="chatcmpl-alias", usage=vertex_gemini_usage(),
                                     hidden_params={"litellm_model_name": "vertex_ai/" + VERTEX_GEMINI})
        response.model = "claude-haiku-alias"

        await guardrail.async_post_call_success_hook(
            data=data, user_api_key_dict=make_key_dict(), response=response,
        )

        args = submitted_args(submit)
        assert args["input_token_count"] == 4911
        assert args["cache_read_token_count"] == 4084

    def test_the_deprecated_callback_does_not_net_a_gemini_deployment_behind_a_claude_alias(self):
        kwargs = base_kwargs(model=VERTEX_GEMINI, custom_llm_provider="vertex_ai")
        kwargs["litellm_params"]["metadata"]["model_group"] = "claude-haiku-alias"
        response = make_success_response(vertex_gemini_usage())
        response.model = "claude-haiku-alias"

        args = callback_success(kwargs, response)

        assert args["input_token_count"] == 4911
        assert args["cache_read_token_count"] == 4084

    @pytest.mark.asyncio
    async def test_a_caller_alias_naming_nova_does_not_net_a_bedrock_mantle_gpt_deployment_in_the_guardrail(
            self, guardrail, submit):
        data = guardrail_data(
            stream=False, model="team-nova", custom_llm_provider="bedrock",
            upstream_model=BEDROCK_MANTLE_ROUTE_GPT, metadata={"model_group": "team-nova"},
        )
        data["litellm_params"] = {"custom_llm_provider": "bedrock", "metadata": {"model_group": "team-nova"}}
        response = GuardrailResponse(response_id="chatcmpl-team-nova", usage=openai_shaped_usage(),
                                     hidden_params={"litellm_model_name": "bedrock/" + BEDROCK_MANTLE_ROUTE_GPT})
        response.model = "team-nova"

        await guardrail.async_post_call_success_hook(
            data=data, user_api_key_dict=make_key_dict(), response=response,
        )

        args = submitted_args(submit)
        assert args["input_token_count"] == OPENAI_SHAPED_PROMPT
        assert args["cache_read_token_count"] == ROUTE_READ

    def test_a_caller_alias_naming_nova_does_not_net_a_bedrock_mantle_gpt_deployment_in_the_callback(self):
        kwargs = base_kwargs(model=BEDROCK_MANTLE_ROUTE_GPT, custom_llm_provider="bedrock")
        kwargs["litellm_params"]["metadata"]["model_group"] = "team-nova"
        response = make_success_response(openai_shaped_usage())
        response.model = "team-nova"

        args = callback_success(kwargs, response)

        assert args["input_token_count"] == OPENAI_SHAPED_PROMPT
        assert args["cache_read_token_count"] == ROUTE_READ

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cache_tokens", [0, None])
    async def test_a_claude_call_without_cache_keeps_its_input(self, guardrail, submit, cache_tokens):
        usage = SimpleNamespace(prompt_tokens=900, completion_tokens=5, total_tokens=905,
                                cache_read_input_tokens=cache_tokens, cache_creation_input_tokens=cache_tokens)
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, custom_llm_provider="bedrock", upstream_model=BEDROCK_CLAUDE),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-uncached-bedrock", usage=usage),
        )

        args = submitted_args(submit)
        assert args["input_token_count"] == 900
        assert args["cache_read_token_count"] == 0
        assert args["cache_creation_token_count"] == 0

    @pytest.mark.asyncio
    async def test_cache_larger_than_a_claude_prompt_is_reported_unchanged(self, guardrail, submit, caplog):
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=None,
                                cache_read_input_tokens=ROUTE_READ, cache_creation_input_tokens=ROUTE_WRITE)

        with caplog.at_level("WARNING", logger="revenium_middleware"):
            await guardrail.async_post_call_success_hook(
                data=guardrail_data(stream=False, custom_llm_provider="vertex_ai", upstream_model=VERTEX_CLAUDE),
                user_api_key_dict=make_key_dict(),
                response=GuardrailResponse(response_id="chatcmpl-odd-vertex", usage=usage),
            )

        args = submitted_args(submit)
        assert args["input_token_count"] == 10
        assert args["cache_read_token_count"] == ROUTE_READ
        assert args["cache_creation_token_count"] == ROUTE_WRITE
        assert CONTRADICTION_WARNING in caplog.text

    @pytest.mark.asyncio
    async def test_a_litellm_that_folds_only_the_read_has_only_the_read_taken_out(
        self, guardrail, submit, monkeypatch
    ):
        """LiteLLM 1.66 to 1.77.x on Converse: 6,000 input, 2,000 read and 4,700 written arrive as 8,000."""
        monkeypatch.setattr(cache_tokens_module, "_installed_litellm_version", lambda: "1.70.0", raising=False)
        usage = SimpleNamespace(prompt_tokens=8000, completion_tokens=5, total_tokens=8005,
                                cache_read_input_tokens=2000, cache_creation_input_tokens=4700)
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, custom_llm_provider="bedrock", upstream_model=BEDROCK_CLAUDE),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-read-only-fold", usage=usage),
        )
        rows = without_the_guardrail(submit) + [callback_success(
            base_kwargs(model=BEDROCK_CLAUDE, custom_llm_provider="bedrock"), make_success_response(usage)
        )]

        assert len(rows) == 2
        for args in rows:
            assert args["input_token_count"] == 6000
            assert args["cache_read_token_count"] == 2000
            assert args["cache_creation_token_count"] == 4700


class TestAnApplicationInferenceProfileArnAndNovaAreNettedOnEveryLeg:
    """LiteLLM counts the cache inside ``prompt_tokens`` for any Bedrock call it builds
    with a folding conversion, whatever the model is called."""

    @pytest.mark.asyncio
    async def test_an_application_inference_profile_arn_is_netted_on_every_leg(self, guardrail, submit):
        usage = bedrock_converse_usage()
        assert usage.prompt_tokens == ROUTE_INPUT + ROUTE_READ + ROUTE_WRITE
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model=BEDROCK_ARN, custom_llm_provider="bedrock",
                                upstream_model=BEDROCK_ARN),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-arn", usage=usage),
        )
        streamed = GuardrailResponse(response_id="msg-arn", usage=bedrock_converse_usage())
        await guardrail.async_log_success_event(logging_kwargs("bedrock", BEDROCK_ARN), streamed, NOW, LATER)
        failure = RuntimeError("upstream failure")
        failure.usage = bedrock_converse_usage()
        error_data = guardrail_data(stream=False, model=BEDROCK_ARN, custom_llm_provider="bedrock",
                                    upstream_model=BEDROCK_ARN)
        await guardrail.async_post_call_failure_hook(
            request_data=after_pre_call(error_data), original_exception=failure,
            user_api_key_dict=make_key_dict(),
        )

        kwargs = base_kwargs(model=BEDROCK_ARN, custom_llm_provider="bedrock")
        callback_error = RuntimeError("upstream failure")
        callback_error.usage = bedrock_converse_usage()
        rows = without_the_guardrail(submit) + [
            callback_success(kwargs, make_success_response(bedrock_converse_usage())),
            callback_failure(kwargs, callback_error),
            client_row("bedrock", BEDROCK_ARN, bedrock_converse_usage(), litellm_model_name="bedrock/" + BEDROCK_ARN),
            client_row("bedrock", BEDROCK_ARN, bedrock_converse_usage()),
        ]
        assert len(rows) == 7
        assert [priced(row) for row in rows] == [{
            "input_token_count": ROUTE_INPUT,
            "cache_read_token_count": ROUTE_READ,
            "cache_creation_token_count": ROUTE_WRITE,
        }] * 7

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [BEDROCK_NOVA, BEDROCK_NOVA_INVOKE])
    async def test_nova_is_netted_on_converse_and_invoke(self, guardrail, submit, model):
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model="caller-alias", custom_llm_provider="bedrock",
                                upstream_model=model),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-nova", usage=bedrock_converse_usage()),
        )

        rows = without_the_guardrail(submit) + [callback_success(
            base_kwargs(model=model, custom_llm_provider="bedrock"),
            make_success_response(bedrock_converse_usage()),
        )]
        assert [priced(row) for row in rows] == [{
            "input_token_count": ROUTE_INPUT,
            "cache_read_token_count": ROUTE_READ,
            "cache_creation_token_count": ROUTE_WRITE,
        }] * 2

    @pytest.mark.asyncio
    async def test_an_openai_shaped_bedrock_route_loses_its_read_and_its_write_once(self, guardrail, submit):
        usage = openai_shaped_usage(cache_write=ROUTE_WRITE)
        await guardrail.async_post_call_success_hook(
            data=guardrail_data(stream=False, model="caller-alias", custom_llm_provider="bedrock",
                                upstream_model=BEDROCK_RUNTIME_GPT),
            user_api_key_dict=make_key_dict(),
            response=GuardrailResponse(response_id="chatcmpl-runtime-gpt", usage=usage),
        )

        rows = without_the_guardrail(submit) + [callback_success(
            base_kwargs(model=BEDROCK_RUNTIME_GPT, custom_llm_provider="bedrock"), make_success_response(usage),
        )]
        for args in rows:
            assert args["input_token_count"] == OPENAI_SHAPED_PROMPT - ROUTE_WRITE - ROUTE_READ
            assert args["cache_read_token_count"] == ROUTE_READ
            assert args["cache_creation_token_count"] == ROUTE_WRITE


# --- LiteLLM's ``bedrock_mantle`` provider and its OpenAI-compatible Bedrock routes (BACK-6110) ---
#
# Counts captured on revenium-python-sdk 0.16.0 with LiteLLM 1.110.2 against real Bedrock.

MANTLE_HIT = {"input_tokens": 25, "output_tokens": 18, "cache_read_input_tokens": 5742}
MANTLE_WRITE = {"input_tokens": 23, "output_tokens": 18, "cache_creation_input_tokens": 5742}
RUNTIME_GPT_PROMPT, RUNTIME_GPT_READ = 4830, 4828
COUNTED_FIELDS = PRICED_FIELDS + ("output_token_count", "total_token_count")


def mantle_claude_usage(reported):
    """Mantle serves Claude on Anthropic's Messages API, which LiteLLM converts with
    ``AnthropicConfig.calculate_usage``; its Mantle config inherits it unchanged."""
    return AnthropicConfig().calculate_usage(dict(reported), None)


def runtime_gpt_usage():
    return SimpleNamespace(
        prompt_tokens=RUNTIME_GPT_PROMPT, completion_tokens=40, total_tokens=RUNTIME_GPT_PROMPT + 40,
        prompt_tokens_details=SimpleNamespace(cached_tokens=RUNTIME_GPT_READ),
    )


async def rows_of_every_integration(guardrail, submit, provider, model, usage, fields=PRICED_FIELDS):
    """The same call as the guardrail's two hooks, the deprecated callback and the client meter it."""
    await guardrail.async_post_call_success_hook(
        data=guardrail_data(stream=False, model="caller-alias", custom_llm_provider=provider,
                            upstream_model=model),
        user_api_key_dict=make_key_dict(),
        response=GuardrailResponse(response_id="chatcmpl-every-integration", usage=usage()),
    )
    await guardrail.async_log_success_event(
        logging_kwargs(provider, model), GuardrailResponse(response_id="msg-every-integration", usage=usage()),
        NOW, LATER,
    )
    rows = without_the_guardrail(submit) + [
        callback_success(base_kwargs(model=model, custom_llm_provider=provider), make_success_response(usage())),
        client_row(provider, model, usage(), litellm_model_name=provider + "/" + model),
    ]
    assert len(rows) == 4
    return [{field: row[field] for field in fields} for row in rows]


class TestClaudeOnTheBedrockMantleProviderIsNettedInEveryIntegration:

    @pytest.mark.asyncio
    async def test_a_cache_hit_is_sent_with_only_its_uncached_input(self, guardrail, submit):
        assert mantle_claude_usage(MANTLE_HIT).prompt_tokens == 5767

        rows = await rows_of_every_integration(
            guardrail, submit, MANTLE_PROVIDER, MANTLE_CLAUDE, lambda: mantle_claude_usage(MANTLE_HIT))

        assert rows == [{
            "input_token_count": 25, "cache_read_token_count": 5742, "cache_creation_token_count": 0,
        }] * 4

    @pytest.mark.asyncio
    async def test_a_cache_write_is_sent_with_only_its_uncached_input(self, guardrail, submit):
        assert mantle_claude_usage(MANTLE_WRITE).prompt_tokens == 5765

        rows = await rows_of_every_integration(
            guardrail, submit, MANTLE_PROVIDER, MANTLE_CLAUDE, lambda: mantle_claude_usage(MANTLE_WRITE))

        assert rows == [{
            "input_token_count": 23, "cache_read_token_count": 0, "cache_creation_token_count": 5742,
        }] * 4

    def test_the_client_nets_the_model_name_litellm_resolved(self):
        row = client_row(MANTLE_PROVIDER, "claude-haiku-4-5-20251001", mantle_claude_usage(MANTLE_HIT))

        assert row["input_token_count"] == 25
        assert row["cache_read_token_count"] == 5742

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["openai.gpt-5.5", "xai.grok-4.3"])
    async def test_a_gpt_or_grok_call_on_the_same_provider_stays_gross_for_the_platform_to_net(
            self, guardrail, submit, model):
        rows = await rows_of_every_integration(guardrail, submit, MANTLE_PROVIDER, model, runtime_gpt_usage)

        assert rows == [{
            "input_token_count": RUNTIME_GPT_PROMPT, "cache_read_token_count": RUNTIME_GPT_READ,
            "cache_creation_token_count": 0,
        }] * 4


class TestBedrockRuntimeRoutesToGptAndGrokCountACachedReadOnce:

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [
        BEDROCK_RUNTIME_GPT,
        "chat_completions/" + BEDROCK_RUNTIME_GPT,
        "openai/" + BEDROCK_RUNTIME_GPT,
        "chat_completions/us.xai.grok-4.7",
        "openai/us.xai.grok-4.7",
    ])
    async def test_every_integration_takes_the_read_out_of_the_input(self, guardrail, submit, model):
        rows = await rows_of_every_integration(guardrail, submit, "bedrock", model, runtime_gpt_usage)

        assert rows == [{
            "input_token_count": RUNTIME_GPT_PROMPT - RUNTIME_GPT_READ,
            "cache_read_token_count": RUNTIME_GPT_READ,
            "cache_creation_token_count": 0,
        }] * 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [
        BEDROCK_MANTLE_ROUTE_GPT,
        "chat_completions/openai.gpt-5.6-luna",
        "openai/openai.gpt-5.6-luna",
        "chat_completions/xai.grok-4.6",
        "openai/xai.grok-4.6",
    ], ids=["mantle-route", "in-region-gpt-chat-completions", "in-region-gpt-openai-route",
            "in-region-grok-chat-completions", "in-region-grok-openai-route"])
    async def test_a_call_the_platform_prices_from_a_mantle_row_stays_gross(self, guardrail, submit, model):
        rows = await rows_of_every_integration(guardrail, submit, "bedrock", model, runtime_gpt_usage)

        assert rows == [{
            "input_token_count": RUNTIME_GPT_PROMPT, "cache_read_token_count": RUNTIME_GPT_READ,
            "cache_creation_token_count": 0,
        }] * 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [
        "openai.gpt-5.6-luna", "openai.gpt-6-sol", "converse/openai.gpt-5.4",
        "converse/xai.grok-4.3", "converse/xai.grok-4.6", "converse/xai.grok-4.7",
    ])
    async def test_an_in_region_id_on_converse_keeps_the_read_and_loses_the_write(self, guardrail, submit, model):
        """Converse folds both into the prompt count: the platform takes out the read, so only the write comes out here."""
        rows = await rows_of_every_integration(
            guardrail, submit, "bedrock", model, bedrock_converse_usage, COUNTED_FIELDS)

        assert [{field: row[field] for field in PRICED_FIELDS} for row in rows] == [{
            "input_token_count": ROUTE_INPUT + ROUTE_READ, "cache_read_token_count": ROUTE_READ,
            "cache_creation_token_count": ROUTE_WRITE,
        }] * 4
        for row in rows:
            assert (row["total_token_count"] - row["output_token_count"]
                    == row["input_token_count"] + row["cache_creation_token_count"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["openai.gpt-6-sol", "converse/xai.grok-4.7"])
    async def test_a_write_equal_to_the_read_is_left_out_of_the_total(self, guardrail, submit, model):
        rows = await rows_of_every_integration(
            guardrail, submit, "bedrock", model, lambda: bedrock_converse_usage(12, 2000, 2000), COUNTED_FIELDS)

        assert rows == [{
            "input_token_count": 2012, "cache_read_token_count": 2000, "cache_creation_token_count": 2000,
            "output_token_count": 5, "total_token_count": 2017,
        }] * 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["chat_completions/xai.grok-4.7", "openai/openai.gpt-6-sol"])
    async def test_reasoning_tokens_outside_the_output_do_not_hide_the_read(self, guardrail, submit, model):
        def usage():
            reported = runtime_gpt_usage()
            reported.total_tokens += 2
            return reported

        rows = await rows_of_every_integration(guardrail, submit, "bedrock", model, usage, COUNTED_FIELDS)

        assert rows == [{
            "input_token_count": 4830, "cache_read_token_count": 4828, "cache_creation_token_count": 0,
            "output_token_count": 40, "total_token_count": 4870,
        }] * 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["chat_completions/xai.grok-4.7", "openai/openai.gpt-6-sol"])
    async def test_a_missing_total_is_built_from_the_recorded_counts(self, guardrail, submit, model):
        def usage():
            reported = runtime_gpt_usage()
            reported.total_tokens = 0
            return reported

        rows = await rows_of_every_integration(guardrail, submit, "bedrock", model, usage, COUNTED_FIELDS)

        assert [(row["input_token_count"], row["total_token_count"]) for row in rows] == [(4830, 4870)] * 4

    @pytest.mark.parametrize("reported_total", [112, 0])
    def test_a_failed_in_region_call_keeps_the_read_in_its_input(self, reported_total):
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, total_tokens=reported_total,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=40))
        row = callback_failure(base_kwargs(model="converse/xai.grok-4.6", custom_llm_provider="bedrock"),
                               SimpleNamespace(id="chatcmpl-failed", usage=usage))

        assert [row[field] for field in PRICED_FIELDS] == [100, 40, 0]
        assert row["total_token_count"] == 110


class TestAnArnOnV1MessagesIsNetted:
    """Real ``litellm.anthropic_messages`` against a local Bedrock upstream; the usage is
    whatever LiteLLM's own logging event carries, never written by hand."""

    @staticmethod
    def logged_events(stream):
        from litellm.integrations.custom_logger import CustomLogger

        from . import fake_bedrock_upstream
        import litellm

        events = []

        class Capture(CustomLogger):
            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                if kwargs.get("model") == BEDROCK_ARN and kwargs.get("call_type") == "anthropic_messages":
                    events.append((kwargs, response_obj))

        server = fake_bedrock_upstream.start_upstream(
            fake_bedrock_upstream.converse_usage(ROUTE_INPUT, ROUTE_READ, ROUTE_WRITE))

        async def call():
            response = await litellm.anthropic_messages(
                model="bedrock/" + BEDROCK_ARN, messages=[{"role": "user", "content": "hi"}],
                max_tokens=10, stream=stream,
                aws_bedrock_runtime_endpoint=fake_bedrock_upstream.endpoint(server),
                aws_access_key_id="AKIAFAKEFORTESTS", aws_secret_access_key="fake-secret-for-tests",
                aws_region_name="us-east-1",
            )
            if stream:
                async for _ in response:
                    pass
            for _ in range(100):
                if events:
                    return
                await asyncio.sleep(0.05)

        previous = litellm.callbacks
        litellm.callbacks = [Capture()]
        try:
            asyncio.run(call())
        finally:
            litellm.callbacks = previous
            server.shutdown()
            server.server_close()
        assert len(events) == 1
        return events[0]

    @pytest.mark.asyncio
    async def test_an_arn_on_v1_messages_is_netted_by_the_guardrail_stream(self, guardrail, submit):
        kwargs, response = await asyncio.to_thread(self.logged_events, True)
        assert response.usage.prompt_tokens == ROUTE_INPUT + ROUTE_READ + ROUTE_WRITE

        await guardrail.async_log_success_event(kwargs, response, NOW, LATER)

        args = submitted_args(submit)
        assert args["is_streamed"] is True
        assert_netted(args)

    @pytest.mark.parametrize("stream", [False, True], ids=["non-streamed", "streamed"])
    def test_an_arn_on_v1_messages_is_netted_by_the_callback(self, stream):
        kwargs, response = self.logged_events(stream)
        assert response.usage.prompt_tokens == ROUTE_INPUT + ROUTE_READ + ROUTE_WRITE

        assert_netted(callback_success(kwargs, response))


AZURE_CLAUDE = "azure_ai/claude-haiku-4-5"
AZURE_GPT = "azure_ai/gpt-oss-120b"
REFUSING_ADDRESS = "http://127.0.0.1:9"
MODEL_GROUP = "caller-alias"
READ_INSIDE_INPUT, READ_BESIDE_INPUT, READ_UNREPORTED = (14000, 4000, 0), (10000, 4000, 0), (14000, 0, 0)


@pytest.fixture
def azure_upstreams(monkeypatch):
    from . import fake_anthropic_upstream, fake_openai_upstream

    monkeypatch.setattr(fake_openai_upstream, "UPSTREAM_MODEL", "gpt-oss-120b")
    monkeypatch.setattr(fake_openai_upstream, "USAGE", {
        "prompt_tokens": 14000, "completion_tokens": 30, "total_tokens": 14030,
        "prompt_tokens_details": {"cached_tokens": 4000}})
    openai_server = fake_openai_upstream.start_upstream()
    anthropic_server = fake_anthropic_upstream.start_upstream({
        "input_tokens": 10000, "output_tokens": 30,
        "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 0})
    yield {AZURE_GPT: fake_openai_upstream.api_base(openai_server),
           AZURE_CLAUDE: fake_anthropic_upstream.api_base(anthropic_server)}
    for server in (openai_server, anthropic_server):
        server.shutdown()
        server.server_close()


class RouterAnswer(NamedTuple):
    request: dict
    response: Any
    logged_kwargs: dict
    logged_response: Any


def deployment(model, address, **params):
    return {"model": model, "api_base": address, "api_key": "fake", **params}


def deployment_falling_back(upstreams, first, then):
    return deployment(first, REFUSING_ADDRESS, fallbacks=[deployment(then, upstreams[then])])


def router_answer(litellm_params, call):
    import litellm
    from litellm.integrations.custom_logger import CustomLogger

    asked = {"messages": [{"role": "user", "content": "hi"}]} if call == "acompletion" else {"input": "hi"}
    request = {"model": MODEL_GROUP, "metadata": {}, **asked}
    events = []

    class Capture(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            events.append((kwargs, response_obj))

    async def served(logging_obj):
        router = litellm.Router(model_list=[{"model_name": MODEL_GROUP, "litellm_params": litellm_params}],
                                num_retries=0)
        response = await getattr(router, call)(**request, litellm_logging_obj=logging_obj)
        for _ in range(100):
            if events:
                break
            await asyncio.sleep(0.05)
        return response

    previous = litellm.callbacks
    litellm.callbacks = [Capture()]
    try:
        logging_obj, _ = litellm.utils.function_setup(
            call, litellm.utils.Rules(), datetime.datetime.now(), litellm_call_id=str(uuid.uuid4()), **request)
        response = asyncio.run(served(logging_obj))
    finally:
        litellm.callbacks = previous
    assert len(events) == 1
    return RouterAnswer({**request, "litellm_logging_obj": logging_obj}, response, *events[0])


async def guardrail_row(guardrail, submit, answer):
    await guardrail.async_post_call_success_hook(
        data=answer.request, user_api_key_dict=make_key_dict(), response=answer.response)
    return submitted_args(submit)


def counts(args):
    return tuple(args[field] for field in PRICED_FIELDS)


class TestAnAzureDeploymentWithItsOwnFallbackList:

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call, expected", [
        ("acompletion", READ_INSIDE_INPUT), ("aresponses", READ_UNREPORTED),
    ])
    async def test_the_guardrail_keeps_the_count_of_a_gpt_that_answered_for_claude(
            self, guardrail, submit, azure_upstreams, call, expected):
        claude_then_gpt = deployment_falling_back(azure_upstreams, AZURE_CLAUDE, AZURE_GPT)
        answer = await asyncio.to_thread(router_answer, claude_then_gpt, call)
        assert answer.response._hidden_params["litellm_model_name"] == AZURE_CLAUDE

        args = await guardrail_row(guardrail, submit, answer)

        assert counts(args) == expected
        assert (args["provider"], args["model"], args["model_host"]) == ("LITELLM", "gpt-oss-120b", "foundry")

    @pytest.mark.parametrize("call", ["acompletion", "aresponses"])
    def test_the_callback_keeps_the_count_of_a_gpt_that_answered_for_claude(self, azure_upstreams, call):
        answer = router_answer(deployment_falling_back(azure_upstreams, AZURE_CLAUDE, AZURE_GPT), call)
        assert answer.logged_response._hidden_params["litellm_model_name"] == AZURE_CLAUDE

        args = callback_success(answer.logged_kwargs, answer.logged_response)

        assert counts(args) == READ_INSIDE_INPUT
        assert (args["provider"], args["model"], args["model_host"]) == ("LITELLM", "gpt-oss-120b", "foundry")

    @pytest.mark.asyncio
    async def test_a_claude_that_answered_for_a_gpt_is_left_as_it_is_by_the_guardrail(
            self, guardrail, submit, azure_upstreams):
        gpt_then_claude = deployment_falling_back(azure_upstreams, AZURE_GPT, AZURE_CLAUDE)
        answer = await asyncio.to_thread(router_answer, gpt_then_claude, "acompletion")

        assert counts(await guardrail_row(guardrail, submit, answer)) == READ_INSIDE_INPUT

    def test_a_claude_that_answered_for_a_gpt_is_left_as_it_is_by_the_callback(self, azure_upstreams):
        answer = router_answer(deployment_falling_back(azure_upstreams, AZURE_GPT, AZURE_CLAUDE), "acompletion")

        assert counts(callback_success(answer.logged_kwargs, answer.logged_response)) == READ_INSIDE_INPUT

    def test_a_vertex_gemini_that_answered_for_claude_is_left_as_it_is(self):
        response = SubscriptableResponse("chatcmpl-gemini", vertex_gemini_usage())
        response._hidden_params = {"custom_llm_provider": "vertex_ai", "litellm_model_name": AZURE_CLAUDE}

        args = callback_success(base_kwargs(model=VERTEX_GEMINI, custom_llm_provider="vertex_ai"), response)

        assert counts(args) == (4911 - 4084, 4084, 0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("alias", ["azure_ai/fast", "fast"])
    async def test_the_guardrail_nets_a_straight_claude_call_whose_answer_carries_an_alias(
            self, guardrail, submit, azure_upstreams, alias):
        straight = deployment(AZURE_CLAUDE, azure_upstreams[AZURE_CLAUDE])
        answer = await asyncio.to_thread(router_answer, straight, "acompletion")
        answer.response.model = alias

        assert counts(await guardrail_row(guardrail, submit, answer)) == READ_BESIDE_INPUT

    @pytest.mark.parametrize("alias", ["azure_ai/fast", "fast"])
    def test_the_callback_nets_a_straight_claude_call_whose_answer_carries_an_alias(self, azure_upstreams, alias):
        answer = router_answer(deployment(AZURE_CLAUDE, azure_upstreams[AZURE_CLAUDE]), "acompletion")
        answer.logged_response.model = alias

        assert counts(callback_success(answer.logged_kwargs, answer.logged_response)) == READ_BESIDE_INPUT


def test_the_installed_litellm_folds_the_cache_the_way_the_netting_assumes():
    """Pins the vendor behaviour the netting relies on, so a LiteLLM change turns this red."""
    converse = bedrock_converse_usage()
    anthropic = AnthropicConfig().calculate_usage({
        "input_tokens": ROUTE_INPUT, "output_tokens": 5,
        "cache_read_input_tokens": ROUTE_READ, "cache_creation_input_tokens": ROUTE_WRITE,
    }, None)

    for usage, converse_route in ((converse, True), (anthropic, False), (vertex_claude_usage(), False)):
        folds_write = cache_tokens_module.litellm_folds_cache_write(converse=converse_route)
        folded_write = ROUTE_WRITE if folds_write else 0
        assert usage.prompt_tokens == ROUTE_INPUT + ROUTE_READ + folded_write


def test_litellm_routes_bedrock_names_the_way_the_netting_assumes():
    """Pins the routing the netting reads, so a LiteLLM change turns the unpinned job red."""
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    assert BedrockModelInfo.get_bedrock_route(BEDROCK_ARN) == "converse"
    assert BedrockModelInfo.get_bedrock_route(BEDROCK_GPT_OSS) == "chat_completions"
    assert BedrockModelInfo.get_bedrock_route(BEDROCK_RUNTIME_GPT) == "chat_completions"
    assert BedrockModelInfo.get_bedrock_route("openai/" + BEDROCK_RUNTIME_GPT) == "openai"
    assert BedrockModelInfo.get_bedrock_route(BEDROCK_MANTLE_ROUTE_GPT) == "mantle"
    assert BaseAWSLLM.get_bedrock_invoke_provider(BEDROCK_NOVA_INVOKE) == "nova"
    assert BaseAWSLLM.get_bedrock_invoke_provider("invoke/anthropic/" + BEDROCK_ARN) == "anthropic"
