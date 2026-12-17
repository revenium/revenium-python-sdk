"""Gateway calls to Claude bill each advisor and compaction pass at the model that ran it.

Anthropic bills an advisor sub-inference and a compaction pass outside the
response's top-level usage; each is one entry of ``usage.iterations``. The
direct Anthropic integration and the LiteLLM client wrapper send the call's
main record with the executor's own tokens and one record per pass, priced at
the pass's model and linked to the main record. The gateway must send the same
records, whichever shape LiteLLM hands it:

* ``messages-json``: an unstreamed ``/v1/messages`` call, where the guardrail's
  post-call hook is handed the provider's own JSON. Its top-level counts are
  the executor's only, so without the pass record the advisor's spend is lost.
* ``converted``: an unstreamed ``/v1/chat/completions`` call, where LiteLLM's
  ``AnthropicConfig.calculate_usage`` has summed every pass into
  ``prompt_tokens`` and ``completion_tokens``, pricing the advisor at the main
  model's rate.
* ``callback``: the deprecated ``MiddlewareHandler`` callback, which is handed
  that same converted usage.

Streamed calls are the exception: the gateway keeps sending one folded record.
Up to 1.113 LiteLLM drops ``usage.iterations`` when it assembles a stream for
logging; from 1.114 it keeps them, as a tuple, which the netting does not read.
The streamed tests below pin that, against LiteLLM's real streaming path and a
local Anthropic-shaped upstream.

The numbers are the client suite's (``test_client_advisor_passes.py``), so a
gateway record can be read against the client's for the same call.
"""
import asyncio
import datetime
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from revenium_middleware._core.exceptions import RedirectedRecordDropped

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

import litellm  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.litellm_core_utils.litellm_logging import Logging  # noqa: E402
from litellm.llms.anthropic.chat.transformation import AnthropicConfig  # noqa: E402
from litellm.types.utils import CallTypes  # noqa: E402

from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402
from revenium_middleware.litellm.proxy import guardrail as guardrail_module  # noqa: E402
from revenium_middleware.litellm.proxy import middleware as deprecated_callback  # noqa: E402
from revenium_middleware.litellm.proxy.guardrail import ReveniumGuardrail  # noqa: E402

from . import fake_anthropic_upstream  # noqa: E402
from .proxy_hook_harness import (  # noqa: E402
    GuardrailResponse,
    base_kwargs,
    guardrail_data,
    make_key_dict,
    make_success_response,
)

ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
ROUTED_MODEL = "anthropic/claude-haiku-4-5"
ADVISOR_MODEL = "claude-sonnet-5-5"
ADVISOR_TOOL = {"type": "advisor_20260301", "name": "advisor", "model": ADVISOR_MODEL}
MESSAGES = [{"role": "user", "content": "Say ok"}]
NOW = datetime.datetime(2026, 11, 22, 9, 30, tzinfo=datetime.timezone.utc)
LATER = NOW + datetime.timedelta(milliseconds=250)
UNSTREAMED_SHAPES = ("messages-json", "converted", "callback")
SOURCES = {"messages-json": "GUARDRAIL", "converted": "GUARDRAIL", "callback": "PROXY"}


def message_pass(input_tokens, output_tokens, **extra):
    return {"type": "message", "input_tokens": input_tokens, "output_tokens": output_tokens, **extra}


def advisor_pass(input_tokens, output_tokens, **extra):
    return {"type": "advisor_message", "model": ADVISOR_MODEL,
            "input_tokens": input_tokens, "output_tokens": output_tokens, **extra}


def thinking(tokens):
    return {"output_tokens_details": {"thinking_tokens": tokens}}


# The executor's two passes think for 20 tokens and the advisor for 150, so the
# 170 LiteLLM sums into reasoning_tokens is more than the main record's own 30
# output tokens once the advisor's are taken out.
REPLAY_ITERATIONS = [
    message_pass(1021, 26, **thinking(20)),
    advisor_pass(2603, 202, **thinking(150)),
    message_pass(1150, 4, **thinking(0)),
]


def executor_usage(iterations, **cache):
    """Anthropic's top level: the executor's own passes only."""
    executor = [entry for entry in iterations if entry["type"] not in ("advisor_message", "compaction")]
    usage = {
        "input_tokens": sum(entry["input_tokens"] for entry in executor),
        "output_tokens": sum(entry["output_tokens"] for entry in executor),
        **cache,
    }
    if iterations is not None:
        usage["iterations"] = iterations
    return usage


def converted_usage(usage):
    """The usage LiteLLM's own Anthropic conversion builds from a provider usage block."""
    return AnthropicConfig().calculate_usage(dict(usage), None)


def anthropic_body(usage):
    """An unstreamed ``/v1/messages`` body, as the post-call hook is handed it."""
    return {
        "id": "msg_01AdvisorPassesGateway",
        "type": "message",
        "role": "assistant",
        "model": ANTHROPIC_MODEL,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": dict(usage),
    }


def guardrail_request(call_type):
    data = guardrail_data(stream=False, model=ANTHROPIC_MODEL, custom_llm_provider="anthropic", call_type=call_type)
    data["tools"] = [ADVISOR_TOOL]
    return data


def callback_kwargs():
    kwargs = base_kwargs(model=ANTHROPIC_MODEL, custom_llm_provider="anthropic")
    kwargs["tools"] = [ADVISOR_TOOL]
    return kwargs


@pytest.fixture
def metering():
    """Every record either hook submits, as (payload, idempotency_key), in order.

    Setting ``main_record_error`` makes the main record's submission raise it,
    after it is recorded, as a failed or redirected POST would.
    """
    queued, sent = [], []
    state = SimpleNamespace(queued=queued, sent=sent, main_record_error=None)

    def record(operation, payload, idempotency_key=None):
        sent.append((payload, idempotency_key))
        if state.main_record_error is not None and "operation_subtype" not in payload:
            raise state.main_record_error

    with patch.object(guardrail_module, "submit_ai_event", side_effect=record), \
            patch.object(guardrail_module, "run_async_in_thread", side_effect=queued.append), \
            patch.object(deprecated_callback, "submit_ai_event", side_effect=record), \
            patch.object(deprecated_callback, "run_async_in_thread", side_effect=queued.append), \
            patch.object(deprecated_callback, "get_client", return_value=object()):
        yield state


async def drained(metering, wait_seconds=0.0):
    """Run the queued metering coroutines; wait up to ``wait_seconds`` for LiteLLM to queue the first."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_seconds
    while not metering.queued and loop.time() < deadline:
        await asyncio.sleep(0.05)
    while metering.queued:
        await metering.queued.pop(0)
    return [payload for payload, _ in metering.sent]


def new_guardrail():
    return ReveniumGuardrail(guardrail_name="revenium", event_hook=["pre_call", "post_call"], default_on=True)


@pytest.fixture
def metering_owner_reset():
    _metering_owner.reset_metering_owner()
    yield
    _metering_owner.reset_metering_owner()


@pytest.fixture(params=UNSTREAMED_SHAPES)
def gateway(request, metering, metering_owner_reset):
    """One unstreamed gateway shape: ``reported`` turns a provider usage block into what that shape is handed."""
    name = request.param
    if name == "callback":
        handler = deprecated_callback.proxy_handler_instance

        async def send(usage):
            response = make_success_response(usage, response_id="msg_01AdvisorPassesCallback")
            await handler.async_log_success_event(callback_kwargs(), response, NOW, LATER)
            return await drained(metering)
        reported = converted_usage
    else:
        guardrail = new_guardrail()
        call_type = "anthropic_messages" if name == "messages-json" else "acompletion"

        async def send(usage):
            response = anthropic_body(usage) if name == "messages-json" else GuardrailResponse(
                response_id="chatcmpl-advisor-passes", usage=usage)
            await guardrail.async_post_call_success_hook(
                data=guardrail_request(call_type), user_api_key_dict=make_key_dict(), response=response)
            return await drained(metering)
        reported = dict if name == "messages-json" else converted_usage
    return SimpleNamespace(name=name, send=send, reported=reported, source=SOURCES[name], metering=metering)


def main_and_passes(rows, expected_passes):
    assert len(rows) == 1 + expected_passes, [
        (row["model"], row["input_token_count"], row["output_token_count"]) for row in rows
    ]
    return rows[0], rows[1:]


@pytest.mark.asyncio
async def test_advisor_pass_is_recorded_under_the_advisor_model(gateway):
    rows = await gateway.send(gateway.reported(executor_usage(REPLAY_ITERATIONS)))

    main, (advisor,) = main_and_passes(rows, 1)
    assert main["model"] == ANTHROPIC_MODEL
    assert (main["input_token_count"], main["output_token_count"], main["total_token_count"]) == (2171, 30, 2201)
    assert main["reasoning_token_count"] <= main["output_token_count"]
    assert advisor["model"] == ADVISOR_MODEL
    assert (advisor["input_token_count"], advisor["output_token_count"]) == (2603, 202)
    assert advisor["operation_subtype"] == "advisor_message"
    assert advisor["transaction_id"] == main["transaction_id"] + "-iteration-1"
    assert advisor["parent_transaction_id"] == main["transaction_id"]
    assert advisor["provider"] == main["provider"]
    assert advisor["middleware_source"] == main["middleware_source"] == gateway.source
    assert advisor["is_streamed"] == main["is_streamed"]
    assert advisor["subscriber"] == main["subscriber"]
    assert advisor["organization_name"] == main["organization_name"]


@pytest.mark.asyncio
async def test_pass_records_key_on_their_own_transaction_id(gateway):
    """A gateway has no caller ``idempotency_key()`` block, so the main record keeps no explicit key."""
    rows = await gateway.send(gateway.reported(executor_usage(REPLAY_ITERATIONS)))

    main_and_passes(rows, 1)
    (main, main_key), (advisor, advisor_key) = gateway.metering.sent
    assert main_key is None
    assert advisor_key == advisor["transaction_id"] == main["transaction_id"] + "-iteration-1"


def redirected_record():
    request = httpx.Request("POST", "https://api.test.revenium.ai/meter/v2/ai/completions")
    return RedirectedRecordDropped("redirected", response=httpx.Response(307, request=request), body=None)


MAIN_RECORD_FAILURES = {"redirected": redirected_record, "raised": lambda: RuntimeError("metering down")}


@pytest.mark.parametrize("failure", sorted(MAIN_RECORD_FAILURES))
@pytest.mark.asyncio
async def test_the_pass_record_still_goes_out_when_the_main_record_fails(gateway, failure):
    gateway.metering.main_record_error = MAIN_RECORD_FAILURES[failure]()

    rows = await gateway.send(gateway.reported(executor_usage(REPLAY_ITERATIONS)))

    main, (advisor,) = main_and_passes(rows, 1)
    (_, main_key), (_, advisor_key) = gateway.metering.sent
    assert advisor["model"] == ADVISOR_MODEL
    assert advisor["parent_transaction_id"] == main["transaction_id"]
    assert (main_key, advisor_key) == (None, main["transaction_id"] + "-iteration-1")


@pytest.mark.asyncio
async def test_compaction_pass_is_recorded_under_the_deployment_model(gateway):
    compaction = {"type": "compaction", "input_tokens": 1800, "output_tokens": 350}
    rows = await gateway.send(gateway.reported(executor_usage([compaction, message_pass(900, 20)])))

    main, (pass_record,) = main_and_passes(rows, 1)
    assert (main["input_token_count"], main["output_token_count"], main["total_token_count"]) == (900, 20, 920)
    assert pass_record["model"] == main["model"] == ANTHROPIC_MODEL
    assert pass_record["operation_subtype"] == "compaction"
    assert (pass_record["input_token_count"], pass_record["output_token_count"]) == (1800, 350)
    assert pass_record["transaction_id"] == main["transaction_id"] + "-iteration-0"
    assert pass_record["parent_transaction_id"] == main["transaction_id"]


@pytest.mark.asyncio
async def test_advisor_cache_tokens_leave_the_main_record(gateway):
    one_hour_write = {"cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 50}}
    advisor_write = {"cache_creation": {"ephemeral_5m_input_tokens": 9, "ephemeral_1h_input_tokens": 0}}
    iterations = [
        message_pass(1021, 26, cache_read_input_tokens=100, cache_creation_input_tokens=50, **one_hour_write),
        advisor_pass(2603, 202, cache_read_input_tokens=7, cache_creation_input_tokens=9, **advisor_write),
        message_pass(1150, 4),
    ]
    usage = executor_usage(iterations, cache_read_input_tokens=100, cache_creation_input_tokens=50, **one_hour_write)

    rows = await gateway.send(gateway.reported(usage))

    main, (advisor,) = main_and_passes(rows, 1)
    assert main["input_token_count"] == 2171
    assert (main["cache_read_token_count"], main["cache_creation_token_count"]) == (100, 50)
    assert (main["cache_creation5m_token_count"], main["cache_creation1h_token_count"]) == (0, 50)
    assert main["total_token_count"] == 2171 + 30 + 100 + 50
    assert (advisor["cache_read_token_count"], advisor["cache_creation_token_count"]) == (7, 9)
    assert (advisor["cache_creation5m_token_count"], advisor["cache_creation1h_token_count"]) == (9, 0)


NO_BILLED_PASSES = {
    "absent": None,
    "empty": [],
    "message-only": [message_pass(2171, 30)],
    "with-fallback-message": [message_pass(1000, 10), {"type": "fallback_message", "input_tokens": 1171,
                                                       "output_tokens": 20}],
}


@pytest.mark.parametrize("case", sorted(NO_BILLED_PASSES))
@pytest.mark.asyncio
async def test_a_call_without_billed_passes_sends_one_unchanged_record(gateway, case):
    usage = {"input_tokens": 2171, "output_tokens": 30}
    if NO_BILLED_PASSES[case] is not None:
        usage["iterations"] = NO_BILLED_PASSES[case]

    (row,) = await gateway.send(gateway.reported(usage))

    assert (row["input_token_count"], row["output_token_count"], row["total_token_count"]) == (2171, 30, 2201)
    assert "operation_subtype" not in row and "parent_transaction_id" not in row
    assert [key for _, key in gateway.metering.sent] == [None]


UNRECOGNISED_TOTALS = {
    "messages-json": {"input_tokens": 3000, "output_tokens": 30, "iterations": REPLAY_ITERATIONS},
    "converted": SimpleNamespace(prompt_tokens=5000, completion_tokens=232, total_tokens=5232,
                                 iterations=REPLAY_ITERATIONS),
    "callback": SimpleNamespace(prompt_tokens=4774, completion_tokens=31, total_tokens=4805,
                                iterations=REPLAY_ITERATIONS),
}
UNRECOGNISED_COUNTS = {"messages-json": (3000, 30), "converted": (5000, 232), "callback": (4774, 31)}


@pytest.mark.asyncio
async def test_unrecognised_totals_send_one_unchanged_record(gateway):
    """Totals that are neither every pass nor the executor's alone are sent as reported, with no pass record."""
    (row,) = await gateway.send(UNRECOGNISED_TOTALS[gateway.name])

    assert (row["input_token_count"], row["output_token_count"]) == UNRECOGNISED_COUNTS[gateway.name]
    assert "operation_subtype" not in row


class ThisTestsCallsOnly(CustomLogger):
    """Hands the hook under test only the calls this test made, and records the usage LiteLLM built for them.

    LiteLLM's logging worker carries logging tasks still pending from earlier
    tests onto the next event loop, so a callback registered here would
    otherwise be handed those calls too.
    """

    def __init__(self, hook, belongs):
        super().__init__()
        self.hook, self.belongs, self.usages = hook, belongs, []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if not self.belongs(kwargs):
            return
        self.usages.append(getattr(response_obj, "usage", None))
        await self.hook.async_log_success_event(kwargs, response_obj, start_time, end_time)


DISPATCHED_CALL_ID = "advisor-passes-dispatch-call"


@pytest.fixture
def registered_callback(metering_owner_reset):
    handler = ThisTestsCallsOnly(deprecated_callback.proxy_handler_instance,
                                 lambda kwargs: kwargs.get("litellm_call_id") == DISPATCHED_CALL_ID)
    litellm.logging_callback_manager.add_litellm_async_success_callback(handler)
    try:
        yield handler
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(handler)


@pytest.mark.asyncio
async def test_the_logging_dispatch_keeps_iterations_on_the_converted_usage(metering, registered_callback):
    """LiteLLM's real success dispatch converts an Anthropic body and keeps ``iterations`` on the usage it hands us."""
    logging_obj = Logging(
        model=ANTHROPIC_MODEL,
        messages=MESSAGES,
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=NOW,
        litellm_call_id=DISPATCHED_CALL_ID,
        function_id="advisor-passes-dispatch-fn",
    )
    logging_obj.update_environment_variables(
        model=ANTHROPIC_MODEL, user="", optional_params={}, litellm_params={"metadata": {"headers": {}}},
    )

    await logging_obj.async_success_handler(
        result=anthropic_body(executor_usage(REPLAY_ITERATIONS)), start_time=NOW, end_time=LATER, cache_hit=False,
    )
    rows = await drained(metering)

    main, (advisor,) = main_and_passes(rows, 1)
    assert (main["input_token_count"], main["output_token_count"]) == (2171, 30)
    assert advisor["model"] == ADVISOR_MODEL
    assert (advisor["input_token_count"], advisor["output_token_count"]) == (2603, 202)


def called(api_base):
    return lambda kwargs: str((kwargs.get("litellm_params") or {}).get("api_base") or "").startswith(api_base)


@pytest.fixture
def anthropic_upstream():
    """A local upstream that streams ``iterations`` on ``message_delta`` only, as the live API does."""
    usage = executor_usage(REPLAY_ITERATIONS)
    start_usage = {name: value for name, value in usage.items() if name != "iterations"}
    server = fake_anthropic_upstream.start_upstream(usage, start_usage=start_usage)
    yield fake_anthropic_upstream.api_base(server)
    fake_anthropic_upstream.stop_upstreams([server])


async def messages_stream(api_base):
    stream = await litellm.anthropic.messages.acreate(
        max_tokens=100, messages=MESSAGES, model=ROUTED_MODEL, api_base=api_base, api_key="sk-ant-fake",
        tools=[ADVISOR_TOOL], stream=True,
    )
    async for _ in stream:
        pass


async def chat_completions_stream(api_base):
    stream = await litellm.acompletion(
        model=ROUTED_MODEL, messages=MESSAGES, api_base=api_base, api_key="sk-ant-fake",
        tools=[ADVISOR_TOOL], stream=True,
    )
    async for _ in stream:
        pass


STREAMED_SHAPES = {
    "messages-stream": (messages_stream, new_guardrail),
    "callback-stream": (chat_completions_stream, lambda: deprecated_callback.proxy_handler_instance),
}


@pytest.mark.parametrize("shape", sorted(STREAMED_SHAPES))
@pytest.mark.asyncio
async def test_a_streamed_advisor_call_still_sends_one_folded_record(
    shape, metering, metering_owner_reset, anthropic_upstream
):
    """A vendor-shape sentinel: a streamed advisor call through the gateway is one folded record.

    Follow-up BACK-6213: the record carries every pass at the main model's
    price. LiteLLM 1.113 and earlier drop ``usage.iterations`` from the usage
    they assemble from a stream; 1.114 keeps the passes there as a tuple. Any
    other shape fails here, and so does netting streams the way the unstreamed
    shapes are netted, which is the change BACK-6213 decides on.
    """
    run_stream, make_hook = STREAMED_SHAPES[shape]
    spy = ThisTestsCallsOnly(make_hook(), called(anthropic_upstream))
    litellm.logging_callback_manager.add_litellm_async_success_callback(spy)
    try:
        await run_stream(anthropic_upstream)
        (row,) = await drained(metering, wait_seconds=10.0)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(spy)

    (usage,) = spy.usages
    assert getattr(usage, "iterations", None) in (None, tuple(REPLAY_ITERATIONS))
    assert (usage.prompt_tokens, usage.completion_tokens) == (1021 + 2603 + 1150, 26 + 202 + 4)
    assert (row["input_token_count"], row["output_token_count"]) == (4774, 232)
    assert "operation_subtype" not in row
