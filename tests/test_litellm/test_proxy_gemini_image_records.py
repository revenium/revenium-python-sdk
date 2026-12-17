"""A Gemini image made through the LiteLLM gateway is billed as an image, not as chat text.

Google prices a generated image per image, far above its text rate. LiteLLM
folds the image's output tokens into ``completion_tokens``, so a single chat
record bills the image at the text rate. Both gateway meters, the
``ReveniumGuardrail`` post-call hook and the deprecated ``MiddlewareHandler``
callback, must send what a direct LiteLLM call already sends: a chat record
with the text tokens only, plus one image record priced per image under Google.

The responses are LiteLLM's own, from real ``litellm`` calls against a local
Gemini-shaped upstream, so their usage and ``message.images`` shapes are the
ones a gateway is handed. The streamed case runs LiteLLM's real stream
assembly and the proxy's own deferred-stream closure.
"""
import asyncio
import datetime
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

import litellm  # noqa: E402
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing  # noqa: E402

from revenium_middleware._core.package_versions import installed_version, release_of  # noqa: E402
from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402
from revenium_middleware.litellm.proxy import guardrail as guardrail_module  # noqa: E402
from revenium_middleware.litellm.proxy import middleware as deprecated_callback  # noqa: E402
from revenium_middleware.litellm.proxy.guardrail import ReveniumGuardrail  # noqa: E402

from . import fake_gemini_upstream as upstream_answers  # noqa: E402
from .proxy_hook_harness import (  # noqa: E402
    HOST_TRACE_VARIABLES,
    after_pre_call,
    base_kwargs,
    guardrail_data,
    make_key_dict,
)

MESSAGES = [{"role": "user", "content": "Draw a lighthouse"}]
NOW = datetime.datetime(2026, 11, 23, 9, 30, tzinfo=datetime.timezone.utc)
LATER = NOW + datetime.timedelta(milliseconds=250)
CHAT_COMPLETIONS_ROUTE = "/v1/chat/completions"
TEXT_ONLY_TOTAL = upstream_answers.PROMPT_TOKENS + upstream_answers.TEXT_TOKENS
FULL_TOTAL = upstream_answers.PROMPT_TOKENS + upstream_answers.CANDIDATES_TOKENS
OLDEST_LITELLM_THAT_ASSEMBLES_STREAMED_IMAGES = (1, 110, 2)

REQUEST_HEADERS = {
    "x-revenium-trace-id": "trace-from-the-request",
    "x-revenium-task-type": "illustration",
    "x-revenium-subscriber-id": "customer-7",
    "x-revenium-subscriber-email": "customer-7@example.com",
    "x-revenium-organization-name": "org-from-the-request",
    "x-revenium-subscription-id": "subscription-from-the-request",
    "x-revenium-product-name": "product-from-the-request",
    "x-revenium-agent": "agent-from-the-request",
    "x-revenium-environment": "environment-from-the-request",
    "x-revenium-trace-name": "trace-name-from-the-request",
    "x-revenium-ticket-id": "TICKET-FROM-REQUEST",
    "x-revenium-agent-version": "agent-version-from-the-request",
    "x-revenium-agentic-job-id": "job-from-the-request",
}

HOST_VALUES = {
    "REVENIUM_ENVIRONMENT": "environment-of-the-gateway-host",
    "REVENIUM_TRACE_NAME": "trace-name-of-the-gateway-host",
    "REVENIUM_TICKET_ID": "TICKET-OF-HOST",
    "REVENIUM_AGENTIC_JOB_ID": "job-of-the-gateway-host",
    "REVENIUM_AGENTIC_JOB_NAME": "job-name-of-the-gateway-host",
}

ATTRIBUTION_KEYS = (
    "subscriber", "organization_name", "subscription_id", "product_name", "agent", "trace_id",
    "trace_name", "task_type", "environment", "ticket_id", "agent_version", "transaction_name",
    "retry_number", "extra_body",
)


def google_image_provider():
    from revenium_middleware.litellm._gemini_images import GOOGLE_IMAGE_PROVIDER

    return GOOGLE_IMAGE_PROVIDER


@pytest.fixture(scope="module")
def upstream():
    server = upstream_answers.start_upstream()
    yield server
    server.shutdown()
    server.server_close()


def gemini_answer(upstream, model=upstream_answers.IMAGE_MODEL):
    return litellm.completion(model=f"gemini/{model}", messages=MESSAGES,
                              api_base=upstream_answers.api_base(upstream), api_key="gemini-fake")


def openai_answer_with_images(upstream):
    return litellm.completion(model="openai/gpt-image-chat", messages=MESSAGES,
                              api_base=upstream_answers.api_base(upstream, "/v1"), api_key="sk-fake")


@pytest.fixture
def metering():
    """Every record either meter submits, as (operation, payload)."""
    queued, sent = [], []

    def record(operation, payload, idempotency_key=None):
        sent.append((operation, payload))

    with patch.object(guardrail_module, "submit_ai_event", side_effect=record), \
            patch.object(guardrail_module, "run_async_in_thread", side_effect=queued.append), \
            patch.object(deprecated_callback, "submit_ai_event", side_effect=record), \
            patch.object(deprecated_callback, "run_async_in_thread", side_effect=queued.append), \
            patch.object(deprecated_callback, "get_client", return_value=object()):
        yield SimpleNamespace(queued=queued, sent=sent)


@pytest.fixture(autouse=True)
def metering_owner_reset():
    _metering_owner.reset_metering_owner()
    yield
    _metering_owner.reset_metering_owner()


@pytest.fixture
def quiet_host(monkeypatch):
    for name in (*HOST_TRACE_VARIABLES, *HOST_VALUES):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


async def drained(metering):
    while metering.queued:
        await metering.queued.pop(0)
    return list(metering.sent)


def new_guardrail():
    return ReveniumGuardrail(guardrail_name="revenium", event_hook=["pre_call", "post_call"], default_on=True)


def gateway_request(headers=None, upstream_model=f"gemini/{upstream_answers.IMAGE_MODEL}", **body):
    data = guardrail_data(headers=headers, model="image-alias", custom_llm_provider="gemini",
                          upstream_model=upstream_model)
    data.update(body)
    return data


async def through_guardrail(metering, response, data=None):
    await new_guardrail().async_post_call_success_hook(
        data=data if data is not None else gateway_request(), user_api_key_dict=make_key_dict(), response=response)
    return await drained(metering)


async def through_callback(metering, response, headers=None, model=f"gemini/{upstream_answers.IMAGE_MODEL}",
                           custom_llm_provider="gemini", **request):
    kwargs = base_kwargs(model=model, custom_llm_provider=custom_llm_provider)
    kwargs["litellm_params"]["metadata"]["headers"] = headers or {}
    kwargs.update(request)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        handler = deprecated_callback.MiddlewareHandler()
    await handler.async_log_success_event(kwargs, response, NOW, LATER)
    return await drained(metering)


METERS = {"guardrail": through_guardrail, "callback": through_callback}
SOURCES = {"guardrail": "GUARDRAIL", "callback": "PROXY"}


def chat_and_image(sent):
    assert [operation for operation, _ in sent] == ["completion", "image"], [
        (operation, payload.get("output_token_count")) for operation, payload in sent
    ]
    return sent[0][1], sent[1][1]


def only_chat(sent):
    assert [operation for operation, _ in sent] == ["completion"], sent
    return sent[0][1]


def assert_text_only_chat(chat):
    assert chat["output_token_count"] == upstream_answers.TEXT_TOKENS
    assert chat["total_token_count"] == TEXT_ONLY_TOTAL
    assert (chat["provider"], chat["model_host"]) == ("Google", "gemini")


def assert_one_image(image, chat, middleware_source, image_count=1):
    assert image["actual_image_count"] == image_count
    assert image["requested_image_count"] == image_count
    assert image["provider"] == google_image_provider()
    assert image["model"] == upstream_answers.IMAGE_MODEL
    assert image["transaction_id"] == f"{chat['transaction_id']}-image"
    assert image["middleware_source"] == middleware_source


@pytest.mark.asyncio
async def test_guardrail_gemini_image_sends_chat_text_tokens_and_one_image_record(metering, upstream):
    chat, image = chat_and_image(await through_guardrail(metering, gemini_answer(upstream)))

    assert_text_only_chat(chat)
    assert_one_image(image, chat, "GUARDRAIL")


@pytest.mark.asyncio
async def test_callback_gemini_image_sends_chat_text_tokens_and_one_image_record(metering, upstream):
    chat, image = chat_and_image(await through_callback(metering, gemini_answer(upstream)))

    assert_text_only_chat(chat)
    assert_one_image(image, chat, "PROXY")


async def streamed_through_the_proxy(upstream, data):
    """Stream a Gemini image through LiteLLM and fire the proxy's own end-of-stream guardrail closure."""
    stream = await litellm.acompletion(model=f"gemini/{upstream_answers.IMAGE_MODEL}", messages=MESSAGES,
                                       api_base=upstream_answers.api_base(upstream), api_key="gemini-fake",
                                       stream=True)
    data["litellm_logging_obj"] = stream.logging_obj
    ProxyBaseLLMRequestProcessing(data=data)._arm_deferred_stream_dispatch(
        response=stream, route_type="acompletion",
        user_api_key_dict=make_key_dict(request_route=CHAT_COMPLETIONS_ROUTE), logging_obj=stream.logging_obj,
    )
    async for _ in stream:
        pass
    assembled, cache_hit = stream.logging_obj._deferred_stream_complete_args
    await stream.logging_obj._on_deferred_stream_complete(assembled, cache_hit)


@pytest.fixture
def registered_guardrail():
    guardrail = new_guardrail()
    original = list(litellm.callbacks)
    litellm.callbacks = original + [guardrail]
    yield guardrail
    litellm.callbacks = original


@pytest.mark.asyncio
async def test_streamed_guardrail_gemini_image_is_split(metering, upstream, registered_guardrail):
    version = installed_version("litellm")
    release = release_of(version)
    if release is None or release < OLDEST_LITELLM_THAT_ASSEMBLES_STREAMED_IMAGES:
        pytest.skip(f"LiteLLM {version} does not rebuild message.images in the stream")

    await streamed_through_the_proxy(upstream, gateway_request(stream=True))
    await asyncio.sleep(0)

    sent = await drained(metering)
    chat, image = chat_and_image([(operation, payload) for operation, payload in sent
                                  if payload.get("middleware_source") == "GUARDRAIL"])
    assert_text_only_chat(chat)
    assert chat["is_streamed"] is True
    assert_one_image(image, chat, "GUARDRAIL")


@pytest.mark.parametrize("meter", sorted(METERS))
@pytest.mark.asyncio
async def test_gateway_image_record_carries_the_request_attribution_not_the_host_environment(
        meter, metering, upstream, quiet_host):
    for name, value in HOST_VALUES.items():
        quiet_host.setenv(name, value)
    response = gemini_answer(upstream)
    if meter == "guardrail":
        sent = await through_guardrail(metering, response, gateway_request(headers=REQUEST_HEADERS))
    else:
        sent = await through_callback(metering, response, headers=REQUEST_HEADERS)

    chat, image = chat_and_image(sent)
    for key in ATTRIBUTION_KEYS:
        assert image.get(key) == chat.get(key), key
    assert chat["environment"] == "environment-from-the-request"
    assert chat["subscriber"]["id"] == "customer-7"
    assert chat["extra_body"] == {"agenticJobId": "job-from-the-request"}
    image_values = {str(value) for value in image.values()} | {
        str(value) for value in (image.get("extra_body") or {}).values()}
    leaked = sorted(set(HOST_VALUES.values()) & image_values)
    assert leaked == []
    assert image["middleware_source"] == SOURCES[meter]


@pytest.mark.asyncio
async def test_gemini_image_through_a_griptape_gateway_call_is_split(metering, upstream, monkeypatch):
    import revenium_middleware.griptape.litellm_driver as driver_module

    monkeypatch.setattr(driver_module, "LITELLM_AVAILABLE", True)
    driver = driver_module.ReveniumLiteLLMDriver(
        model=upstream_answers.IMAGE_MODEL,
        proxy_url="https://gateway.internal/chat/completions",
        usage_metadata={"traceId": "griptape-trace", "subscriber": {"id": "griptape-user"}},
    )
    headers = {key.lower(): value for key, value in driver._build_revenium_headers().items()}

    chat, image = chat_and_image(await through_guardrail(metering, gemini_answer(upstream),
                                                         gateway_request(headers=headers)))

    assert_text_only_chat(chat)
    assert_one_image(image, chat, "GUARDRAIL")
    assert image["trace_id"] == chat["trace_id"] == "griptape-trace"
    assert image["subscriber"] == chat["subscriber"]


@pytest.mark.parametrize("meter", sorted(METERS))
@pytest.mark.asyncio
async def test_the_chat_tokens_and_the_image_share_add_up_to_the_single_record_before(meter, metering, upstream):
    chat, image = chat_and_image(await METERS[meter](metering, gemini_answer(upstream)))

    assert chat["output_token_count"] + upstream_answers.IMAGE_TOKENS == upstream_answers.CANDIDATES_TOKENS
    assert chat["total_token_count"] + upstream_answers.IMAGE_TOKENS == FULL_TOTAL
    assert not [key for key in image if key.endswith("token_count")]


@pytest.mark.asyncio
async def test_a_guardrail_answer_with_thought_images_counts_one_image_per_choice(metering, upstream):
    response = gemini_answer(upstream, model=upstream_answers.THOUGHT_IMAGE_MODEL)

    _, image = chat_and_image(await through_guardrail(metering, response, gateway_request(reasoning_effort="low")))

    assert image["actual_image_count"] == 1


@pytest.mark.asyncio
async def test_a_callback_answer_with_thought_images_counts_one_image_per_choice(metering, upstream):
    response = gemini_answer(upstream, model=upstream_answers.THOUGHT_IMAGE_MODEL)

    _, image = chat_and_image(await through_callback(
        metering, response, thinkingConfig={"includeThoughts": True, "thinkingBudget": 1024}))

    assert image["actual_image_count"] == 1


def undetailed_vertex_answer(upstream):
    response = gemini_answer(upstream, model=upstream_answers.UNDETAILED_IMAGE_MODEL)
    response._hidden_params["custom_llm_provider"] = "vertex_ai"
    return response


UNCHANGED_ANSWERS = {
    "gemini-without-images": (lambda upstream: gemini_answer(upstream, model=upstream_answers.TEXT_MODEL),
                              "gemini", upstream_answers.TEXT_ONLY_CANDIDATES_TOKENS, ("Google", "gemini")),
    "openai-with-images": (openai_answer_with_images, "openai", upstream_answers.CANDIDATES_TOKENS,
                           ("OPENAI", "openai")),
    "vertex-image-without-its-token-share": (undetailed_vertex_answer, "vertex_ai",
                                             upstream_answers.CANDIDATES_TOKENS, ("Google", "vertex")),
}


@pytest.mark.parametrize("meter", sorted(METERS))
@pytest.mark.parametrize("case", sorted(UNCHANGED_ANSWERS))
@pytest.mark.asyncio
async def test_an_answer_the_image_gate_does_not_split_sends_one_unchanged_chat_record(
        meter, case, metering, upstream):
    answer, upstream_provider, output_tokens, attribution = UNCHANGED_ANSWERS[case]
    response = answer(upstream)
    if meter == "guardrail":
        data = guardrail_data(model="alias", custom_llm_provider=upstream_provider)
        sent = await through_guardrail(metering, response, data)
    else:
        sent = await through_callback(metering, response, custom_llm_provider=upstream_provider)

    chat = only_chat(sent)
    assert chat["output_token_count"] == output_tokens
    assert chat["total_token_count"] == upstream_answers.PROMPT_TOKENS + output_tokens
    assert (chat["provider"], chat["model_host"]) == attribution


@pytest.mark.parametrize("meter", sorted(METERS))
@pytest.mark.asyncio
async def test_an_image_record_the_api_refuses_is_logged_and_the_chat_record_still_goes_out(
        meter, metering, upstream, caplog):
    sent = []

    def refuse_images(operation, payload, idempotency_key=None):
        sent.append((operation, payload))
        if operation == "image":
            raise RuntimeError("image endpoint unavailable")

    with patch.object(guardrail_module, "submit_ai_event", side_effect=refuse_images), \
            patch.object(deprecated_callback, "submit_ai_event", side_effect=refuse_images), \
            caplog.at_level("WARNING", logger="revenium_middleware"):
        await METERS[meter](metering, gemini_answer(upstream))

    chat, image = chat_and_image(sent)
    assert_text_only_chat(chat)
    assert [record.getMessage() for record in caplog.records
            if record.levelname == "WARNING" and "image" in record.getMessage()] == [
        f"Error in image metering call for {image['transaction_id']}: image endpoint unavailable"
    ]


@pytest.mark.asyncio
async def test_a_deployment_that_turns_thoughts_on_counts_one_image_per_choice_on_the_guardrail(metering, upstream):
    response = gemini_answer(upstream, model=upstream_answers.THOUGHT_IMAGE_MODEL)
    data = gateway_request()
    data["litellm_logging_obj"].model_call_details["thinkingConfig"] = {"includeThoughts": True}

    _, image = chat_and_image(await through_guardrail(metering, response, data))

    assert image["actual_image_count"] == 1


@pytest.mark.parametrize("meter", sorted(METERS))
@pytest.mark.asyncio
async def test_a_reasoning_effort_that_is_not_a_name_still_sends_the_chat_record(meter, metering, upstream):
    response = openai_answer_with_images(upstream)
    if meter == "guardrail":
        data = guardrail_data(model="alias", custom_llm_provider="openai")
        data["reasoning_effort"] = ["high"]
        sent = await through_guardrail(metering, response, data)
    else:
        sent = await through_callback(metering, response, custom_llm_provider="openai", reasoning_effort=["high"])

    assert only_chat(sent)["output_token_count"] == upstream_answers.CANDIDATES_TOKENS


@pytest.mark.parametrize("meter", sorted(METERS))
@pytest.mark.asyncio
async def test_the_gateway_image_record_carries_only_image_fields_and_the_chat_records_attribution(
        meter, metering, upstream, quiet_host):
    quiet_host.setenv("REVENIUM_AGENTIC_JOB_ID", "job-of-the-gateway-host")
    with patch("revenium_middleware._core.image_record.extract_service_tier_fields",
               return_value={"pricing_tier": "tier-of-the-gateway-host"}):
        chat, image = chat_and_image(await METERS[meter](metering, gemini_answer(upstream)))

    assert set(image) - set(chat) == {"requested_image_count", "actual_image_count", "operation_subtype"}
    assert "pricing_tier" not in image
    assert "extra_body" not in image or image["extra_body"] == chat["extra_body"]


@pytest.mark.asyncio
async def test_a_failed_gateway_call_sends_no_image_record(metering):
    data = after_pre_call(gateway_request())

    await new_guardrail().async_post_call_failure_hook(
        request_data=data, original_exception=RuntimeError("upstream failure"), user_api_key_dict=make_key_dict())

    chat = only_chat(await drained(metering))
    assert chat["stop_reason"] == "ERROR"
