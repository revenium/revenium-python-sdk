"""A Gemini image made through the LiteLLM client is billed as an image, not as chat text.

Google prices a generated image per image, far above its text rate. LiteLLM
folds the image's output tokens into ``completion_tokens``, so a single chat
record bills the image at the text rate. The call must send a chat record with
the text tokens only, plus an image record with the image count, as the
google-genai integration does.

Every call here is a real ``litellm.completion`` or ``litellm.acompletion``
against a local Gemini-shaped upstream, so the response and usage shapes are
LiteLLM's own.
"""
import asyncio
import contextvars
import logging
import threading
from unittest.mock import MagicMock, patch

import httpx
import pytest

pytest.importorskip("litellm")

import litellm  # noqa: E402

from revenium_middleware import idempotency_key  # noqa: E402
from revenium_middleware._core.exceptions import RedirectedRecordDropped  # noqa: E402
from revenium_middleware.litellm.client import middleware as mw  # noqa: E402

from . import fake_gemini_upstream as upstream_answers  # noqa: E402

MESSAGES = [{"role": "user", "content": "Draw a lighthouse"}]
TRACE_ID = "trace-gemini-image"
TEXT_ONLY_TOTAL = upstream_answers.PROMPT_TOKENS + upstream_answers.TEXT_TOKENS
FULL_TOTAL = upstream_answers.PROMPT_TOKENS + upstream_answers.CANDIDATES_TOKENS


def run_in_caller_context(coro):
    """Run the metering coroutine as the production worker does: in a copy of the caller's context."""
    context = contextvars.copy_context()
    thread = threading.Thread(target=context.run, args=(asyncio.run, coro))
    thread.start()
    thread.join()
    return thread


@pytest.fixture
def submissions():
    """Every submit_ai_event call as (operation, payload, idempotency_key)."""
    recorded = []

    def record(operation, payload, idempotency_key=None):
        recorded.append((operation, payload, idempotency_key))

    with patch.object(mw, "run_async_in_thread", side_effect=run_in_caller_context), \
            patch.object(mw, "submit_ai_event", side_effect=record):
        yield recorded


@pytest.fixture(scope="module")
def upstream():
    server = upstream_answers.start_upstream()
    yield server
    server.shutdown()
    server.server_close()


def call_kwargs(upstream, model=upstream_answers.IMAGE_MODEL, prefix="gemini/", **extra):
    return {
        "model": prefix + model,
        "messages": MESSAGES,
        "api_base": upstream_answers.api_base(upstream),
        "api_key": "gemini-fake",
        "usage_metadata": {"trace_id": TRACE_ID},
        **extra,
    }


def sync_call(**kwargs):
    return litellm.completion(**kwargs)


def sync_stream(**kwargs):
    return list(litellm.completion(stream=True, **kwargs))


def async_call(**kwargs):
    return asyncio.run(litellm.acompletion(**kwargs))


def async_stream(**kwargs):
    async def drain():
        stream = await litellm.acompletion(stream=True, **kwargs)
        return [chunk async for chunk in stream]

    return asyncio.run(drain())


CALL_STYLES = {
    "completion": sync_call,
    "completion-stream": sync_stream,
    "acompletion": async_call,
    "acompletion-stream": async_stream,
}


def records(submissions, operation):
    return [payload for op, payload, _ in submissions if op == operation]


def chat_and_image(submissions):
    assert [op for op, _, _ in submissions] == ["completion", "image"], submissions
    (chat,), (image,) = records(submissions, "completion"), records(submissions, "image")
    return chat, image


def only_chat(submissions):
    assert [op for op, _, _ in submissions] == ["completion"], submissions
    return submissions[0][1]


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_a_gemini_image_through_litellm_sends_a_text_only_chat_record_and_one_image_record(
        style, submissions, upstream):
    CALL_STYLES[style](**call_kwargs(upstream))

    chat, image = chat_and_image(submissions)
    assert chat["output_token_count"] == upstream_answers.TEXT_TOKENS
    assert chat["total_token_count"] == TEXT_ONLY_TOTAL
    assert image["actual_image_count"] == 1
    assert image["requested_image_count"] == 1
    assert image["transaction_id"] == f"{chat['transaction_id']}-image"
    assert image["trace_id"] == chat["trace_id"] == TRACE_ID
    assert image["provider"] == "Google"
    assert image["model_source"] == "GOOGLE"
    assert image["model"] == upstream_answers.IMAGE_MODEL
    assert image["middleware_source"] == "PYTHON"


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_a_gemini_answer_without_an_image_through_litellm_is_recorded_as_before(style, submissions, upstream):
    CALL_STYLES[style](**call_kwargs(upstream, model=upstream_answers.TEXT_MODEL))

    chat = only_chat(submissions)
    assert chat["output_token_count"] == upstream_answers.TEXT_ONLY_CANDIDATES_TOKENS
    assert (chat["provider"], chat["model_host"]) == ("Google", "gemini")


def test_the_image_record_takes_a_derived_key_and_the_next_calls_key_is_unchanged(submissions, upstream):
    with idempotency_key("gemini-image-call"):
        sync_call(**call_kwargs(upstream))
        sync_call(**call_kwargs(upstream))

    assert [(op, key) for op, _, key in submissions] == [
        ("completion", "gemini-image-call"),
        ("image", "gemini-image-call-image"),
        ("completion", "gemini-image-call:2"),
        ("image", "gemini-image-call:2-image"),
    ]


@pytest.mark.parametrize("style", ["completion", "acompletion"])
def test_a_non_gemini_answer_with_images_is_not_split(style, submissions, upstream):
    CALL_STYLES[style](**call_kwargs(upstream, model="gpt-image-chat", prefix="openai/",
                                     api_base=upstream_answers.api_base(upstream, "/v1")))

    assert only_chat(submissions)["output_token_count"] == upstream_answers.CANDIDATES_TOKENS


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_a_thought_image_is_never_billed(style, submissions, upstream):
    CALL_STYLES[style](**call_kwargs(upstream, model=upstream_answers.THOUGHT_IMAGE_MODEL, reasoning_effort="low"))

    _, image = chat_and_image(submissions)
    assert image["actual_image_count"] == 1


THOUGHTS_TURNED_OFF = {
    "no-thinking-settings": {},
    "reasoning-effort-none": {"reasoning_effort": "none"},
    "thinking-disabled": {"thinking": {"type": "disabled"}},
    "include-thoughts-false": {"extra_body": {"thinking_config": {"include_thoughts": False}}},
}


@pytest.mark.parametrize("settings", sorted(THOUGHTS_TURNED_OFF))
@pytest.mark.parametrize("style", ["completion", "completion-stream"])
def test_an_image_answer_without_a_thoughts_request_counts_every_image(style, settings, submissions, upstream):
    CALL_STYLES[style](**call_kwargs(upstream, model=upstream_answers.TWO_IMAGES_MODEL,
                                     **THOUGHTS_TURNED_OFF[settings]))

    _, image = chat_and_image(submissions)
    assert image["actual_image_count"] == 2


def test_the_image_record_is_billed_to_the_same_customer_as_the_chat_record(submissions, upstream):
    metadata = {"trace_id": TRACE_ID, "subscriber": {}, "subscriber_id": "customer-1"}

    sync_call(**{**call_kwargs(upstream), "usage_metadata": metadata})

    chat, image = chat_and_image(submissions)
    assert chat["subscriber"] == {"id": "customer-1"}
    assert image["subscriber"] == chat["subscriber"]


@pytest.mark.parametrize("style", sorted(CALL_STYLES))
def test_an_image_without_the_image_token_share_is_not_billed_twice(style, submissions, upstream):
    CALL_STYLES[style](**call_kwargs(upstream, model=upstream_answers.UNDETAILED_IMAGE_MODEL))

    chat = only_chat(submissions)
    assert chat["output_token_count"] == upstream_answers.CANDIDATES_TOKENS
    assert chat["total_token_count"] == FULL_TOTAL


def test_an_abandoned_stream_sends_the_images_already_seen(submissions, upstream):
    stream = litellm.completion(stream=True, **call_kwargs(upstream))
    iterator = iter(stream)
    seen = [next(iterator), next(iterator)]
    stream.close()

    assert any(chunk.choices and chunk.choices[0].delta.images for chunk in seen)
    chat, image = chat_and_image(submissions)
    assert chat["output_token_count"] == upstream_answers.TEXT_TOKENS
    assert image["actual_image_count"] == 1


def test_a_stream_broken_off_by_an_error_sends_no_image_record(submissions, upstream):
    with pytest.raises(Exception):
        list(litellm.completion(stream=True, **call_kwargs(upstream, model=upstream_answers.BROKEN_STREAM_MODEL)))

    chat = only_chat(submissions)
    assert chat["stop_reason"] == "ERROR"


def test_a_failure_record_sends_no_image_record(submissions, upstream):
    with pytest.raises(Exception):
        sync_call(**call_kwargs(upstream, model=upstream_answers.FAILING_MODEL))

    chat = only_chat(submissions)
    assert chat["stop_reason"] == "ERROR"


def test_no_image_record_is_sent_during_shutdown(submissions, upstream):
    stopping = MagicMock()
    stopping.is_set.return_value = True

    with patch.object(mw, "shutdown_event", stopping):
        sync_call(**call_kwargs(upstream))

    assert submissions == []


def test_a_redirected_image_record_logs_no_second_warning(submissions, upstream, caplog):
    redirect = httpx.Response(308, request=httpx.Request("POST", "https://api.test.revenium.ai/meter/v2/ai/images"))

    def answer(operation, payload, idempotency_key=None):
        submissions.append((operation, payload, idempotency_key))
        if operation == "image":
            raise RedirectedRecordDropped("Error code: 308", response=redirect, body=None)

    with patch.object(mw, "submit_ai_event", side_effect=answer), \
            caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
        sync_call(**call_kwargs(upstream))

    chat_and_image(submissions)
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []


def test_the_chat_record_of_a_gemini_image_call_is_filed_under_google_beside_its_image_record(submissions, upstream):
    """BACK-4338: both records of one image call sit under the provider that served it."""
    sync_call(**call_kwargs(upstream))

    chat, image = chat_and_image(submissions)
    assert (chat["provider"], chat["model_host"], chat["model_source"]) == ("Google", "gemini", "LITELLM")
    assert image["provider"] == "Google"
