"""The stop reason a Gemini call through the vertexai SDK (google-cloud-aiplatform) is recorded with.

The models are real vertexai objects whose gapic prediction clients answer
with the given response, so the SDK's own response parsing runs. Runs in the
vertex environment (``.[google-vertex]``), where vertexai is installed.
"""
import asyncio
import datetime
import importlib
from types import SimpleNamespace

import pytest

pytest.importorskip("vertexai")

import revenium_middleware.google.vertex_ai.middleware  # noqa: E402,F401  installs the vertexai patches
from entry_points import calls  # noqa: E402
from revenium_middleware._core.google_finish_reasons import GOOGLE_FINISH_REASONS  # noqa: E402
from revenium_middleware.google.common.types import OperationType, VERTEX_AI_WIRE_FINISH_REASONS  # noqa: E402
from revenium_middleware.google.vertex_ai.middleware import extract_vertex_ai_usage_data  # noqa: E402

PROMPT_TOKENS = 9
OUTPUT_TOKENS = 4
MODULE_PATHS = [calls.VERTEX_GA, calls.VERTEX_PREVIEW]


def gapic_types(module_path):
    return importlib.import_module(calls._VERTEX_GAPIC_TYPES[module_path])


def blocked_prompt(module_path, block_reason):
    types = gapic_types(module_path)
    feedback = types.GenerateContentResponse.PromptFeedback(block_reason=block_reason, block_reason_message="refused")
    return types.GenerateContentResponse(
        prompt_feedback=feedback, model_version=calls.GEMINI_MODEL,
        usage_metadata=types.GenerateContentResponse.UsageMetadata(
            prompt_token_count=PROMPT_TOKENS, total_token_count=PROMPT_TOKENS))


def finished_answer(module_path, wire_number):
    types = gapic_types(module_path)
    return types.GenerateContentResponse(
        candidates=[types.Candidate(index=0, finish_reason=wire_number)], model_version=calls.GEMINI_MODEL,
        usage_metadata=types.GenerateContentResponse.UsageMetadata(
            prompt_token_count=PROMPT_TOKENS, candidates_token_count=OUTPUT_TOKENS,
            total_token_count=PROMPT_TOKENS + OUTPUT_TOKENS))


class _Answers:
    def __init__(self, response):
        self._response = response

    def generate_content(self, request, **kwargs):
        return self._response

    def stream_generate_content(self, request, **kwargs):
        return iter([self._response])


class _AsyncAnswers(_Answers):
    async def generate_content(self, request, **kwargs):
        return self._response

    async def stream_generate_content(self, request, **kwargs):
        return calls._async_iterate([self._response])


def model_answering(module_path, response):
    calls._vertex_init()
    model = importlib.import_module(module_path).GenerativeModel(calls.GEMINI_MODEL)
    calls.cache_vertex_prediction_clients(model, _Answers(response), _AsyncAnswers(response))
    return model


def _sync(model):
    model.generate_content("hi")


def _sync_stream(model):
    list(model.generate_content("hi", stream=True))


def _async(model):
    asyncio.run(model.generate_content_async("hi"))


def _async_stream(model):
    async def run():
        return [chunk async for chunk in await model.generate_content_async("hi", stream=True)]
    asyncio.run(run())


PATHS = [
    pytest.param(_sync, id="sync"),
    pytest.param(_async, id="async"),
    pytest.param(_sync_stream, id="sync_stream"),
    pytest.param(_async_stream, id="async_stream"),
]


def the_record(recorder, call, model):
    call(model)
    calls.wait_for_metering()
    records = [recorded.kwargs for recorded in recorder.ai.create_completion.call_args_list]
    assert len(records) == 1, records
    return records[0]


class TestBlockedPrompts:
    """BACK-6248: a prompt Google refuses before any answer has no candidates and a prompt block reason."""

    @pytest.mark.parametrize("call", PATHS)
    @pytest.mark.parametrize("module_path", MODULE_PATHS)
    @pytest.mark.parametrize("block_reason", ["SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT"])
    def test_a_blocked_prompt_is_recorded_as_error(self, mock_revenium_client, call, module_path, block_reason):
        model = model_answering(module_path, blocked_prompt(module_path, block_reason))

        assert the_record(mock_revenium_client, call, model)["stop_reason"] == "ERROR"

    @pytest.mark.parametrize("module_path", MODULE_PATHS)
    def test_a_block_reason_the_installed_sdk_does_not_list_is_recorded_as_error(
            self, mock_revenium_client, module_path):
        unlisted_block_reason = 99
        model = model_answering(module_path, blocked_prompt(module_path, unlisted_block_reason))

        assert the_record(mock_revenium_client, _sync, model)["stop_reason"] == "ERROR"

    @pytest.mark.parametrize("call", PATHS)
    @pytest.mark.parametrize("module_path", MODULE_PATHS)
    def test_an_empty_answer_without_a_block_reason_is_still_recorded_as_end(
            self, mock_revenium_client, call, module_path):
        model = model_answering(module_path, blocked_prompt(module_path, "BLOCKED_REASON_UNSPECIFIED"))

        assert the_record(mock_revenium_client, call, model)["stop_reason"] == "END"

    @pytest.mark.parametrize("call", PATHS)
    def test_a_blocked_prompt_keeps_its_token_counts(self, mock_revenium_client, call):
        model = model_answering(calls.VERTEX_GA, blocked_prompt(calls.VERTEX_GA, "PROHIBITED_CONTENT"))

        record = the_record(mock_revenium_client, call, model)

        assert (record["input_token_count"], record["output_token_count"], record["total_token_count"]) == (
            PROMPT_TOKENS, 0, PROMPT_TOKENS)


# Candidate.FinishReason in google/cloud/aiplatform/v1/content.proto and
# v1beta1/content.proto at googleapis commit fb6e47ad850029fd0c4deb96815550bd47bb42f2
# (2026-07-20, the latest change to either file on 2026-11-25), the API the vertexai
# SDK speaks. google-cloud-aiplatform 2.10.0 lists the same eleven; 1.71.1 lacks
# MODEL_ARMOR. google-genai's FinishReason order is not this numbering: it puts
# LANGUAGE where Vertex AI has OTHER.
GOOGLE_VERTEX_AI_PROTO_FINISH_REASONS = {
    0: "FINISH_REASON_UNSPECIFIED",
    1: "STOP",
    2: "MAX_TOKENS",
    3: "SAFETY",
    4: "RECITATION",
    5: "OTHER",
    6: "BLOCKLIST",
    7: "PROHIBITED_CONTENT",
    8: "SPII",
    9: "MALFORMED_FUNCTION_CALL",
    10: "MODEL_ARMOR",
}
NUMBERS_GOOGLE_HAS_NOT_PUBLISHED = [11, 12, 17, 99]


class TestFinishReasonNumbers:
    """BACK-6249: the vertexai SDK hands a finish reason it does not list over as a bare number."""

    def test_the_wire_numbers_are_the_ones_google_publishes(self):
        assert VERTEX_AI_WIRE_FINISH_REASONS == GOOGLE_VERTEX_AI_PROTO_FINISH_REASONS

    @pytest.mark.parametrize("module_path", MODULE_PATHS)
    def test_every_reason_the_installed_sdk_lists_has_the_same_number(self, module_path):
        listed = {member.value: member.name for member in gapic_types(module_path).Candidate.FinishReason}

        assert listed.items() <= VERTEX_AI_WIRE_FINISH_REASONS.items()

    @pytest.mark.parametrize("call", PATHS)
    @pytest.mark.parametrize("module_path", MODULE_PATHS)
    @pytest.mark.parametrize("wire_number, name", sorted(GOOGLE_VERTEX_AI_PROTO_FINISH_REASONS.items()))
    def test_a_finish_reason_is_recorded_as_google_genai_records_its_name(
            self, mock_revenium_client, call, module_path, wire_number, name):
        model = model_answering(module_path, finished_answer(module_path, wire_number))

        assert the_record(mock_revenium_client, call, model)["stop_reason"] == GOOGLE_FINISH_REASONS[name]

    def test_a_number_the_installed_sdk_does_not_list_is_recorded_by_its_name(self):
        unlisted = SimpleNamespace(candidates=[SimpleNamespace(finish_reason=10)])
        now = datetime.datetime.now(datetime.timezone.utc)

        usage = extract_vertex_ai_usage_data(unlisted, OperationType.CHAT, now, now, calls.GEMINI_MODEL)

        assert usage.stop_reason == "ERROR"

    @pytest.mark.parametrize("call", PATHS)
    @pytest.mark.parametrize("wire_number", NUMBERS_GOOGLE_HAS_NOT_PUBLISHED)
    def test_a_number_google_has_not_published_is_still_recorded_as_end(
            self, mock_revenium_client, call, wire_number):
        model = model_answering(calls.VERTEX_GA, finished_answer(calls.VERTEX_GA, wire_number))

        assert the_record(mock_revenium_client, call, model)["stop_reason"] == "END"

    @pytest.mark.parametrize("call", PATHS)
    def test_a_numbered_finish_reason_keeps_its_token_counts(self, mock_revenium_client, call):
        model = model_answering(calls.VERTEX_GA, finished_answer(calls.VERTEX_GA, 10))

        record = the_record(mock_revenium_client, call, model)

        assert (record["input_token_count"], record["output_token_count"], record["total_token_count"]) == (
            PROMPT_TOKENS, OUTPUT_TOKENS, PROMPT_TOKENS + OUTPUT_TOKENS)
