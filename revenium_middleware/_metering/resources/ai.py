# File generated from our OpenAPI spec by Stainless. See CONTRIBUTING.md for details.

from __future__ import annotations

from typing_extensions import Literal

import httpx

from ..types import (
    ai_create_audio_params,
    ai_create_image_params,
    ai_create_video_params,
    ai_create_completion_params,
)
from .._types import NOT_GIVEN, Body, Query, Headers, NotGiven
from .._utils import maybe_transform, async_maybe_transform
from .._compat import cached_property
from .._resource import SyncAPIResource, AsyncAPIResource
from .._response import (
    to_raw_response_wrapper,
    to_streamed_response_wrapper,
    async_to_raw_response_wrapper,
    async_to_streamed_response_wrapper,
)
from .._base_client import make_request_options
from ..._core.subscriber import subscriber_with_flat_identity, subscriber_with_credential_alias
from ..._core.wire_guards import guard_wire_fields
from ..types.metering_response_resource import MeteringResponseResource

__all__ = ["AIResource", "AsyncAIResource"]


def _accepted_completion(body: dict[str, object]) -> dict[str, object]:
    given = {field: value for field, value in body.items() if not isinstance(value, NotGiven)}
    accepted = guard_wire_fields(given, "completion")
    return {field: accepted.get(field, NOT_GIVEN) for field in body}


def _media_subscriber(
    subscriber: object, subscriber_email: object, subscriber_id: object, credential_alias: object
) -> object:
    with_identity = subscriber_with_flat_identity(subscriber, subscriber_email, subscriber_id)
    return subscriber_with_credential_alias(with_identity, credential_alias)


class AIResource(SyncAPIResource):
    @cached_property
    def with_raw_response(self) -> AIResourceWithRawResponse:
        """
        This property can be used as a prefix for any HTTP method call to return
        the raw response object instead of the parsed content.

        For more information, see https://www.github.com/revenium/revenium-metering-python#accessing-raw-response-data-eg-headers
        """
        return AIResourceWithRawResponse(self)

    @cached_property
    def with_streaming_response(self) -> AIResourceWithStreamingResponse:
        """
        An alternative to `.with_raw_response` that doesn't eagerly read the response body.

        For more information, see https://www.github.com/revenium/revenium-metering-python#with_streaming_response
        """
        return AIResourceWithStreamingResponse(self)

    def create_completion(
        self,
        *,
        completion_start_time: str,
        cost_type: Literal["AI"],
        input_token_count: int,
        is_streamed: bool,
        model: str,
        output_token_count: int,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        stop_reason: Literal[
            "END",
            "END_SEQUENCE",
            "TIMEOUT",
            "TOKEN_LIMIT",
            "COST_LIMIT",
            "COMPLETION_LIMIT",
            "ERROR",
            "CANCELLED",
            "CONTENT_FILTER",
        ],
        total_token_count: int,
        transaction_id: str,
        agent: str | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        cache_creation12h_token_count: int | NotGiven = NOT_GIVEN,
        cache_creation1h_token_count: int | NotGiven = NOT_GIVEN,
        cache_creation5m_token_count: int | NotGiven = NOT_GIVEN,
        cache_creation_token_cost: float | NotGiven = NOT_GIVEN,
        cache_creation_token_count: int | NotGiven = NOT_GIVEN,
        cache_read_token_cost: float | NotGiven = NOT_GIVEN,
        cache_read_token_count: int | NotGiven = NOT_GIVEN,
        coding_assistant_account_uuid: str | NotGiven = NOT_GIVEN,
        effort: str | NotGiven = NOT_GIVEN,
        client_surface: str | NotGiven = NOT_GIVEN,
        entrypoint: str | NotGiven = NOT_GIVEN,
        ccr_session_id: str | NotGiven = NOT_GIVEN,
        inference_geo: str | NotGiven = NOT_GIVEN,
        prompt_id: str | NotGiven = NOT_GIVEN,
        prompt_length: int | NotGiven = NOT_GIVEN,
        query_source: str | NotGiven = NOT_GIVEN,
        speed: str | NotGiven = NOT_GIVEN,
        subagent_type: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        input_token_cost: float | NotGiven = NOT_GIVEN,
        mediation_latency: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_host: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        output_token_cost: float | NotGiven = NOT_GIVEN,
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        reasoning_token_count: int | NotGiven = NOT_GIVEN,
        response_quality_score: float | NotGiven = NOT_GIVEN,
        skip_reason: Literal[
            "FREE_TIER",
            "RATE_LIMITED",
            "QUOTA_EXCEEDED",
            "CONTENT_POLICY_VIOLATION",
            "CAPACITY_UNAVAILABLE",
            "SERVICE_UNAVAILABLE",
        ]
        | NotGiven = NOT_GIVEN,
        subscriber: ai_create_completion_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email_source: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        system_fingerprint: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        temperature: float | NotGiven = NOT_GIVEN,
        time_to_first_token: int | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        skill_invocation_trigger: str | NotGiven = NOT_GIVEN,
        skill_kind: str | NotGiven = NOT_GIVEN,
        skill_marketplace_name: str | NotGiven = NOT_GIVEN,
        skill_name: str | NotGiven = NOT_GIVEN,
        skill_plugin_name: str | NotGiven = NOT_GIVEN,
        skill_source: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        system_prompt: str | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        subscription_tier: str | NotGiven = NOT_GIVEN,
        cost_multiplier: float | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an LLM completion

        Args:
          completion_start_time: Time to first token for streaming requests

          cost_type: Cost type for the completion

          input_token_count: The count of consumed input tokens

          is_streamed: Indicates if the completion was streamed

          model: The model used for generating the LLM completion

          output_token_count: The count of consumed output tokens

          provider: Vendor providing the LLM completion service

          request_duration: The duration of the request in milliseconds

          request_time: The timestamp when the request was made

          response_time: The timestamp when the response was generated. If streaming, this is the time to
              first token

          stop_reason: The reason for stopping the completion

          total_token_count: The total number of tokens

          transaction_id: The unique identifier of the LLM completion transaction

          agent: The AI agent that is making the request

          billing_skipped: If true, backend returns $0 cost

          cache_creation12h_token_count: The number of cached creation tokens written with a 12 hour TTL. This is a
              breakdown of cache_creation_token_count, which remains the aggregate across
              every TTL.

          cache_creation1h_token_count: The number of cached creation tokens written with a 1 hour TTL. This is a
              breakdown of cache_creation_token_count, which remains the aggregate across
              every TTL.

          cache_creation5m_token_count: The number of cached creation tokens written with a 5 minute TTL. This is a
              breakdown of cache_creation_token_count, which remains the aggregate across
              every TTL.

          cache_creation_token_cost: The cache creation token cost associated with the LLM completion. Note that if
              you send a valuefor this parameter in your request, it will override Revenium's
              automatic calculation of tokencost by AI model.

          cache_creation_token_count: The number of cached creation tokens in the completion

          cache_read_token_cost: The cache read token cost associated with the LLM completion. Note that if you
              send a valuefor this parameter in your request, it will override Revenium's
              automatic calculation of tokencost by AI model.

          cache_read_token_count: The number of cached read tokens in the completion

          coding_assistant_account_uuid: Unique identifier of the coding assistant account that produced this
              completion. Caller-supplied attribution: the middleware cannot infer it, so it
              is read from usage_metadata.

          effort: The reasoning effort level requested of the model. Free-form string, not
              an enum: the value is passed through unchanged -- it is not lowercased or
              otherwise coerced -- and the backend validates it (at most 16 characters
              matching ^[A-Za-z0-9_-]+$).

          client_surface: The first-party app that sent this coding-assistant call, for example
              claude-code (terminal CLI) or claude-code-desktop (desktop app); the backend
              owns the vocabulary (max 64 chars)

          entrypoint: How the coding assistant that made this call was launched, for example cli,
              sdk-cli, sdk-ts, sdk-py, claude-vscode or claude-in-slack; other values of the
              same shape are stored as sent (1 to 64 letters, digits, dots, hyphens or
              underscores)

          ccr_session_id: The Claude Code cloud session this call ran in, so its completions can be
              grouped by session (1 to 128 letters, digits, hyphens or underscores)

          inference_geo: Where the provider reports the inference ran, for example us; sent as
              given, the backend normalizes it (1 to 16 letters, digits, hyphens or
              underscores)

          prompt_id: Identifier of the user prompt that produced this completion, so every call
              made while serving one prompt can be grouped (max 64 chars)

          prompt_length: Length of the user prompt that produced this completion

          query_source: Where the query originated, as reported by the caller (max 128 chars)

          speed: The speed mode the completion was served in (for example fast or normal);
              the backend owns the vocabulary (max 16 chars)

          subagent_type: Type of the subagent that issued this completion (max 128 chars)

          error_code: HTTP error code if the operation failed

          error_reason: The details of the error that occurred during the LLM completion

          input_token_cost: The input token cost associated with the LLM completion

          mediation_latency: The latency, in milliseconds, of latency by an AI or API gateway

          middleware_source: The source middleware or SDK that generated this AI completion request

          model_host: The host that invoiced this call, as the platform's discount resolver spells
              it (e.g. 'bedrock', 'foundry', 'vertex', 'anthropic', or from LiteLLM 'azure',
              'openai', 'gemini', 'perplexity'), as reported by the client.

          model_source: The source of the AI model used for the completion

          operation_type: The type of operation performed

          organization_id: Populate the ID of the subscriber’s organization from your system to allow
              Revenium to track usage & costs by company. i.e. AcmeCorp. If several
              subscriberIds have the same organizationId, Revenium’s reporting will show usage
              for the entire organization broken down by subscriberId.

          output_token_cost: The output token cost associated with the LLM completion. Note that if you send
              a valuefor this parameter in your request, it will override Revenium's automatic
              calculation of tokencost by AI model. This option may not be available on all
              Revenium plans.

          product_id: Identifier of the product from your own system that you wish to use to correlate
              usage between Revenium & your application.

          reasoning_token_count: The number of reasoning tokens in the completion

          response_quality_score: The quality score of the response

          skip_reason: Reason why billing was skipped. The completions endpoint accepts its own
              member set; it is not the same list the audio, video and image endpoints
              accept.

          subscriber: The subscriber metadata

          subscriber_email_source: How the subscriber email attribute was sourced client-side (e.g.
              'cli-flag', 'env', 'custom-env', 'git', 'manual'). Diagnostic provenance
              metadata only, not the email itself.

          subscription_id: Unique identifier of the subscription from your own system that you wish to use
              to correlate usage between Revenium & your application.

          system_fingerprint: A unique identifier that represents the statistical signature of the language
              model that generated a specific chat completion. This fingerprint can be used
              for model attribution, debugging, and monitoring model behavior across request

          task_type: If you wish to track the costs or performance of a specific task and compare the
              values over time or compare the performance across AI models or vendors, use a
              consistent taskType for all related tasks.

          temperature: The temperature setting used for the LLM completion

          time_to_first_token: The time to first token in milliseconds

          total_cost: The total cost associated with the LLM completion. Note that if you send a
              valuefor this parameter in your request, it will override Revenium's automatic
              calculation of tokencost by AI model.

          trace_id: Trace multiple LLM calls belonging to same overall request

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          environment: Deployment environment identifier (e.g., 'production', 'staging',
              'development')

          operation_subtype: Additional operation detail (e.g., 'function_call', 'sql_query')

          parent_transaction_id: Link to parent transaction for distributed tracing

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          trace_name: Human-readable label for this trace instance (max 256 chars)

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          skill_invocation_trigger: What triggered the skill invocation (max 32 chars; common
              values: user-slash, claude-proactive, nested-skill)

          skill_kind: The kind of skill that produced this AI call (accepted value: workflow;
              omit otherwise)

          skill_marketplace_name: Name of the marketplace the skill was installed from (max 256 chars)

          skill_name: Name of the skill that produced this AI call (max 256 chars)

          skill_plugin_name: Name of the plugin that provides the skill (max 256 chars)

          skill_source: Where the skill was loaded from - accepted values: bundled,
              projectSettings, userSettings, plugin (case-sensitive)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          trace_type: Categorical identifier for grouping workflows (alphanumeric, hyphens,
              underscores; max 128 chars)

          transaction_name: Human-friendly name for this operation

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this completion is billed at

          subscription_tier: The subscription tier in effect for this completion

          cost_multiplier: Multiplier applied to the calculated cost of this completion

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return self._post(
            "/v2/ai/completions",
            body=maybe_transform(
                _accepted_completion({
                    "completion_start_time": completion_start_time,
                    "cost_type": cost_type,
                    "input_token_count": input_token_count,
                    "is_streamed": is_streamed,
                    "model": model,
                    "output_token_count": output_token_count,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "stop_reason": stop_reason,
                    "total_token_count": total_token_count,
                    "transaction_id": transaction_id,
                    "agent": agent,
                    "billing_skipped": billing_skipped,
                    "cache_creation12h_token_count": cache_creation12h_token_count,
                    "cache_creation1h_token_count": cache_creation1h_token_count,
                    "cache_creation5m_token_count": cache_creation5m_token_count,
                    "cache_creation_token_cost": cache_creation_token_cost,
                    "cache_creation_token_count": cache_creation_token_count,
                    "cache_read_token_cost": cache_read_token_cost,
                    "cache_read_token_count": cache_read_token_count,
                    "coding_assistant_account_uuid": coding_assistant_account_uuid,
                    "effort": effort,
                    "client_surface": client_surface,
                    "entrypoint": entrypoint,
                    "ccr_session_id": ccr_session_id,
                    "inference_geo": inference_geo,
                    "prompt_id": prompt_id,
                    "prompt_length": prompt_length,
                    "query_source": query_source,
                    "speed": speed,
                    "subagent_type": subagent_type,
                    "error_code": error_code,
                    "error_reason": error_reason,
                    "input_token_cost": input_token_cost,
                    "mediation_latency": mediation_latency,
                    "middleware_source": middleware_source,
                    "model_host": model_host,
                    "model_source": model_source,
                    "operation_type": operation_type,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "output_token_cost": output_token_cost,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "reasoning_token_count": reasoning_token_count,
                    "response_quality_score": response_quality_score,
                    "skip_reason": skip_reason,
                    "subscriber": subscriber_with_credential_alias(subscriber, credential_alias),
                    "subscriber_email_source": subscriber_email_source,
                    "subscription_id": subscription_id,
                    "system_fingerprint": system_fingerprint,
                    "task_type": task_type,
                    "temperature": temperature,
                    "time_to_first_token": time_to_first_token,
                    "total_cost": total_cost,
                    "trace_id": trace_id,
                    "environment": environment,
                    "operation_subtype": operation_subtype,
                    "parent_transaction_id": parent_transaction_id,
                    "region": region,
                    "retry_number": retry_number,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "skill_invocation_trigger": skill_invocation_trigger,
                    "skill_kind": skill_kind,
                    "skill_marketplace_name": skill_marketplace_name,
                    "skill_name": skill_name,
                    "skill_plugin_name": skill_plugin_name,
                    "skill_source": skill_source,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "trace_type": trace_type,
                    "transaction_name": transaction_name,
                    "system_prompt": system_prompt,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "subscription_tier": subscription_tier,
                    "cost_multiplier": cost_multiplier,
                }),
                ai_create_completion_params.AICreateCompletionParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )

    def create_audio(
        self,
        *,
        model: str,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        transaction_id: str,
        duration_seconds: float | NotGiven = NOT_GIVEN,
        character_count: int | NotGiven = NOT_GIVEN,
        input_audio_token_count: int | NotGiven = NOT_GIVEN,
        output_audio_token_count: int | NotGiven = NOT_GIVEN,
        input_token_count: int | NotGiven = NOT_GIVEN,
        output_token_count: int | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        billing_unit: Literal["PER_MINUTE", "PER_CHARACTER", "PER_TOKEN"] | NotGiven = NOT_GIVEN,
        language: str | NotGiven = NOT_GIVEN,
        voice: str | NotGiven = NOT_GIVEN,
        audio_format: str | NotGiven = NOT_GIVEN,
        quality: str | NotGiven = NOT_GIVEN,
        speed: float | NotGiven = NOT_GIVEN,
        sample_rate: int | NotGiven = NOT_GIVEN,
        response_format: str | NotGiven = NOT_GIVEN,
        source_language: str | NotGiven = NOT_GIVEN,
        target_language: str | NotGiven = NOT_GIVEN,
        is_realtime: bool | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        skip_reason: Literal["FREE_TIER", "RATE_LIMITED", "ERROR_RESPONSE", "INTERNAL_TEST"] | NotGiven = NOT_GIVEN,
        subscriber: ai_create_audio_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email: str | NotGiven = NOT_GIVEN,
        subscriber_id: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        agent: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        cost_type: Literal["AI"] | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an AI audio operation

        Args:
          model: The AI model identifier used for this audio operation

          provider: The underlying AI provider/vendor whose model is processing the request

          request_duration: The total duration of the AI audio request in milliseconds

          request_time: The timestamp when your application sent the request to the AI provider (ISO 8601 format)

          response_time: The timestamp when the AI audio operation finished (ISO 8601 format)

          transaction_id: The unique identifier of the audio transaction

          duration_seconds: Duration of the audio in seconds (required for transcription/translation operations)

          character_count: Number of characters in the text (required for TTS/speech operations)

          input_audio_token_count: Number of input audio tokens (for realtime audio operations)

          output_audio_token_count: Number of output audio tokens (for realtime audio operations)

          input_token_count: Number of input text tokens (for realtime audio operations)

          output_token_count: Number of output text tokens (for realtime audio operations)

          operation_subtype: Technical classification of the audio operation (transcription, translation, speech, tts, synthesis, realtime)

          billing_unit: How this operation should be billed

          language: Language code for the audio (e.g., 'en', 'es', 'fr')

          voice: Voice identifier for TTS operations (e.g., 'alloy', 'echo', 'fable')

          audio_format: Audio file format (e.g., 'mp3', 'wav', 'opus')

          quality: Audio quality setting (e.g., 'standard', 'hd')

          speed: Playback speed for TTS (typically 0.25 to 4.0)

          sample_rate: Audio sample rate in Hz (e.g., 16000, 44100)

          response_format: Response format for transcription (e.g., 'json', 'verbose_json', 'text', 'srt', 'vtt')

          source_language: Source language for translation operations

          target_language: Target language for translation operations

          is_realtime: Whether this is a real-time/streaming audio operation

          total_cost: The total cost in USD for this audio operation (overrides automatic calculation)

          error_reason: Error message or reason if the audio operation failed

          error_code: HTTP error code if the operation failed

          billing_skipped: If true, backend returns $0 cost

          skip_reason: Reason why billing was skipped

          subscriber: The subscriber metadata

          subscriber_email: The email address of the subscriber, sent as subscriber.email unless
              the subscriber already has an email

          subscriber_id: Unique identifier for the subscriber, sent as subscriber.id unless the
              subscriber already has an id

          subscription_id: Unique identifier of the subscription

          organization_id: ID of the subscriber's organization

          product_id: Identifier of the product

          trace_id: Trace multiple audio calls belonging to same overall request

          trace_type: Categorical identifier for grouping workflows

          trace_name: Human-readable label for this trace instance

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          operation_type: The type of operation performed

          input_messages: JSON string of input messages from the request (truncated to 50,000 characters if longer)

          output_response: The output response content (truncated to 50,000 characters if longer)

          prompts_truncated: Indicates if any prompt or response field was truncated due to length limits

          parent_transaction_id: Link to parent transaction for distributed tracing

          transaction_name: Human-friendly name for this operation

          task_type: Task type for tracking costs or performance

          agent: The AI agent that is making the request

          environment: Deployment environment identifier (e.g., 'production', 'staging', 'development')

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          middleware_source: The source middleware or SDK that generated this request

          model_source: The source of the AI model used

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this audio operation is billed at

          cost_type: Cost type for the audio operation

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return self._post(
            "/v2/ai/audio",
            body=maybe_transform(
                {
                    "model": model,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "transaction_id": transaction_id,
                    "duration_seconds": duration_seconds,
                    "character_count": character_count,
                    "input_audio_token_count": input_audio_token_count,
                    "output_audio_token_count": output_audio_token_count,
                    "input_token_count": input_token_count,
                    "output_token_count": output_token_count,
                    "operation_subtype": operation_subtype,
                    "billing_unit": billing_unit,
                    "language": language,
                    "voice": voice,
                    "audio_format": audio_format,
                    "quality": quality,
                    "speed": speed,
                    "sample_rate": sample_rate,
                    "response_format": response_format,
                    "source_language": source_language,
                    "target_language": target_language,
                    "is_realtime": is_realtime,
                    "total_cost": total_cost,
                    "error_reason": error_reason,
                    "error_code": error_code,
                    "billing_skipped": billing_skipped,
                    "skip_reason": skip_reason,
                    "subscriber": _media_subscriber(subscriber, subscriber_email, subscriber_id, credential_alias),
                    "subscription_id": subscription_id,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "trace_id": trace_id,
                    "trace_type": trace_type,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "operation_type": operation_type,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "parent_transaction_id": parent_transaction_id,
                    "transaction_name": transaction_name,
                    "task_type": task_type,
                    "agent": agent,
                    "environment": environment,
                    "region": region,
                    "retry_number": retry_number,
                    "middleware_source": middleware_source,
                    "model_source": model_source,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "cost_type": cost_type,
                },
                ai_create_audio_params.AICreateAudioParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )

    def create_video(
        self,
        *,
        model: str,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        transaction_id: str,
        duration_seconds: float,
        credits_consumed: float | NotGiven = NOT_GIVEN,
        requested_duration_seconds: float | NotGiven = NOT_GIVEN,
        credit_rate: float | NotGiven = NOT_GIVEN,
        fps: int | NotGiven = NOT_GIVEN,
        resolution: str | NotGiven = NOT_GIVEN,
        aspect_ratio: str | NotGiven = NOT_GIVEN,
        video_job_id: str | NotGiven = NOT_GIVEN,
        async_operation: bool | NotGiven = NOT_GIVEN,
        completion_status: Literal["SUCCESS", "PARTIAL_TIMEOUT", "FAILED"] | NotGiven = NOT_GIVEN,
        source_transaction_id: str | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        billing_unit: Literal["PER_IMAGE", "PER_MINUTE", "PER_SECOND", "PER_CHARACTER", "PER_TOKEN", "CREDITS"]
        | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        skip_reason: Literal["FREE_TIER", "RATE_LIMITED", "ERROR_RESPONSE", "INTERNAL_TEST"] | NotGiven = NOT_GIVEN,
        subscriber: ai_create_video_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email: str | NotGiven = NOT_GIVEN,
        subscriber_id: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        agent: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        priority_tier: str | NotGiven = NOT_GIVEN,
        cost_type: Literal["AI"] | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an AI video operation

        Args:
          model: The AI model identifier used for this video operation

          provider: The underlying AI provider/vendor whose model is processing the request

          request_duration: The total duration of the AI video request in milliseconds

          request_time: The timestamp when your application sent the request to the AI provider (ISO 8601 format)

          response_time: The timestamp when the AI video operation finished (ISO 8601 format)

          transaction_id: The unique identifier of the video transaction

          duration_seconds: Duration of the generated video in seconds

          credits_consumed: Number of credits consumed for this video generation

          requested_duration_seconds: The duration requested by the user (may differ from actual duration)

          credit_rate: The rate at which credits are consumed per second

          fps: Frames per second of the generated video

          resolution: Video resolution (e.g., '1080p', '720p', '4K')

          aspect_ratio: Aspect ratio of the generated media (e.g., '16:9')

          video_job_id: Unique identifier for the video generation job

          async_operation: Whether this was an asynchronous video generation operation

          completion_status: Terminal status of the video generation job

          source_transaction_id: Transaction ID of the source video this operation derives from (edit-and-regenerate lineage)

          operation_subtype: Technical classification of the video operation (e.g., 'generation', 'editing')

          billing_unit: How this operation should be billed

          total_cost: The total cost in USD for this video operation (overrides automatic calculation)

          error_reason: Error message or reason if the video operation failed

          error_code: HTTP error code if the operation failed

          billing_skipped: If true, backend returns $0 cost

          skip_reason: Reason why billing was skipped

          subscriber: The subscriber metadata

          subscriber_email: The email address of the subscriber, sent as subscriber.email unless
              the subscriber already has an email

          subscriber_id: Unique identifier for the subscriber, sent as subscriber.id unless the
              subscriber already has an id

          subscription_id: Unique identifier of the subscription

          organization_id: ID of the subscriber's organization

          product_id: Identifier of the product

          trace_id: Trace multiple video calls belonging to same overall request

          trace_type: Categorical identifier for grouping workflows

          trace_name: Human-readable label for this trace instance

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          operation_type: The type of operation performed

          input_messages: JSON string of input messages from the request (truncated to 50,000 characters if longer)

          output_response: The output response content (truncated to 50,000 characters if longer)

          prompts_truncated: Indicates if any prompt or response field was truncated due to length limits

          parent_transaction_id: Link to parent transaction for distributed tracing

          transaction_name: Human-friendly name for this operation

          task_type: Task type for tracking costs or performance

          agent: The AI agent that is making the request

          environment: Deployment environment identifier (e.g., 'production', 'staging', 'development')

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          middleware_source: The source middleware or SDK that generated this request

          model_source: The source of the AI model used

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this video operation is billed at

          priority_tier: The priority tier this video operation was queued at

          cost_type: Cost type for the video operation

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return self._post(
            "/v2/ai/video",
            body=maybe_transform(
                {
                    "model": model,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "transaction_id": transaction_id,
                    "duration_seconds": duration_seconds,
                    "credits_consumed": credits_consumed,
                    "requested_duration_seconds": requested_duration_seconds,
                    "credit_rate": credit_rate,
                    "fps": fps,
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "video_job_id": video_job_id,
                    "async_operation": async_operation,
                    "completion_status": completion_status,
                    "source_transaction_id": source_transaction_id,
                    "operation_subtype": operation_subtype,
                    "billing_unit": billing_unit,
                    "total_cost": total_cost,
                    "error_reason": error_reason,
                    "error_code": error_code,
                    "billing_skipped": billing_skipped,
                    "skip_reason": skip_reason,
                    "subscriber": _media_subscriber(subscriber, subscriber_email, subscriber_id, credential_alias),
                    "subscription_id": subscription_id,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "trace_id": trace_id,
                    "trace_type": trace_type,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "operation_type": operation_type,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "parent_transaction_id": parent_transaction_id,
                    "transaction_name": transaction_name,
                    "task_type": task_type,
                    "agent": agent,
                    "environment": environment,
                    "region": region,
                    "retry_number": retry_number,
                    "middleware_source": middleware_source,
                    "model_source": model_source,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "priority_tier": priority_tier,
                    "cost_type": cost_type,
                },
                ai_create_video_params.AICreateVideoParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )

    def create_image(
        self,
        *,
        model: str,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        transaction_id: str,
        requested_image_count: int,
        actual_image_count: int,
        resolution: str | NotGiven = NOT_GIVEN,
        aspect_ratio: str | NotGiven = NOT_GIVEN,
        quality: str | NotGiven = NOT_GIVEN,
        style: str | NotGiven = NOT_GIVEN,
        format: str | NotGiven = NOT_GIVEN,
        revised_prompt_provided: bool | NotGiven = NOT_GIVEN,
        source_image_provided: bool | NotGiven = NOT_GIVEN,
        source_transaction_id: str | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        billing_unit: Literal["PER_IMAGE", "PER_MINUTE", "PER_SECOND", "PER_CHARACTER", "PER_TOKEN", "CREDITS"]
        | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        skip_reason: Literal["FREE_TIER", "RATE_LIMITED", "ERROR_RESPONSE", "INTERNAL_TEST"] | NotGiven = NOT_GIVEN,
        subscriber: ai_create_image_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email: str | NotGiven = NOT_GIVEN,
        subscriber_id: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        agent: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        priority_tier: str | NotGiven = NOT_GIVEN,
        cost_type: Literal["AI"] | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an AI image operation

        Args:
          model: The AI model identifier used for this image operation

          provider: The underlying AI provider/vendor whose model is processing the request

          request_duration: The total duration of the AI image request in milliseconds

          request_time: The timestamp when your application sent the request to the AI provider (ISO 8601 format)

          response_time: The timestamp when the AI image operation finished (ISO 8601 format)

          transaction_id: The unique identifier of the image transaction

          requested_image_count: Number of images requested by the user

          actual_image_count: Number of images actually generated

          resolution: Image resolution (e.g., '1024x1024', '1792x1024', '512x512')

          aspect_ratio: Aspect ratio of the generated media (e.g., '16:9')

          quality: Image quality setting (e.g., 'standard', 'hd')

          style: Image style (e.g., 'vivid', 'natural')

          format: Image format (e.g., 'url', 'b64_json')

          revised_prompt_provided: Whether the AI provider returned a revised/improved version of the prompt

          source_image_provided: Whether the caller supplied a source image (edit and variation operations)

          source_transaction_id: Transaction ID of the source image this operation derives from (edit-and-regenerate lineage)

          operation_subtype: Technical classification of the image operation (e.g., 'generation', 'edit', 'variation')

          billing_unit: How this operation should be billed

          total_cost: The total cost in USD for this image operation (overrides automatic calculation)

          error_reason: Error message or reason if the image operation failed

          error_code: HTTP error code if the operation failed

          billing_skipped: If true, backend returns $0 cost

          skip_reason: Reason why billing was skipped

          subscriber: The subscriber metadata

          subscriber_email: The email address of the subscriber, sent as subscriber.email unless
              the subscriber already has an email

          subscriber_id: Unique identifier for the subscriber, sent as subscriber.id unless the
              subscriber already has an id

          subscription_id: Unique identifier of the subscription

          organization_id: ID of the subscriber's organization

          product_id: Identifier of the product

          trace_id: Trace multiple image calls belonging to same overall request

          trace_type: Categorical identifier for grouping workflows

          trace_name: Human-readable label for this trace instance

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          operation_type: The type of operation performed

          input_messages: JSON string of input messages from the request (truncated to 50,000 characters if longer)

          output_response: The output response content (truncated to 50,000 characters if longer)

          prompts_truncated: Indicates if any prompt or response field was truncated due to length limits

          parent_transaction_id: Link to parent transaction for distributed tracing

          transaction_name: Human-friendly name for this operation

          task_type: Task type for tracking costs or performance

          agent: The AI agent that is making the request

          environment: Deployment environment identifier (e.g., 'production', 'staging', 'development')

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          middleware_source: The source middleware or SDK that generated this request

          model_source: The source of the AI model used

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this image operation is billed at

          priority_tier: The priority tier this image operation was queued at

          cost_type: Cost type for the image operation

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return self._post(
            "/v2/ai/images",
            body=maybe_transform(
                {
                    "model": model,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "transaction_id": transaction_id,
                    "requested_image_count": requested_image_count,
                    "actual_image_count": actual_image_count,
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "quality": quality,
                    "style": style,
                    "format": format,
                    "revised_prompt_provided": revised_prompt_provided,
                    "source_image_provided": source_image_provided,
                    "source_transaction_id": source_transaction_id,
                    "operation_subtype": operation_subtype,
                    "billing_unit": billing_unit,
                    "total_cost": total_cost,
                    "error_reason": error_reason,
                    "error_code": error_code,
                    "billing_skipped": billing_skipped,
                    "skip_reason": skip_reason,
                    "subscriber": _media_subscriber(subscriber, subscriber_email, subscriber_id, credential_alias),
                    "subscription_id": subscription_id,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "trace_id": trace_id,
                    "trace_type": trace_type,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "operation_type": operation_type,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "parent_transaction_id": parent_transaction_id,
                    "transaction_name": transaction_name,
                    "task_type": task_type,
                    "agent": agent,
                    "environment": environment,
                    "region": region,
                    "retry_number": retry_number,
                    "middleware_source": middleware_source,
                    "model_source": model_source,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "priority_tier": priority_tier,
                    "cost_type": cost_type,
                },
                ai_create_image_params.AICreateImageParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )


class AsyncAIResource(AsyncAPIResource):
    @cached_property
    def with_raw_response(self) -> AsyncAIResourceWithRawResponse:
        """
        This property can be used as a prefix for any HTTP method call to return
        the raw response object instead of the parsed content.

        For more information, see https://www.github.com/revenium/revenium-metering-python#accessing-raw-response-data-eg-headers
        """
        return AsyncAIResourceWithRawResponse(self)

    @cached_property
    def with_streaming_response(self) -> AsyncAIResourceWithStreamingResponse:
        """
        An alternative to `.with_raw_response` that doesn't eagerly read the response body.

        For more information, see https://www.github.com/revenium/revenium-metering-python#with_streaming_response
        """
        return AsyncAIResourceWithStreamingResponse(self)

    async def create_completion(
        self,
        *,
        completion_start_time: str,
        cost_type: Literal["AI"],
        input_token_count: int,
        is_streamed: bool,
        model: str,
        output_token_count: int,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        stop_reason: Literal[
            "END",
            "END_SEQUENCE",
            "TIMEOUT",
            "TOKEN_LIMIT",
            "COST_LIMIT",
            "COMPLETION_LIMIT",
            "ERROR",
            "CANCELLED",
            "CONTENT_FILTER",
        ],
        total_token_count: int,
        transaction_id: str,
        agent: str | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        cache_creation12h_token_count: int | NotGiven = NOT_GIVEN,
        cache_creation1h_token_count: int | NotGiven = NOT_GIVEN,
        cache_creation5m_token_count: int | NotGiven = NOT_GIVEN,
        cache_creation_token_cost: float | NotGiven = NOT_GIVEN,
        cache_creation_token_count: int | NotGiven = NOT_GIVEN,
        cache_read_token_cost: float | NotGiven = NOT_GIVEN,
        cache_read_token_count: int | NotGiven = NOT_GIVEN,
        coding_assistant_account_uuid: str | NotGiven = NOT_GIVEN,
        effort: str | NotGiven = NOT_GIVEN,
        client_surface: str | NotGiven = NOT_GIVEN,
        entrypoint: str | NotGiven = NOT_GIVEN,
        ccr_session_id: str | NotGiven = NOT_GIVEN,
        inference_geo: str | NotGiven = NOT_GIVEN,
        prompt_id: str | NotGiven = NOT_GIVEN,
        prompt_length: int | NotGiven = NOT_GIVEN,
        query_source: str | NotGiven = NOT_GIVEN,
        speed: str | NotGiven = NOT_GIVEN,
        subagent_type: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        input_token_cost: float | NotGiven = NOT_GIVEN,
        mediation_latency: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_host: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        output_token_cost: float | NotGiven = NOT_GIVEN,
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        reasoning_token_count: int | NotGiven = NOT_GIVEN,
        response_quality_score: float | NotGiven = NOT_GIVEN,
        skip_reason: Literal[
            "FREE_TIER",
            "RATE_LIMITED",
            "QUOTA_EXCEEDED",
            "CONTENT_POLICY_VIOLATION",
            "CAPACITY_UNAVAILABLE",
            "SERVICE_UNAVAILABLE",
        ]
        | NotGiven = NOT_GIVEN,
        subscriber: ai_create_completion_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email_source: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        system_fingerprint: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        temperature: float | NotGiven = NOT_GIVEN,
        time_to_first_token: int | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        skill_invocation_trigger: str | NotGiven = NOT_GIVEN,
        skill_kind: str | NotGiven = NOT_GIVEN,
        skill_marketplace_name: str | NotGiven = NOT_GIVEN,
        skill_name: str | NotGiven = NOT_GIVEN,
        skill_plugin_name: str | NotGiven = NOT_GIVEN,
        skill_source: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        system_prompt: str | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        subscription_tier: str | NotGiven = NOT_GIVEN,
        cost_multiplier: float | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an LLM completion

        Args:
          completion_start_time: Time to first token for streaming requests

          cost_type: Cost type for the completion

          input_token_count: The count of consumed input tokens

          is_streamed: Indicates if the completion was streamed

          model: The model used for generating the LLM completion

          output_token_count: The count of consumed output tokens

          provider: Vendor providing the LLM completion service

          request_duration: The duration of the request in milliseconds

          request_time: The timestamp when the request was made

          response_time: The timestamp when the response was generated. If streaming, this is the time to
              first token

          stop_reason: The reason for stopping the completion

          total_token_count: The total number of tokens

          transaction_id: The unique identifier of the LLM completion transaction

          agent: The AI agent that is making the request

          billing_skipped: If true, backend returns $0 cost

          cache_creation12h_token_count: The number of cached creation tokens written with a 12 hour TTL. This is a
              breakdown of cache_creation_token_count, which remains the aggregate across
              every TTL.

          cache_creation1h_token_count: The number of cached creation tokens written with a 1 hour TTL. This is a
              breakdown of cache_creation_token_count, which remains the aggregate across
              every TTL.

          cache_creation5m_token_count: The number of cached creation tokens written with a 5 minute TTL. This is a
              breakdown of cache_creation_token_count, which remains the aggregate across
              every TTL.

          cache_creation_token_cost: The cache creation token cost associated with the LLM completion. Note that if
              you send a valuefor this parameter in your request, it will override Revenium's
              automatic calculation of tokencost by AI model.

          cache_creation_token_count: The number of cached creation tokens in the completion

          cache_read_token_cost: The cache read token cost associated with the LLM completion. Note that if you
              send a valuefor this parameter in your request, it will override Revenium's
              automatic calculation of tokencost by AI model.

          cache_read_token_count: The number of cached read tokens in the completion

          coding_assistant_account_uuid: Unique identifier of the coding assistant account that produced this
              completion. Caller-supplied attribution: the middleware cannot infer it, so it
              is read from usage_metadata.

          effort: The reasoning effort level requested of the model. Free-form string, not
              an enum: the value is passed through unchanged -- it is not lowercased or
              otherwise coerced -- and the backend validates it (at most 16 characters
              matching ^[A-Za-z0-9_-]+$).

          client_surface: The first-party app that sent this coding-assistant call, for example
              claude-code (terminal CLI) or claude-code-desktop (desktop app); the backend
              owns the vocabulary (max 64 chars)

          entrypoint: How the coding assistant that made this call was launched, for example cli,
              sdk-cli, sdk-ts, sdk-py, claude-vscode or claude-in-slack; other values of the
              same shape are stored as sent (1 to 64 letters, digits, dots, hyphens or
              underscores)

          ccr_session_id: The Claude Code cloud session this call ran in, so its completions can be
              grouped by session (1 to 128 letters, digits, hyphens or underscores)

          inference_geo: Where the provider reports the inference ran, for example us; sent as
              given, the backend normalizes it (1 to 16 letters, digits, hyphens or
              underscores)

          prompt_id: Identifier of the user prompt that produced this completion, so every call
              made while serving one prompt can be grouped (max 64 chars)

          prompt_length: Length of the user prompt that produced this completion

          query_source: Where the query originated, as reported by the caller (max 128 chars)

          speed: The speed mode the completion was served in (for example fast or normal);
              the backend owns the vocabulary (max 16 chars)

          subagent_type: Type of the subagent that issued this completion (max 128 chars)

          error_code: HTTP error code if the operation failed

          error_reason: The details of the error that occurred during the LLM completion

          input_token_cost: The input token cost associated with the LLM completion

          mediation_latency: The latency, in milliseconds, of latency by an AI or API gateway

          middleware_source: The source middleware or SDK that generated this AI completion request

          model_host: The host that invoiced this call, as the platform's discount resolver spells
              it (e.g. 'bedrock', 'foundry', 'vertex', 'anthropic', or from LiteLLM 'azure',
              'openai', 'gemini', 'perplexity'), as reported by the client.

          model_source: The source of the AI model used for the completion

          operation_type: The type of operation performed

          organization_id: Populate the ID of the subscriber’s organization from your system to allow
              Revenium to track usage & costs by company. i.e. AcmeCorp. If several
              subscriberIds have the same organizationId, Revenium’s reporting will show usage
              for the entire organization broken down by subscriberId.

          output_token_cost: The output token cost associated with the LLM completion. Note that if you send
              a valuefor this parameter in your request, it will override Revenium's automatic
              calculation of tokencost by AI model. This option may not be available on all
              Revenium plans.

          product_id: Identifier of the product from your own system that you wish to use to correlate
              usage between Revenium & your application.

          reasoning_token_count: The number of reasoning tokens in the completion

          response_quality_score: The quality score of the response

          skip_reason: Reason why billing was skipped. The completions endpoint accepts its own
              member set; it is not the same list the audio, video and image endpoints
              accept.

          subscriber: The subscriber metadata

          subscriber_email_source: How the subscriber email attribute was sourced client-side (e.g.
              'cli-flag', 'env', 'custom-env', 'git', 'manual'). Diagnostic provenance
              metadata only, not the email itself.

          subscription_id: Unique identifier of the subscription from your own system that you wish to use
              to correlate usage between Revenium & your application.

          system_fingerprint: A unique identifier that represents the statistical signature of the language
              model that generated a specific chat completion. This fingerprint can be used
              for model attribution, debugging, and monitoring model behavior across request

          task_type: If you wish to track the costs or performance of a specific task and compare the
              values over time or compare the performance across AI models or vendors, use a
              consistent taskType for all related tasks.

          temperature: The temperature setting used for the LLM completion

          time_to_first_token: The time to first token in milliseconds

          total_cost: The total cost associated with the LLM completion. Note that if you send a
              valuefor this parameter in your request, it will override Revenium's automatic
              calculation of tokencost by AI model.

          trace_id: Trace multiple LLM calls belonging to same overall request

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          environment: Deployment environment identifier (e.g., 'production', 'staging',
              'development')

          operation_subtype: Additional operation detail (e.g., 'function_call', 'sql_query')

          parent_transaction_id: Link to parent transaction for distributed tracing

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          trace_name: Human-readable label for this trace instance (max 256 chars)

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          skill_invocation_trigger: What triggered the skill invocation (max 32 chars; common
              values: user-slash, claude-proactive, nested-skill)

          skill_kind: The kind of skill that produced this AI call (accepted value: workflow;
              omit otherwise)

          skill_marketplace_name: Name of the marketplace the skill was installed from (max 256 chars)

          skill_name: Name of the skill that produced this AI call (max 256 chars)

          skill_plugin_name: Name of the plugin that provides the skill (max 256 chars)

          skill_source: Where the skill was loaded from - accepted values: bundled,
              projectSettings, userSettings, plugin (case-sensitive)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          trace_type: Categorical identifier for grouping workflows (alphanumeric, hyphens,
              underscores; max 128 chars)

          transaction_name: Human-friendly name for this operation

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this completion is billed at

          subscription_tier: The subscription tier in effect for this completion

          cost_multiplier: Multiplier applied to the calculated cost of this completion

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return await self._post(
            "/v2/ai/completions",
            body=await async_maybe_transform(
                _accepted_completion({
                    "completion_start_time": completion_start_time,
                    "cost_type": cost_type,
                    "input_token_count": input_token_count,
                    "is_streamed": is_streamed,
                    "model": model,
                    "output_token_count": output_token_count,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "stop_reason": stop_reason,
                    "total_token_count": total_token_count,
                    "transaction_id": transaction_id,
                    "agent": agent,
                    "billing_skipped": billing_skipped,
                    "cache_creation12h_token_count": cache_creation12h_token_count,
                    "cache_creation1h_token_count": cache_creation1h_token_count,
                    "cache_creation5m_token_count": cache_creation5m_token_count,
                    "cache_creation_token_cost": cache_creation_token_cost,
                    "cache_creation_token_count": cache_creation_token_count,
                    "cache_read_token_cost": cache_read_token_cost,
                    "cache_read_token_count": cache_read_token_count,
                    "coding_assistant_account_uuid": coding_assistant_account_uuid,
                    "effort": effort,
                    "client_surface": client_surface,
                    "entrypoint": entrypoint,
                    "ccr_session_id": ccr_session_id,
                    "inference_geo": inference_geo,
                    "prompt_id": prompt_id,
                    "prompt_length": prompt_length,
                    "query_source": query_source,
                    "speed": speed,
                    "subagent_type": subagent_type,
                    "error_code": error_code,
                    "error_reason": error_reason,
                    "input_token_cost": input_token_cost,
                    "mediation_latency": mediation_latency,
                    "middleware_source": middleware_source,
                    "model_host": model_host,
                    "model_source": model_source,
                    "operation_type": operation_type,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "output_token_cost": output_token_cost,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "reasoning_token_count": reasoning_token_count,
                    "response_quality_score": response_quality_score,
                    "skip_reason": skip_reason,
                    "subscriber": subscriber_with_credential_alias(subscriber, credential_alias),
                    "subscriber_email_source": subscriber_email_source,
                    "subscription_id": subscription_id,
                    "system_fingerprint": system_fingerprint,
                    "task_type": task_type,
                    "temperature": temperature,
                    "time_to_first_token": time_to_first_token,
                    "total_cost": total_cost,
                    "trace_id": trace_id,
                    "environment": environment,
                    "operation_subtype": operation_subtype,
                    "parent_transaction_id": parent_transaction_id,
                    "region": region,
                    "retry_number": retry_number,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "skill_invocation_trigger": skill_invocation_trigger,
                    "skill_kind": skill_kind,
                    "skill_marketplace_name": skill_marketplace_name,
                    "skill_name": skill_name,
                    "skill_plugin_name": skill_plugin_name,
                    "skill_source": skill_source,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "trace_type": trace_type,
                    "transaction_name": transaction_name,
                    "system_prompt": system_prompt,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "subscription_tier": subscription_tier,
                    "cost_multiplier": cost_multiplier,
                }),
                ai_create_completion_params.AICreateCompletionParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )

    async def create_audio(
        self,
        *,
        model: str,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        transaction_id: str,
        duration_seconds: float | NotGiven = NOT_GIVEN,
        character_count: int | NotGiven = NOT_GIVEN,
        input_audio_token_count: int | NotGiven = NOT_GIVEN,
        output_audio_token_count: int | NotGiven = NOT_GIVEN,
        input_token_count: int | NotGiven = NOT_GIVEN,
        output_token_count: int | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        billing_unit: Literal["PER_MINUTE", "PER_CHARACTER", "PER_TOKEN"] | NotGiven = NOT_GIVEN,
        language: str | NotGiven = NOT_GIVEN,
        voice: str | NotGiven = NOT_GIVEN,
        audio_format: str | NotGiven = NOT_GIVEN,
        quality: str | NotGiven = NOT_GIVEN,
        speed: float | NotGiven = NOT_GIVEN,
        sample_rate: int | NotGiven = NOT_GIVEN,
        response_format: str | NotGiven = NOT_GIVEN,
        source_language: str | NotGiven = NOT_GIVEN,
        target_language: str | NotGiven = NOT_GIVEN,
        is_realtime: bool | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        skip_reason: Literal["FREE_TIER", "RATE_LIMITED", "ERROR_RESPONSE", "INTERNAL_TEST"] | NotGiven = NOT_GIVEN,
        subscriber: ai_create_audio_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email: str | NotGiven = NOT_GIVEN,
        subscriber_id: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        agent: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        cost_type: Literal["AI"] | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an AI audio operation

        Args:
          model: The AI model identifier used for this audio operation

          provider: The underlying AI provider/vendor whose model is processing the request

          request_duration: The total duration of the AI audio request in milliseconds

          request_time: The timestamp when your application sent the request to the AI provider (ISO 8601 format)

          response_time: The timestamp when the AI audio operation finished (ISO 8601 format)

          transaction_id: The unique identifier of the audio transaction

          duration_seconds: Duration of the audio in seconds (required for transcription/translation operations)

          character_count: Number of characters in the text (required for TTS/speech operations)

          input_audio_token_count: Number of input audio tokens (for realtime audio operations)

          output_audio_token_count: Number of output audio tokens (for realtime audio operations)

          input_token_count: Number of input text tokens (for realtime audio operations)

          output_token_count: Number of output text tokens (for realtime audio operations)

          operation_subtype: Technical classification of the audio operation (transcription, translation, speech, tts, synthesis, realtime)

          billing_unit: How this operation should be billed

          language: Language code for the audio (e.g., 'en', 'es', 'fr')

          voice: Voice identifier for TTS operations (e.g., 'alloy', 'echo', 'fable')

          audio_format: Audio file format (e.g., 'mp3', 'wav', 'opus')

          quality: Audio quality setting (e.g., 'standard', 'hd')

          speed: Playback speed for TTS (typically 0.25 to 4.0)

          sample_rate: Audio sample rate in Hz (e.g., 16000, 44100)

          response_format: Response format for transcription (e.g., 'json', 'verbose_json', 'text', 'srt', 'vtt')

          source_language: Source language for translation operations

          target_language: Target language for translation operations

          is_realtime: Whether this is a real-time/streaming audio operation

          total_cost: The total cost in USD for this audio operation (overrides automatic calculation)

          error_reason: Error message or reason if the audio operation failed

          error_code: HTTP error code if the operation failed

          billing_skipped: If true, backend returns $0 cost

          skip_reason: Reason why billing was skipped

          subscriber: The subscriber metadata

          subscriber_email: The email address of the subscriber, sent as subscriber.email unless
              the subscriber already has an email

          subscriber_id: Unique identifier for the subscriber, sent as subscriber.id unless the
              subscriber already has an id

          subscription_id: Unique identifier of the subscription

          organization_id: ID of the subscriber's organization

          product_id: Identifier of the product

          trace_id: Trace multiple audio calls belonging to same overall request

          trace_type: Categorical identifier for grouping workflows

          trace_name: Human-readable label for this trace instance

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          operation_type: The type of operation performed

          input_messages: JSON string of input messages from the request (truncated to 50,000 characters if longer)

          output_response: The output response content (truncated to 50,000 characters if longer)

          prompts_truncated: Indicates if any prompt or response field was truncated due to length limits

          parent_transaction_id: Link to parent transaction for distributed tracing

          transaction_name: Human-friendly name for this operation

          task_type: Task type for tracking costs or performance

          agent: The AI agent that is making the request

          environment: Deployment environment identifier (e.g., 'production', 'staging', 'development')

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          middleware_source: The source middleware or SDK that generated this request

          model_source: The source of the AI model used

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this audio operation is billed at

          cost_type: Cost type for the audio operation

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return await self._post(
            "/v2/ai/audio",
            body=await async_maybe_transform(
                {
                    "model": model,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "transaction_id": transaction_id,
                    "duration_seconds": duration_seconds,
                    "character_count": character_count,
                    "input_audio_token_count": input_audio_token_count,
                    "output_audio_token_count": output_audio_token_count,
                    "input_token_count": input_token_count,
                    "output_token_count": output_token_count,
                    "operation_subtype": operation_subtype,
                    "billing_unit": billing_unit,
                    "language": language,
                    "voice": voice,
                    "audio_format": audio_format,
                    "quality": quality,
                    "speed": speed,
                    "sample_rate": sample_rate,
                    "response_format": response_format,
                    "source_language": source_language,
                    "target_language": target_language,
                    "is_realtime": is_realtime,
                    "total_cost": total_cost,
                    "error_reason": error_reason,
                    "error_code": error_code,
                    "billing_skipped": billing_skipped,
                    "skip_reason": skip_reason,
                    "subscriber": _media_subscriber(subscriber, subscriber_email, subscriber_id, credential_alias),
                    "subscription_id": subscription_id,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "trace_id": trace_id,
                    "trace_type": trace_type,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "operation_type": operation_type,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "parent_transaction_id": parent_transaction_id,
                    "transaction_name": transaction_name,
                    "task_type": task_type,
                    "agent": agent,
                    "environment": environment,
                    "region": region,
                    "retry_number": retry_number,
                    "middleware_source": middleware_source,
                    "model_source": model_source,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "cost_type": cost_type,
                },
                ai_create_audio_params.AICreateAudioParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )

    async def create_video(
        self,
        *,
        model: str,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        transaction_id: str,
        duration_seconds: float,
        credits_consumed: float | NotGiven = NOT_GIVEN,
        requested_duration_seconds: float | NotGiven = NOT_GIVEN,
        credit_rate: float | NotGiven = NOT_GIVEN,
        fps: int | NotGiven = NOT_GIVEN,
        resolution: str | NotGiven = NOT_GIVEN,
        aspect_ratio: str | NotGiven = NOT_GIVEN,
        video_job_id: str | NotGiven = NOT_GIVEN,
        async_operation: bool | NotGiven = NOT_GIVEN,
        completion_status: Literal["SUCCESS", "PARTIAL_TIMEOUT", "FAILED"] | NotGiven = NOT_GIVEN,
        source_transaction_id: str | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        billing_unit: Literal["PER_IMAGE", "PER_MINUTE", "PER_SECOND", "PER_CHARACTER", "PER_TOKEN", "CREDITS"]
        | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        skip_reason: Literal["FREE_TIER", "RATE_LIMITED", "ERROR_RESPONSE", "INTERNAL_TEST"] | NotGiven = NOT_GIVEN,
        subscriber: ai_create_video_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email: str | NotGiven = NOT_GIVEN,
        subscriber_id: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        agent: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        priority_tier: str | NotGiven = NOT_GIVEN,
        cost_type: Literal["AI"] | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an AI video operation

        Args:
          model: The AI model identifier used for this video operation

          provider: The underlying AI provider/vendor whose model is processing the request

          request_duration: The total duration of the AI video request in milliseconds

          request_time: The timestamp when your application sent the request to the AI provider (ISO 8601 format)

          response_time: The timestamp when the AI video operation finished (ISO 8601 format)

          transaction_id: The unique identifier of the video transaction

          duration_seconds: Duration of the generated video in seconds

          credits_consumed: Number of credits consumed for this video generation

          requested_duration_seconds: The duration requested by the user (may differ from actual duration)

          credit_rate: The rate at which credits are consumed per second

          fps: Frames per second of the generated video

          resolution: Video resolution (e.g., '1080p', '720p', '4K')

          aspect_ratio: Aspect ratio of the generated media (e.g., '16:9')

          video_job_id: Unique identifier for the video generation job

          async_operation: Whether this was an asynchronous video generation operation

          completion_status: Terminal status of the video generation job

          source_transaction_id: Transaction ID of the source video this operation derives from (edit-and-regenerate lineage)

          operation_subtype: Technical classification of the video operation (e.g., 'generation', 'editing')

          billing_unit: How this operation should be billed

          total_cost: The total cost in USD for this video operation (overrides automatic calculation)

          error_reason: Error message or reason if the video operation failed

          error_code: HTTP error code if the operation failed

          billing_skipped: If true, backend returns $0 cost

          skip_reason: Reason why billing was skipped

          subscriber: The subscriber metadata

          subscriber_email: The email address of the subscriber, sent as subscriber.email unless
              the subscriber already has an email

          subscriber_id: Unique identifier for the subscriber, sent as subscriber.id unless the
              subscriber already has an id

          subscription_id: Unique identifier of the subscription

          organization_id: ID of the subscriber's organization

          product_id: Identifier of the product

          trace_id: Trace multiple video calls belonging to same overall request

          trace_type: Categorical identifier for grouping workflows

          trace_name: Human-readable label for this trace instance

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          operation_type: The type of operation performed

          input_messages: JSON string of input messages from the request (truncated to 50,000 characters if longer)

          output_response: The output response content (truncated to 50,000 characters if longer)

          prompts_truncated: Indicates if any prompt or response field was truncated due to length limits

          parent_transaction_id: Link to parent transaction for distributed tracing

          transaction_name: Human-friendly name for this operation

          task_type: Task type for tracking costs or performance

          agent: The AI agent that is making the request

          environment: Deployment environment identifier (e.g., 'production', 'staging', 'development')

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          middleware_source: The source middleware or SDK that generated this request

          model_source: The source of the AI model used

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this video operation is billed at

          priority_tier: The priority tier this video operation was queued at

          cost_type: Cost type for the video operation

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return await self._post(
            "/v2/ai/video",
            body=await async_maybe_transform(
                {
                    "model": model,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "transaction_id": transaction_id,
                    "duration_seconds": duration_seconds,
                    "credits_consumed": credits_consumed,
                    "requested_duration_seconds": requested_duration_seconds,
                    "credit_rate": credit_rate,
                    "fps": fps,
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "video_job_id": video_job_id,
                    "async_operation": async_operation,
                    "completion_status": completion_status,
                    "source_transaction_id": source_transaction_id,
                    "operation_subtype": operation_subtype,
                    "billing_unit": billing_unit,
                    "total_cost": total_cost,
                    "error_reason": error_reason,
                    "error_code": error_code,
                    "billing_skipped": billing_skipped,
                    "skip_reason": skip_reason,
                    "subscriber": _media_subscriber(subscriber, subscriber_email, subscriber_id, credential_alias),
                    "subscription_id": subscription_id,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "trace_id": trace_id,
                    "trace_type": trace_type,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "operation_type": operation_type,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "parent_transaction_id": parent_transaction_id,
                    "transaction_name": transaction_name,
                    "task_type": task_type,
                    "agent": agent,
                    "environment": environment,
                    "region": region,
                    "retry_number": retry_number,
                    "middleware_source": middleware_source,
                    "model_source": model_source,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "priority_tier": priority_tier,
                    "cost_type": cost_type,
                },
                ai_create_video_params.AICreateVideoParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )

    async def create_image(
        self,
        *,
        model: str,
        provider: str,
        request_duration: int,
        request_time: str,
        response_time: str,
        transaction_id: str,
        requested_image_count: int,
        actual_image_count: int,
        resolution: str | NotGiven = NOT_GIVEN,
        aspect_ratio: str | NotGiven = NOT_GIVEN,
        quality: str | NotGiven = NOT_GIVEN,
        style: str | NotGiven = NOT_GIVEN,
        format: str | NotGiven = NOT_GIVEN,
        revised_prompt_provided: bool | NotGiven = NOT_GIVEN,
        source_image_provided: bool | NotGiven = NOT_GIVEN,
        source_transaction_id: str | NotGiven = NOT_GIVEN,
        operation_subtype: str | NotGiven = NOT_GIVEN,
        billing_unit: Literal["PER_IMAGE", "PER_MINUTE", "PER_SECOND", "PER_CHARACTER", "PER_TOKEN", "CREDITS"]
        | NotGiven = NOT_GIVEN,
        total_cost: float | NotGiven = NOT_GIVEN,
        error_reason: str | NotGiven = NOT_GIVEN,
        error_code: int | NotGiven = NOT_GIVEN,
        billing_skipped: bool | NotGiven = NOT_GIVEN,
        skip_reason: Literal["FREE_TIER", "RATE_LIMITED", "ERROR_RESPONSE", "INTERNAL_TEST"] | NotGiven = NOT_GIVEN,
        subscriber: ai_create_image_params.Subscriber | NotGiven = NOT_GIVEN,
        subscriber_email: str | NotGiven = NOT_GIVEN,
        subscriber_id: str | NotGiven = NOT_GIVEN,
        subscription_id: str | NotGiven = NOT_GIVEN,
        organization_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use organization_name
        product_id: str | NotGiven = NOT_GIVEN,  # DEPRECATED: Use product_name
        organization_name: str | NotGiven = NOT_GIVEN,
        product_name: str | NotGiven = NOT_GIVEN,
        trace_id: str | NotGiven = NOT_GIVEN,
        trace_type: str | NotGiven = NOT_GIVEN,
        trace_name: str | NotGiven = NOT_GIVEN,
        ticket_id: str | NotGiven = NOT_GIVEN,
        agent_version: str | NotGiven = NOT_GIVEN,
        agentic_job_id: str | NotGiven = NOT_GIVEN,
        agentic_job_name: str | NotGiven = NOT_GIVEN,
        agentic_job_type: str | NotGiven = NOT_GIVEN,
        agentic_job_version: str | NotGiven = NOT_GIVEN,
        squad_id: str | NotGiven = NOT_GIVEN,
        squad_name: str | NotGiven = NOT_GIVEN,
        squad_role: str | NotGiven = NOT_GIVEN,
        operation_type: Literal["CHAT", "GENERATE", "EMBED", "CLASSIFY", "SUMMARIZE", "TRANSLATE", "TOOL_CALL", "RERANK", "SEARCH", "MODERATION", "VISION", "TRANSFORM", "GUARDRAIL", "AUDIO", "VIDEO", "IMAGE", "OTHER"]
        | NotGiven = NOT_GIVEN,
        input_messages: str | NotGiven = NOT_GIVEN,
        output_response: str | NotGiven = NOT_GIVEN,
        prompts_truncated: bool | NotGiven = NOT_GIVEN,
        parent_transaction_id: str | NotGiven = NOT_GIVEN,
        transaction_name: str | NotGiven = NOT_GIVEN,
        task_type: str | NotGiven = NOT_GIVEN,
        agent: str | NotGiven = NOT_GIVEN,
        environment: str | NotGiven = NOT_GIVEN,
        region: str | NotGiven = NOT_GIVEN,
        retry_number: int | NotGiven = NOT_GIVEN,
        middleware_source: str | NotGiven = NOT_GIVEN,
        model_source: str | NotGiven = NOT_GIVEN,
        credential_alias: str | NotGiven = NOT_GIVEN,
        actual_service_tier: str | NotGiven = NOT_GIVEN,
        requested_service_tier: str | NotGiven = NOT_GIVEN,
        pricing_tier: Literal["STANDARD", "BATCH"] | NotGiven = NOT_GIVEN,
        priority_tier: str | NotGiven = NOT_GIVEN,
        cost_type: Literal["AI"] | NotGiven = NOT_GIVEN,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> MeteringResponseResource:
        """
        Record the details of an AI image operation

        Args:
          model: The AI model identifier used for this image operation

          provider: The underlying AI provider/vendor whose model is processing the request

          request_duration: The total duration of the AI image request in milliseconds

          request_time: The timestamp when your application sent the request to the AI provider (ISO 8601 format)

          response_time: The timestamp when the AI image operation finished (ISO 8601 format)

          transaction_id: The unique identifier of the image transaction

          requested_image_count: Number of images requested by the user

          actual_image_count: Number of images actually generated

          resolution: Image resolution (e.g., '1024x1024', '1792x1024', '512x512')

          aspect_ratio: Aspect ratio of the generated media (e.g., '16:9')

          quality: Image quality setting (e.g., 'standard', 'hd')

          style: Image style (e.g., 'vivid', 'natural')

          format: Image format (e.g., 'url', 'b64_json')

          revised_prompt_provided: Whether the AI provider returned a revised/improved version of the prompt

          source_image_provided: Whether the caller supplied a source image (edit and variation operations)

          source_transaction_id: Transaction ID of the source image this operation derives from (edit-and-regenerate lineage)

          operation_subtype: Technical classification of the image operation (e.g., 'generation', 'edit', 'variation')

          billing_unit: How this operation should be billed

          total_cost: The total cost in USD for this image operation (overrides automatic calculation)

          error_reason: Error message or reason if the image operation failed

          error_code: HTTP error code if the operation failed

          billing_skipped: If true, backend returns $0 cost

          skip_reason: Reason why billing was skipped

          subscriber: The subscriber metadata

          subscriber_email: The email address of the subscriber, sent as subscriber.email unless
              the subscriber already has an email

          subscriber_id: Unique identifier for the subscriber, sent as subscriber.id unless the
              subscriber already has an id

          subscription_id: Unique identifier of the subscription

          organization_id: ID of the subscriber's organization

          product_id: Identifier of the product

          trace_id: Trace multiple image calls belonging to same overall request

          trace_type: Categorical identifier for grouping workflows

          trace_name: Human-readable label for this trace instance

          ticket_id: External ticket or issue ID (e.g. Jira, Linear) for cost attribution per ticket (max 256 chars)

          agent_version: Version of the AI agent that produced this call, for cost attribution per agent version (max 64 chars)

          agentic_job_id: Unique identifier of the agentic job this call belongs to

          agentic_job_name: Human-readable name of the agentic job

          agentic_job_type: Categorical type of the agentic job

          agentic_job_version: Version of the agentic job definition

          squad_id: Unique identifier of the squad (agent team) that produced this call

          squad_name: Human-readable name of the squad

          squad_role: Role of the agent within the squad

          operation_type: The type of operation performed

          input_messages: JSON string of input messages from the request (truncated to 50,000 characters if longer)

          output_response: The output response content (truncated to 50,000 characters if longer)

          prompts_truncated: Indicates if any prompt or response field was truncated due to length limits

          parent_transaction_id: Link to parent transaction for distributed tracing

          transaction_name: Human-friendly name for this operation

          task_type: Task type for tracking costs or performance

          agent: The AI agent that is making the request

          environment: Deployment environment identifier (e.g., 'production', 'staging', 'development')

          region: Cloud region or data center (e.g., 'us-east-1', 'ap-southeast-2')

          retry_number: Retry attempt counter (0 for first attempt, 1 for first retry, etc.)

          middleware_source: The source middleware or SDK that generated this request

          model_source: The source of the AI model used

          credential_alias: Human-readable name for the API key being used, sent as
              subscriber.credential.name unless the subscriber has an id or email, or
              already names or values a credential

          actual_service_tier: The service tier the provider actually used

          requested_service_tier: The service tier requested by your application

          pricing_tier: The pricing tier this image operation is billed at

          priority_tier: The priority tier this image operation was queued at

          cost_type: Cost type for the image operation

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        return await self._post(
            "/v2/ai/images",
            body=await async_maybe_transform(
                {
                    "model": model,
                    "provider": provider,
                    "request_duration": request_duration,
                    "request_time": request_time,
                    "response_time": response_time,
                    "transaction_id": transaction_id,
                    "requested_image_count": requested_image_count,
                    "actual_image_count": actual_image_count,
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "quality": quality,
                    "style": style,
                    "format": format,
                    "revised_prompt_provided": revised_prompt_provided,
                    "source_image_provided": source_image_provided,
                    "source_transaction_id": source_transaction_id,
                    "operation_subtype": operation_subtype,
                    "billing_unit": billing_unit,
                    "total_cost": total_cost,
                    "error_reason": error_reason,
                    "error_code": error_code,
                    "billing_skipped": billing_skipped,
                    "skip_reason": skip_reason,
                    "subscriber": _media_subscriber(subscriber, subscriber_email, subscriber_id, credential_alias),
                    "subscription_id": subscription_id,
                    "organization_name": organization_name if organization_name is not NOT_GIVEN else organization_id,
                    "product_name": product_name if product_name is not NOT_GIVEN else product_id,
                    "trace_id": trace_id,
                    "trace_type": trace_type,
                    "trace_name": trace_name,
                    "ticket_id": ticket_id,
                    "agent_version": agent_version,
                    "agentic_job_id": agentic_job_id,
                    "agentic_job_name": agentic_job_name,
                    "agentic_job_type": agentic_job_type,
                    "agentic_job_version": agentic_job_version,
                    "squad_id": squad_id,
                    "squad_name": squad_name,
                    "squad_role": squad_role,
                    "operation_type": operation_type,
                    "input_messages": input_messages,
                    "output_response": output_response,
                    "prompts_truncated": prompts_truncated,
                    "parent_transaction_id": parent_transaction_id,
                    "transaction_name": transaction_name,
                    "task_type": task_type,
                    "agent": agent,
                    "environment": environment,
                    "region": region,
                    "retry_number": retry_number,
                    "middleware_source": middleware_source,
                    "model_source": model_source,
                    "actual_service_tier": actual_service_tier,
                    "requested_service_tier": requested_service_tier,
                    "pricing_tier": pricing_tier,
                    "priority_tier": priority_tier,
                    "cost_type": cost_type,
                },
                ai_create_image_params.AICreateImageParams,
            ),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=MeteringResponseResource,
        )


class AIResourceWithRawResponse:
    def __init__(self, ai: AIResource) -> None:
        self._ai = ai

        self.create_completion = to_raw_response_wrapper(
            ai.create_completion,
        )
        self.create_audio = to_raw_response_wrapper(
            ai.create_audio,
        )
        self.create_video = to_raw_response_wrapper(
            ai.create_video,
        )
        self.create_image = to_raw_response_wrapper(
            ai.create_image,
        )


class AsyncAIResourceWithRawResponse:
    def __init__(self, ai: AsyncAIResource) -> None:
        self._ai = ai

        self.create_completion = async_to_raw_response_wrapper(
            ai.create_completion,
        )
        self.create_audio = async_to_raw_response_wrapper(
            ai.create_audio,
        )
        self.create_video = async_to_raw_response_wrapper(
            ai.create_video,
        )
        self.create_image = async_to_raw_response_wrapper(
            ai.create_image,
        )


class AIResourceWithStreamingResponse:
    def __init__(self, ai: AIResource) -> None:
        self._ai = ai

        self.create_completion = to_streamed_response_wrapper(
            ai.create_completion,
        )
        self.create_audio = to_streamed_response_wrapper(
            ai.create_audio,
        )
        self.create_video = to_streamed_response_wrapper(
            ai.create_video,
        )
        self.create_image = to_streamed_response_wrapper(
            ai.create_image,
        )


class AsyncAIResourceWithStreamingResponse:
    def __init__(self, ai: AsyncAIResource) -> None:
        self._ai = ai

        self.create_completion = async_to_streamed_response_wrapper(
            ai.create_completion,
        )
        self.create_audio = async_to_streamed_response_wrapper(
            ai.create_audio,
        )
        self.create_video = async_to_streamed_response_wrapper(
            ai.create_video,
        )
        self.create_image = async_to_streamed_response_wrapper(
            ai.create_image,
        )
