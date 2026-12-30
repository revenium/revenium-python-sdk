# Revenium Python SDK

[![PyPI version](https://img.shields.io/pypi/v/revenium-python-sdk.svg)](https://pypi.org/project/revenium-python-sdk/)
[![Python Versions](https://img.shields.io/pypi/pyversions/revenium-python-sdk.svg)](https://pypi.org/project/revenium-python-sdk/)
[![Documentation](https://img.shields.io/badge/docs-revenium.io-blue)](https://docs.revenium.io)
[![Website](https://img.shields.io/badge/website-revenium.ai-blue)](https://www.revenium.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

The official Revenium Python SDK — unified AI metering middleware for deeply attributed AI usage metrics. Supports OpenAI, Anthropic, Google (Gemini/Vertex AI), fal.ai, Ollama, LiteLLM, and Perplexity.

## Features

- **Unified SDK**: Single package with middleware for all major AI providers — install only what you need
- **Zero Code Changes**: Drop-in integration — just import and all API calls are automatically metered
- **Streaming Support**: Full streaming support for all providers (both sync and async)
- **Decorator Support**: `@revenium_metadata` for automatic metadata injection and `@revenium_meter` for selective metering
- **Tool Metering**: `@meter_tool` to meter arbitrary tool/function calls alongside LLM API metering
- **Prompt Capture**: Optional capture of prompts and responses for analytics and debugging
- **Distributed Tracing**: Built-in trace visualization fields for cross-service observability
- **Asynchronous Processing**: Usage records are sent from a fixed pool of background threads, never on your request path
- **Graceful Shutdown**: Flushes pending metering data when the process exits, and when a `multiprocessing` worker process finishes its job, within a bounded time, without taking over your application's signal handling; `flush_metering()` flushes on demand
- **Thread-Safe**: Production-ready with `contextvars`-based context management for concurrent applications; wrap worker thread targets with `carry_context` (see [Decorator Support](#decorator-support))

## Supported Providers

| Provider | Extra | Install Command |
|----------|-------|----------------|
| OpenAI | `openai` | `pip install revenium-python-sdk[openai]` |
| Azure OpenAI | `openai` | `pip install revenium-python-sdk[openai]` |
| xAI (Grok, via OpenAI SDK) | `openai` | `pip install revenium-python-sdk[openai]` |
| OpenRouter (via OpenAI SDK) | `openai` | `pip install revenium-python-sdk[openai]` |
| Anthropic | `anthropic` | `pip install revenium-python-sdk[anthropic]` |
| AWS Bedrock (Anthropic) | `anthropic` | `pip install revenium-python-sdk[anthropic]` |
| Google Cloud (Anthropic managed) | `anthropic` | `pip install revenium-python-sdk[anthropic]` |
| Google Gemini | `google-genai` | `pip install revenium-python-sdk[google-genai]` |
| Google Vertex AI | `google-vertex` | `pip install revenium-python-sdk[google-vertex]` |
| Ollama | `ollama` | `pip install revenium-python-sdk[ollama]` |
| LiteLLM (Client) | `litellm` | `pip install revenium-python-sdk[litellm]` |
| LiteLLM (Proxy) | `litellm-proxy` | `pip install revenium-python-sdk[litellm-proxy]` |
| Perplexity (via OpenAI) | `perplexity-openai` | `pip install revenium-python-sdk[perplexity-openai]` |
| Perplexity (Native SDK) | `perplexity-native` | `pip install revenium-python-sdk[perplexity-native]` |
| fal.ai | `fal` | `pip install revenium-python-sdk[fal]` |
| LangChain | `langchain` | `pip install revenium-python-sdk[langchain]` |
| Griptape | `griptape` | `pip install revenium-python-sdk[griptape]` |

Not supported: Runway video generation is not metered automatically; to record those calls, wrap them with `@meter_tool` (see [Tool Metering](#tool-metering)).

## Feature Matrix

| Feature | OpenAI | Anthropic | Google | Ollama | LiteLLM | Perplexity | fal.ai |
|---------|--------|-----------|--------|--------|---------|------------|--------|
| Chat Completions | Yes\* | Yes | Yes | Yes | Yes | Yes | Yes |
| Streaming | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Embeddings | Yes | - | Yes | Yes | Yes | - | - |
| Vision/Multimodal | Yes | Yes | Yes | - | Yes | - | Yes |
| Audio (speech, transcription, translation) | Yes | - | - | - | -[^litellm-audio] | - | Yes |
| Image Generation | - | - | Yes | - | - | - | Yes |
| Video Generation | - | - | Yes[^veo] | - | - | - | Yes |
| Prompt Capture | Yes | Yes | Yes | - | Client mode[^litellm-capture] | - | - |
| Azure / Bedrock | Azure | Bedrock | Vertex AI | - | All | - | - |
| LangChain Integration | Yes | - | - | - | - | - | - |
| Griptape Integration | Yes | Yes | - | Yes | Yes | - | - |
| CrewAI Integration | Yes | Yes | Yes | - | Yes | - | - |
| Proxy Mode | - | - | - | - | Yes | - | - |

[^litellm-capture]: LiteLLM prompt capture covers chat calls your own code makes (`completion`, `acompletion` and their streams). The LiteLLM gateway plugin (`ReveniumGuardrail`) does not capture prompts or replies.

[^litellm-audio]: In client mode, LiteLLM `transcription` and `atranscription` calls to OpenAI models are recorded when `revenium_middleware.openai` is also imported (see [Calls the SDK does not meter](#calls-the-sdk-does-not-meter)); LiteLLM `speech` calls are not recorded. The LiteLLM gateway (`ReveniumGuardrail`) does not record speech or transcription calls, and it has no translation route; see [Proxy Mode](#proxy-mode).

\* OpenAI's `chat.completions` and `responses` calls are metered[^openai-background]; the legacy `completions.create` endpoint is not.

[^openai-background]: An OpenAI background response (`responses.create(background=True)`) is recorded when your code's `responses.retrieve(...)`, a resumed stream (`responses.retrieve(..., stream=True)` or `responses.stream(response_id=...)`) or `responses.cancel(...)` first sees the job finish, with the `usage_metadata` you gave at create. A background job you never retrieve, or retrieve only from a different process than the one that created it or after a restart, is not recorded. A cancelled background job is recorded when OpenAI reports usage for it on the first call that sees it cancelled, usually `responses.cancel(...)`; a cancelled job with no usage on that call is not recorded. A background stream cut off part-way and never resumed or retrieved is not recorded. Background jobs created through `beta.responses` are not metered. A background job created through `responses.with_streaming_response.create(..., background=True)` is not recorded, even when you retrieve it later. Reading a finished job only through `responses.with_streaming_response.retrieve(...)` does not record it; the job stays pending, and the next `responses.retrieve(...)` or `responses.with_raw_response.retrieve(...)` in the same process records it once.

[^veo]: A Veo video through `google.genai` (the Gemini API, or Vertex AI with `vertexai=True`) is recorded when your code's `client.operations.get(...)` (or `client.aio.operations.get(...)`) first sees the operation finish, billed at the requested clip length times the videos returned (Google's response carries no duration). A failed operation is recorded as a failed, zero-second video. When the request sets `webhook_config` or `pubsub_topic`, the video is recorded when you submit it. A video you never poll, or poll from a different process than the one that submitted it, is not recorded.

Some billable provider calls are not metered at all: see [Calls the SDK does not meter](#calls-the-sdk-does-not-meter).

## Calls the SDK does not meter

The calls below are billed by the provider (some, such as batch and fine-tuning jobs, when the job runs rather than when you call them), but the SDK records no usage for them: nothing reaches Revenium and nothing is logged. On every build a test compares this list with the SDK's inventory of the public calls of the OpenAI, Anthropic, Perplexity, Gemini, Ollama, LiteLLM and fal clients, boto3's Bedrock Runtime client, and the Vertex AI model, session, batch prediction, tuning and context-cache classes, on the provider versions the SDK is tested on. Calls reached another way, for example LangChain classes that call their own vendor SDK, are outside that check, except LangChain embeddings, listed by hand below; wrapping one with `wrap()` logs a warning. Sync and async forms are folded into one name, and the `with_raw_response` and `with_streaming_response` forms of a listed call are not metered either. To record any of these calls, wrap it with `@meter_tool` (see [Tool Metering](#tool-metering)).

<!-- not-metered:start -->
- **OpenAI** (`OpenAI` and `AsyncOpenAI` clients): `batches.create`, `beta.agents.automations.create`, `beta.agents.automations.invocations.create`, `beta.agents.sessions.create`, `beta.agents.sessions.events.create`, `beta.agents.sessions.events.stream`, `beta.agents.sessions.stream`, `beta.agents.sessions.update`, `beta.chatkit.sessions.create`, `beta.realtime.connect`, `beta.responses.compact`, `beta.responses.connect`, `beta.responses.create`, `beta.threads.create_and_run`, `beta.threads.create_and_run_poll`, `beta.threads.create_and_run_stream`, `beta.threads.runs.create`, `beta.threads.runs.create_and_poll`, `beta.threads.runs.create_and_stream`, `beta.threads.runs.stream`, `beta.threads.runs.submit_tool_outputs`, `beta.threads.runs.submit_tool_outputs_and_poll`, `beta.threads.runs.submit_tool_outputs_stream`, `completions.create`, `decisions.create`, `evals.runs.create`, `fine_tuning.alpha.graders.run`, `fine_tuning.jobs.create`, `images.create_variation`, `images.edit`, `images.generate`, `live.connect`, `live.create`, `live.forks.connect`, `live.sessions.accept`, `live.sessions.fork`, `live.sideband.connect`, `realtime.calls.accept`, `realtime.calls.create`, `realtime.connect`, `realtime.translations.connect`, `responses.compact`, `responses.connect`, `videos.create`, `videos.create_and_poll`, `videos.create_character`, `videos.edit`, `videos.extend`, `videos.remix`
- **Anthropic** (`Anthropic` and `AsyncAnthropic` clients): `beta.deployments.run`, `beta.dreams.create`, `beta.environments.work.poller`, `beta.environments.work.worker`, `beta.messages.batches.create`, `beta.sessions.create`, `beta.sessions.events.send`, `beta.sessions.events.stream`, `beta.sessions.events.tool_runner`, `beta.sessions.threads.events.stream`, `messages.batches.create`
- **Google Gemini** (`google.genai` `Client` and `Client.aio`): `batches.create`, `batches.create_embeddings`, `caches.create`, `caches.update`, `decisions.create`, `file_search_stores.import_file`, `file_search_stores.upload_to_file_search_store`, `interactions.connect`, `interactions.create`, `live.connect`, `live.music.connect`, `models.edit_image`, `models.recontext_image`, `models.segment_image`, `models.upscale_image`, `triggers.run`, `tunings.tune`
- **Google Vertex AI** (`vertexai` classes): `batch_prediction.BatchPredictionJob.submit`, `caching.CachedContent.create`, `caching.CachedContent.update`, `language_models.ChatModel.tune_model`, `language_models.ChatModel.tune_model_rlhf`, `language_models.ChatSession.send_message`, `language_models.ChatSession.send_message_async`, `language_models.ChatSession.send_message_streaming`, `language_models.ChatSession.send_message_streaming_async`, `language_models.CodeChatModel.tune_model`, `language_models.CodeChatSession.send_message`, `language_models.CodeChatSession.send_message_async`, `language_models.CodeChatSession.send_message_streaming`, `language_models.CodeChatSession.send_message_streaming_async`, `language_models.CodeGenerationModel.batch_predict`, `language_models.CodeGenerationModel.predict`, `language_models.CodeGenerationModel.predict_async`, `language_models.CodeGenerationModel.predict_streaming`, `language_models.CodeGenerationModel.predict_streaming_async`, `language_models.CodeGenerationModel.tune_model`, `language_models.TextEmbeddingModel.batch_predict`, `language_models.TextEmbeddingModel.deploy_tuned_model`, `language_models.TextEmbeddingModel.tune_model`, `language_models.TextGenerationModel.batch_predict`, `language_models.TextGenerationModel.predict`, `language_models.TextGenerationModel.predict_async`, `language_models.TextGenerationModel.predict_streaming`, `language_models.TextGenerationModel.predict_streaming_async`, `language_models.TextGenerationModel.tune_model`, `language_models.TextGenerationModel.tune_model_rlhf`, `preview.caching.CachedContent.create`, `preview.caching.CachedContent.update`, `preview.vision_models.ImageCaptioningModel.get_captions`, `preview.vision_models.ImageGenerationModel.upscale_image`, `preview.vision_models.ImageQnAModel.ask_question`, `preview.vision_models.ImageSegmentationModel.segment_image`, `preview.vision_models.ImageTextModel.ask_question`, `preview.vision_models.ImageTextModel.get_captions`, `preview.vision_models.MultiModalEmbeddingModel.get_embeddings`, `preview.vision_models.WatermarkVerificationModel.verify_image`, `tuning.sft.train`, `vision_models.ImageCaptioningModel.get_captions`, `vision_models.ImageGenerationModel.upscale_image`, `vision_models.ImageQnAModel.ask_question`, `vision_models.ImageTextModel.ask_question`, `vision_models.ImageTextModel.get_captions`, `vision_models.MultiModalEmbeddingModel.get_embeddings`
- **AWS Bedrock** (boto3 bedrock-runtime client; Claude models are metered when REVENIUM_BEDROCK_TRANSPORT is on): `apply_guardrail`, `converse`, `converse_stream`, `invoke_guardrail_checks`, `invoke_model`, `invoke_model_with_response_stream`, `start_async_invoke`
- **Perplexity** (`Perplexity` and `AsyncPerplexity` clients): `async_.chat.completions.create`, `batches.create`, `browser.sessions.create`, `context.create`, `contextualized_embeddings.create`, `decisions.create`, `embeddings.create`, `monitors.create`, `monitors.run`, `responses.create`, `search.create`
- **LiteLLM** (the `litellm` module): `aadapter_completion`, `aadapter_generate_content`, `aagent`, `aagent_eval`, `aagent_eval_attempt`, `aagent_resume`, `aagent_session`, `acode_interpreter_tool`, `acompact_responses`, `acreate_batch`, `acreate_fine_tuning_job`, `acreate_run`, `acreate_sandbox`, `adapter_completion`, `adecisions`, `aextraction`, `agenerate_content`, `agent`, `agent_eval`, `agent_resume`, `agent_session`, `aimage_edit`, `aimage_generation`, `aimage_variation`, `aingest`, `anthropic_interface.messages.acreate`, `anthropic_interface.messages.create`, `anthropic_messages`, `anthropic_messages_handler`, `aocr`, `aquery`, `arealtime_calls`, `arealtime_translation_calls`, `arerank`, `aresponses`, `aresponses_api_with_mcp`, `aresponses_with_retries`, `arun_code`, `arun_thread`, `arun_thread_stream`, `asearch`, `aspeech`, `asystemone`, `atranscription`, `avideo_create_character`, `avideo_edit`, `avideo_extension`, `avideo_generation`, `avideo_remix`, `compact_responses`, `config_completion`, `create_batch`, `create_fine_tuning_job`, `create_run`, `decisions`, `extraction`, `generate_content`, `image_edit`, `image_generation`, `image_variation`, `ingest`, `nlp_cloud_chat_completion`, `ocr`, `query`, `replicate_chat_completion`, `rerank`, `responses`, `responses_with_retries`, `run_thread`, `run_thread_stream`, `search`, `speech`, `systemone`, `transcription`, `video_create_character`, `video_edit`, `video_extension`, `video_generation`, `video_remix`
- **Ollama** (`Client`, `AsyncClient` and the `ollama` module): `systemone`, `web_fetch`, `web_search`
- **fal.ai** (`SyncClient`, `AsyncClient` and the `fal_client` module): `realtime`, `realtime_async`, `ws_connect`, `ws_connect_async`
- **LangChain** (embeddings models from vendors other than OpenAI, Azure OpenAI and Ollama, such as `MistralAIEmbeddings`): `Embeddings.aembed_documents`, `Embeddings.aembed_query`, `Embeddings.embed_documents`, `Embeddings.embed_query`
<!-- not-metered:end -->

Raw boto3 calls to AWS Bedrock send no usage record for any model unless `REVENIUM_BEDROCK_TRANSPORT` is set to `1` or `true`; with it set, Claude models on `invoke_model`, `invoke_model_with_response_stream`, `converse` and `converse_stream` are metered, and other models still are not. Claude through `AnthropicBedrock` is metered either way. `boto3.client("bedrock-agent-runtime")` (`invoke_agent`, `retrieve_and_generate`), Bedrock batch inference through `boto3.client("bedrock").create_model_invocation_job`, and Vertex AI `evaluation`, `agent_engines` and `rag` are also not metered and are outside the check.

LiteLLM's `transcription` and `atranscription` calls to OpenAI models are recorded when `revenium_middleware.openai` is also imported, because LiteLLM sends them through the OpenAI SDK, which that integration meters. That record carries the `usage_metadata` passed to LiteLLM, and any `metadata_context` in force, so spending caps count it. A customer or department spending cap set to block can therefore now refuse a LiteLLM transcription that went through before. A transcription the LiteLLM proxy serves is not attributed this way. Without that import they are not recorded.

## Cancelled and timed-out calls

An async call your code cancels, for example with `asyncio.wait_for(..., timeout)` or by cancelling its task, is recorded once by this rule:

- **Cancelled before the answer arrived:** one record with stop reason `CANCELLED`, zero tokens and no error reason. It is not counted as a failed call, and with zero tokens it adds no spend.
- **Answered by the provider anyway:** the call is recorded in full, with its real tokens and stop reason, even though your code had already timed out. This happens when the cancel lands while the HTTP client is still opening its connection: the cancel is absorbed there, the request goes on, and your code still gets its timeout once the answer is back. The provider billed that call, so it is recorded.
- **An OpenAI chat or Responses stream cancelled part way:** one `CANCELLED` record with zero tokens, or the full record if the usage had already arrived. This holds whether the cancel lands while the stream is being read or while your code is working inside `async with stream`.

This covers async calls through the OpenAI integration (chat completions, the Responses API, `parse()`, and their streams) and async calls through Anthropic, Ollama and the native Perplexity client, LangChain models that call through them included. Their streams are covered less. An Anthropic or native Perplexity async stream gets a `CANCELLED` record only when cancelled before its first event. An Ollama async stream never does: Ollama sends a streamed request only once your code starts reading it, so a cancel before the first chunk sends nothing. Any of these three streams cancelled while it is being read sends nothing before its first event, or an `END` record with the tokens seen so far. Cancelled async OpenAI embeddings, and a cancelled `retrieve` or `cancel` of a background response, still send nothing. These cases also send nothing for a cancelled call: LiteLLM, a body being read through `with_streaming_response`, a `with_raw_response` stream (also used by LangChain streaming through a gateway or with response headers), and a cancel that happens after the SDK has started shutting down. A stream your code stops reading with `break` is not a cancel: it is recorded as before, with stop reason `END` and zero tokens when no usage had arrived. A cancel that lands in your own code while it handles a stream's chunk outside `async with`, LangChain `astream` consumers included, is recorded like `break`.

## Installation

```bash
# Core SDK only
pip install revenium-python-sdk

# With a specific provider
pip install revenium-python-sdk[openai]

# Multiple providers
pip install "revenium-python-sdk[openai,anthropic,ollama]"
```

## Quick Start

### 1. Configure Environment Variables

Create a `.env` file in your project directory:

```env
# Required
REVENIUM_METERING_API_KEY=hak_your_revenium_api_key_here
REVENIUM_METERING_BASE_URL=https://api.revenium.ai

# Provider API keys (set whichever you use)
OPENAI_API_KEY=sk-your_openai_key
ANTHROPIC_API_KEY=sk-ant-your_anthropic_key
GOOGLE_API_KEY=your_google_key
PERPLEXITY_API_KEY=pplx_your_key
FAL_KEY=your_fal_key
FIREWORKS_API_KEY=your_fireworks_key

# Optional
# REVENIUM_LOG_LEVEL=DEBUG
```

### 2. Import and Use

Just import the middleware for your provider. That's it - all API calls are automatically metered:

```python
from dotenv import load_dotenv
load_dotenv()

import openai
import revenium_middleware.openai  # Auto-initializes on import

client = openai.OpenAI()
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
# Usage data automatically sent to Revenium
```

---

## Metering Error Visibility

Metering runs in background threads and never raises into your code path — a
metering failure will never break your AI calls. To make failures observable
anyway, the SDK provides two mechanisms:

**Subscribe to failures** with a callback:

```python
import revenium_middleware

@revenium_middleware.on_metering_error
def alert_on_metering_failure(event):
    # event.error      -- the exception (e.g. an HTTP 401/500 from Revenium)
    # event.operation  -- "completion", "image", "tool", ... (may be None)
    # event.timestamp  -- UTC datetime of the failure
    my_monitoring.notify(f"Revenium metering failed: {event.error}")
```

Callbacks run on the background metering thread; exceptions they raise are
suppressed and logged, so they can never disrupt your application.

Authentication headers (`x-api-key`, `authorization`) on any HTTP
request/response attached to the exception are redacted before the error is
exposed to callbacks or `last_error`.

**Poll the status counters:**

```python
status = revenium_middleware.get_metering_status()
print(status.success_count)   # events delivered successfully
print(status.error_count)     # delivery failures
print(status.last_error)      # most recent exception, or None
print(status.last_error_at)   # UTC datetime of the most recent failure
print(status.evicted_count)   # undelivered events dropped because the buffer was full
```

`reset_metering_status()` zeroes the counters and clears registered
callbacks; `remove_metering_error_callback(cb)` unsubscribes a single one.

Failures are also logged at **ERROR** level on the `revenium_middleware`
logger, including HTTP 4xx/5xx responses, a missing
`REVENIUM_METERING_API_KEY`, and a provider middleware that fails to import
when the provider's SDK is installed.

---

## Agentic Outcomes (Outcome-Based Metering)

Emit per-agent terminal outcomes (`CONVERTED`, `DEFLECTED`, `ESCALATED`) alongside completion and tool-event records, so dashboards show business value next to AI cost.

> **You need a write-scope key (`rev_sk_`) to use the agentic outcomes API.** Metering keys (`rev_mk_`) can only meter completions and tool events — they cannot report, amend, or read job outcomes, and the SDK rejects them client-side before any HTTP request is made. Key resolution: explicit `api_key=` > `REVENIUM_WRITE_API_KEY` > `REVENIUM_OUTCOME_API_KEY` (deprecated fallback) > `REVENIUM_METERING_API_KEY`.

Outcome, job and job-type economics calls go to the same Revenium address as usage records: `REVENIUM_METERING_BASE_URL`, or `https://api.revenium.ai` when it is unset. `AgenticOutcomeClient` jobs and outcomes, and the job-type economics calls below, also follow a usage address set in code with `initialize_metering(base_url=...)` or a `metering_key(..., base_url=...)` block. `JobContext` and the job reads do not follow an address set in code. Set `REVENIUM_PROFITSTREAM_BASE_URL`, or pass `profitstream_base_url=`, only when outcomes live at a different address; either one wins over the address set in code. The team is looked up at the address each call goes to.

### Job-Type Economics and Outcome Facts

Keep a metering key for AI telemetry and a separate write key for outcomes and
job-type configuration. A registered `valuePerUnit` rule takes precedence over
an outcome's `outcome_value`; the backend never sums the two value sources.

```python
from revenium_middleware import (
    Baseline, JobTypeEconomics, PeriodFactEntry, create_baseline,
    report_period_facts, upsert_job_type_economics,
)

upsert_job_type_economics("claim", JobTypeEconomics(
    unit_metric_key="completed_claims", unit_label="claim",
    metrics=[
        {
            "key": "completed_claims", "type": "COUNT",
            "direction": "HIGHER_IS_BETTER", "aggregation": "SUM",
            "resolution": "PER_JOB",
        },
        {
            "key": "claims_processed", "type": "COUNT",
            "direction": "HIGHER_IS_BETTER", "aggregation": "SUM",
            "resolution": "PERIOD",
        },
    ],
    dimensions=[{"key": "region", "allowedValues": ["us", "ca"]}],
    monetization={
        "metricKey": "completed_claims", "valuePerUnit": 4.25,
        "currency": "USD", "category": "COST_AVOIDED", "basis": "REALIZED",
    },
))
create_baseline("claim", Baseline(
    effective_from="2026-08-01T00:00:00Z", cost_per_unit=4.25, currency="USD",
))
report_period_facts("claim", [PeriodFactEntry(
    period_start="2026-08-01T00:00:00Z", period_end="2026-09-01T00:00:00Z",
    dimension_key="region", dimension_value="us",
    key="claims_processed", value=1280,
)])
```

`effective_from` is the only required field on a baseline; every other field
is optional, and a baseline without it is rejected. A job type must be
declared with `upsert_job_type_economics` before it accepts baselines or
facts, and `report_period_facts` accepts only metrics declared with
`"resolution": "PERIOD"`.

Job economics currency values must be USD. Baselines and period facts use
server-supplied attribution when their provenance,
reporter, and source fields are omitted. Set those fields only when you need an
explicit override. Economics metric directions are
`HIGHER_IS_BETTER` or `LOWER_IS_BETTER`; monetization categories are
`REVENUE`, `COST_AVOIDED`, `TIME_SAVED`, and `LEADING_VALUE`, with a
`REALIZED` or `EXPECTED` basis.

Use `CUSTOMER_DECLARED` or `MEASURED` for a baseline override. Use `MEASURED`,
`SELF_REPORTED`, or `DERIVED` for a period fact override.

A baseline can also record the work's throughput and headcount before AI:
`throughput_value` with a `throughput_period` of `HOUR`, `DAY`, `WEEK`, or
`MONTH`, an optional `throughput_scope` of `TEAM` (the default) or
`PER_PERSON`, and `headcount`. Send `throughput_period` whenever
`throughput_value` is set; the server rejects a period or scope without a
value.

Facts are append-only and keyed on the period, dimension and metric key
together. Re-appending that tuple supersedes the active fact, and the server
requires `reason=` on the entry when it does.

### JobContext

`JobContext` is the recommended high-level API: every AI call made inside the block is automatically metered against the job (all provider middlewares pick the job fields up from context), and the job's business outcome is reported when the work is done.

```python
from revenium_middleware import JobContext

with JobContext("loan-app-12345", type="loan_processing", version="2.1") as job:
    response = client.chat.completions.create(...)  # metered against the job automatically
    job.report_outcome(
        execution_status="SUCCESS",  # SUCCESS | FAILED | CANCELLED
        outcome_type="CONVERTED",
        outcome_value=500.0,
        outcome_currency="USD",
    )
```

- **Async:** `async with JobContext(...) as job:` works identically.
- **Auto-FAILED:** if an unhandled exception escapes the block, the context automatically reports `execution_status="FAILED"` (the exception's class in `metadata.error`, `metadata.errorType` and the outcome reason; its message too when `REVENIUM_CAPTURE_ERROR_MESSAGES=true`, redacted as for failed tool events and capped at 2048 characters; an exception from a provider's HTTP error, which can quote the request, sends its class only unless `REVENIUM_CAPTURE_PROMPTS=true` as well) and always re-raises the original exception. It skips the FAILED when a `report_outcome` or `amend_outcome` call succeeded, the platform answered that the job already has an outcome, the exception escaping the block is the one your own `report_outcome`/`amend_outcome` raised, or that call found no such job (404). So a report you caught that failed, followed by a crash, still gets FAILED. If the caught report was in fact stored (a timeout after the platform saved it), the automatic FAILED is refused as already reported and only logged; the stored outcome stands.
- **Job id format:** Revenium refuses any other job id on AI calls, so a job id must start with an ASCII letter or digit, contain only ASCII letters, digits, `.`, `_` and `-`, be at most 255 characters, and not be `types` or `conversion-funnel`. Entering `JobContext` with any other id raises `ValueError` before any call is made. `JobContext.attach()` still accepts such an id, for reporting on a job created with `create_job`. An id from `usage_metadata`, `@track_job`, `REVENIUM_AGENTIC_JOB_ID` or proxy headers that breaks the rule is left off the call: the call is still metered, a warning is logged once per id, and the call does not fall back to the surrounding job's id. AI calls never create a job under such an id, so `report_outcome` on it fails with a 404 after its retries unless the job was created with `create_job`.
- **Blocking:** outcome calls are synchronous HTTP requests with retries; tune how long they may block with the `retry_attempts`, `retry_initial_seconds`, and `retry_max_seconds` arguments, accepted by the `JobContext` constructor, `JobContext.attach()`, `get_outcome_history()`, the job reads in [Reading Jobs Back](#reading-jobs-back), and the CrewAI wrapper's `report_job_outcome`/`amend_job_outcome`.
- **Retry after a gateway error:** when a gateway answers 502, 503 or 504 and the retry is then refused as already reported, the SDK reads the job once and treats the report as delivered if the stored outcome is the one it sent, unamended. An identical outcome stored by another writer in that gap is reported as success too; the reporter label (`reported_by`) and `metrics` facts are not checked. A timeout or connection error on the report itself is not retried.
- **Team resolution:** explicit `team_id=` > `REVENIUM_TEAM_ID` > automatic resolution from the API key; `OutcomeReportingError` is raised if none of these yields a team. Automatic resolution is exact only when the account has one team. Revenium lists the account's teams, not the API key's own team, so with more than one team the SDK uses the first team the account lists and logs a warning once per address and account. Set `REVENIUM_TEAM_ID` or pass `team_id=` on an account with more than one team (`AgenticOutcomeClient` takes `AgenticOutcomeSettings(team_id=...)` and does not read `REVENIUM_TEAM_ID`); a future release will refuse to guess.
- **Nesting:** a nested `JobContext` is a different job (replace, not merge); exiting the inner context restores the outer job's fields.

To tag AI calls with job fields without a context manager, use per-call `usage_metadata={"agentic_job_id": ...}`, the `@track_job` decorator (LiteLLM), or the process-wide `REVENIUM_AGENTIC_JOB_*` environment variables — see [Optional Environment Variables](#optional-environment-variables).

### Amending an Outcome

Outcomes are amendable: when the business result changes after the fact, amend the recorded outcome instead of re-reporting it. `JobContext.attach()` returns a lightweight handle to an existing job — it is not entered as a context manager and does not touch AI-call scoping — so amendments work from a different process than the one that ran the job.

```python
from revenium_middleware import JobContext, get_outcome_history

# Two weeks after the agent converted the lead at $500,
# the customer expands to the annual plan.
job = JobContext.attach("sales-lead-8842")
job.amend_outcome(
    reason="Customer expanded to the annual plan after the initial conversion",
    outcome_value=750.0,
)
job.close()

history = get_outcome_history("sales-lead-8842")
# List[JobOutcomeAmendment], ordered by amendment_sequence (1 = the initial report)
```

`amend_outcome()` takes `reason` — the amendment's audit justification, still the first positional argument — plus the same optional fields as `report_outcome()` (`execution_status`, `outcome_type`, `outcome_value`, `outcome_currency`, `metadata`, `reported_by`, `outcome_reason`, `metrics`), and returns the updated job as a dict.

- **Detecting a lost update:** `report_outcome()` and `amend_outcome()` record the job's `entityVersion` from the response on the handle (readable as `job.entity_version`). The next `amend_outcome()` on that same handle sends it as `expectedEntityVersion`, so an amendment that would overwrite a change made by another writer in the meantime raises `OutcomeAmendConflictError` instead of silently winning. Pass `expected_entity_version=` to lock against a version you fetched yourself; use a fresh `JobContext.attach()` handle — which has recorded nothing — for the old last-write-wins behavior.

```python
from revenium_middleware import OutcomeAmendConflictError, get_outcome_history

try:
    job.amend_outcome(reason="Chargeback", outcome_value=0.0)
except OutcomeAmendConflictError as conflict:
    # The conflict reports the version the platform actually holds.
    print(conflict.current_entity_version)          # e.g. 9

    # Look at what the other writer changed, and only re-issue the amendment
    # if it still applies to what is recorded now.
    history = get_outcome_history("sales-lead-8842")
    if still_applies(history[-1]):
        job.amend_outcome(reason="Chargeback, re-checked", outcome_value=0.0,
                          expected_entity_version=conflict.current_entity_version)
```

The handle also records that version, so the retry above works with or without passing `expected_entity_version=` explicitly. `current_entity_version` is `None` when the conflict body carries no version; read it with `get_job(job_id)["entityVersion"]`; a retry without it is unlocked (last-write-wins). `get_outcome_history()` rows carry an `amendment_sequence`, not an entity version. History tells you *what* changed, never which version to retry with.

Every outcome call replaces the recorded version with the one its response reports, including clearing it when a response carries none, so a completed call never leaves a token behind that the platform has already moved past.

- **Omitting `reason`:** an API-key caller may leave `reason` out and the platform records an automated correction reason derived from the source. A session caller must supply one; a blank string is rejected client-side either way.
- **`reason` vs `outcome_reason`:** `reason` is the amendment's own audit justification (why the record changed); `outcome_reason` is the business explanation of why the job failed or was cancelled. Use `outcome_reason` for failure explanations rather than burying them in `metadata` — it is a first-class field on the outcome and is returned on every `get_outcome_history()` row.
- **Clearing `outcome_reason`:** omit the argument to leave the stored value untouched; pass an empty string (`outcome_reason=""`) to clear it.
- **`metrics`:** both `report_outcome()` and `amend_outcome()` accept a `metrics` argument for recording the measurable facts behind an outcome.

### Recording Metric Facts

Beyond the single `outcome_value`, a job can carry the measurable facts its job type declares — `quality_rate` and its siblings — either with the outcome or later, once they are measurable.

```python
from revenium_middleware import JobContext

with JobContext("claim-8842", type="claims_triage") as job:
    ...
    job.report_outcome(
        execution_status="SUCCESS",
        outcome_type="CONVERTED",
        metrics=[
            {"key": "quality_rate", "value": 0.93, "provenance": "MEASURED"},
            {"key": "cases_closed", "value": 12},
        ],
    )

# Two days later a human grades a sample of that same job's output.
handle = JobContext.attach("claim-8842")
handle.append_outcome_metrics([
    {"key": "quality_rate", "value": 0.87, "provenance": "ATTESTED",
     "reason": "graded sample of 200 cases"},
])
handle.close()
```

- **Declare the metric first:** a fact only lands if the job type's economics contract declares that key as a `PER_JOB` metric; an undeclared key is rejected with a 400. `quality_rate` is a rate and the platform range-checks it to 0..1.
- **Entry shape:** `key` and `value` are required; `provenance` (`MEASURED` | `SELF_REPORTED` | `DERIVED` | `ATTESTED`), `recordedBy`, `source`, `reason` and `recordedAt` are optional. Entries are sent exactly as you write them, so the fields you omit take the platform's defaults (`SELF_REPORTED`, the calling principal, `api`) instead of being guessed by the SDK. A missing `key` or `value` — or no entries at all on `append_outcome_metrics()` — raises `ValueError` before any HTTP request, on `JobContext` and `AgenticOutcomeClient` alike.
- **One active fact per key:** a job keeps one active fact for each metric key. Appending a key the job already has supersedes the earlier fact (the earlier fact is deactivated, not deleted), and the platform refuses that append with a 400 unless the entry carries a `reason`. The same key twice in one request is refused. The SDK sends entries as written and never dedupes them. `metrics=` on `amend_outcome()` records facts as part of the amendment; a repeated key there also supersedes the earlier fact, and the amendment's own reason (or the platform's automated reason for an API-key caller) is used when an entry has none.
- **Not part of outcome history:** `get_outcome_history()` returns the outcome revisions only — appended facts do not appear in those rows. Read a job's facts back with `list_job_outcome_metrics()` (see [Reading Jobs Back](#reading-jobs-back)).
- **Retries:** an append is retried only on `429`, which proves the platform rejected the request before recording anything. A `502`/`503`/`504` is raised instead of retried: the facts may already be recorded, and resending a key that is already recorded is a correction, refused without a `reason` and, with one, superseding the fact, so the decision to resend is yours (check the recorded facts first with `list_job_outcome_metrics()`).
- **Locking is unaffected:** appending facts does not change the job's `entityVersion`, so the handle keeps the version it recorded and a following `amend_outcome()` still locks against it. (`report_outcome()` and `amend_outcome()` clear the recorded version when their response carries none, because those calls advance it; an append does not.)
- **Why it matters:** AI Alerts evaluate `QUALITY_RATE` from these facts, so a job whose integration emits none is invisible to those rules.

### Reading Jobs Back

These calls need a write-scope key (`rev_sk_`), like every other outcome call. A metering key (`rev_mk_`) is rejected before any request.

```python
from revenium_middleware import (
    get_conversion_funnel, get_job, get_job_cost_breakdown,
    get_job_cost_composition, get_job_cost_detail, get_job_roi,
    get_job_roi_totals, get_job_transactions, get_job_transactions_page,
    get_job_type_unit_economics, get_job_types, iter_job_transactions,
    list_job_outcome_metrics, list_job_roi_trends, list_job_roi_types,
    list_job_roi_by_type, list_job_type_unit_economics, list_jobs,
    list_top_jobs_by_value,
)

page = list_jobs(job_type="loan_processing", execution_status="SUCCESS", size=50)
for job in page["content"]:
    print(job["agenticJobId"], job["outcomeType"])

version = get_job("loan-app-12345")["entityVersion"]
types = get_job_types()
job_roi = get_job_roi("loan-app-12345")
roi, call_count = job_roi["roi"], job_roi["transactionCount"]
calls = get_job_transactions("loan-app-12345")["transactions"]  # every call, all pages

for row in get_job_cost_breakdown(["loan-app-12345", "loan-app-12346"]):
    print(row["agenticJobId"], row["tokenCost"], row["toolCost"], row["totalCost"])
detail = get_job_cost_detail("loan-app-12345")
print(detail["attributedCost"], detail["aiCallsTruncated"])

for call in iter_job_transactions("loan-app-12345"):  # one page in memory at a time
    print(call["transactionId"])

cursor = None
while True:
    calls_page = get_job_transactions_page("loan-app-12345", cursor=cursor, size=500)
    print(len(calls_page["transactions"]))
    if not calls_page.get("hasMore"):  # absent on a jobs API that does not page yet
        break
    cursor = calls_page["cursor"]

rate = get_conversion_funnel(
    start_date="2026-09-01T00:00:00Z", end_date="2026-09-30T23:59:59Z",
)["conversionRate"]

october = {"start_date": "2026-10-01T00:00:00Z", "end_date": "2026-10-31T23:59:59Z"}
totals = get_job_roi_totals(**october)
print(totals["totalJobs"], totals["totalCost"], totals["totalValue"], totals["roi"])
by_type = list_job_roi_by_type(job_types=["loan_processing", "claims"], **october)
trend = list_job_roi_trends(job_type="loan_processing", **october)
top_jobs = list_top_jobs_by_value(limit=10, **october)
slices = get_job_cost_composition(**october)["slices"]
filter_choices = list_job_roi_types()
cost_per_unit = get_job_type_unit_economics("loan_processing", **october)["costPerUnit"]
comparison = list_job_type_unit_economics(**october)

facts = list_job_outcome_metrics("claim-8842", size=100)
for fact in facts["content"]:
    print(fact["key"], fact["value"], fact["provenance"], fact["active"])
```

- **Results are the API's JSON:** each call returns dicts with the field names the API sends (camelCase), so a field the platform adds later reaches you without an SDK upgrade.
- **Paging:** `list_jobs` returns `{"content": [...], "page": {...}}`; `page` is 0-based and only the filters you pass are sent.
- **A job's transactions:** the API returns them a page at a time, as `{"transactions": [...], "hasMore": bool, "cursor": str | None}`. `get_job_transactions` reads every page and returns the whole job: a job of 1,000 calls or fewer takes one request and a 42,000-call job takes 42. What it returns is the last page as the API sent it, with `transactions` holding the calls of every page, so a top-level field the API adds to the page reaches you as on the last page. `iter_job_transactions` yields the same calls lazily, fetching the next page only when the last one is used up. `get_job_transactions_page` returns one page as the API sent it: omit `cursor` for the first page and, while `hasMore` is true, pass the returned `cursor` back unchanged (it is opaque; the API answers 400 `invalid cursor` to one it cannot read; it is `None` on the last page). `size` is the page size, which the API defaults to 1,000 and keeps within 1 to 1,000. The response has no total: the job's number of calls is `transactionCount` in `get_job_roi`. A jobs API that does not page yet answers every call in one response with neither `hasMore` nor `cursor`; all three functions read that first answer as the whole job.
- **No partial lists:** a request that fails part way through raises, and so does a page whose `hasMore` is not true or false, a page that says `hasMore` without a new cursor string, a page that says no more but still carries a cursor, or an answer that is not a page of transactions (`OutcomeReportingError`), so `get_job_transactions` never returns part of a job as if it were all of it.
- **What jobs cost:** `get_job_cost_breakdown` takes up to 100 job ids and returns one row per job, with `totalCost` split into `tokenCost`, `modalityCost` (image, video and audio calls) and `toolCost` (tool and human charges). A job with no counted call and no charge, and an id that names no job of the team, has no row, so match rows by `agenticJobId`. `get_job_cost_detail` lists one job's AI calls with their costs, at most 5,000 (`aiCallsTruncated` is true when there are more), and the overhead its job type declares. Its `attributedCost` leaves out tool and human charges and can differ from the `totalCost` of `get_job_roi`.
- **ROI across jobs:** `get_job_roi_totals`, `list_job_roi_by_type`, `list_job_roi_trends`, `list_top_jobs_by_value` and `get_job_cost_composition` cover a window of time, and `get_job_type_unit_economics` and `list_job_type_unit_economics` give what a unit of work of a registered job type cost in one. Job counts cover the jobs created in the window. Costs cover the AI calls and charges dated in it, whenever the job was created, so `totalJobs` can be 0 beside a cost; only `list_top_jobs_by_value` is limited to jobs created in the window. `get_job_cost_composition` has no slice for declared overhead, and `list_job_type_unit_economics` does not return the cost of job types that are not registered, which the API sends in a response header. `start_date` and `end_date` are required, inclusive ISO 8601 instants at most 366 days apart. `roi` is in percent, and the costs in `list_job_roi_trends` and `list_top_jobs_by_value` are AI calls only. `list_job_roi_types` takes no window: it lists the job types to filter by, including registered ones that no job has used.
- **Platform release:** the two cost reads and the eight reads in the previous point need platform release 2.31.0 or later. An earlier one refuses them with `httpx.HTTPStatusError`. Those that return a list raise `OutcomeReportingError` if the API answers with JSON that is not a list.
- **A job's metric facts:** `list_job_outcome_metrics` returns one page of the facts recorded with `append_outcome_metrics()` or `metrics=`, as `{"content": [...], "page": {...}}`, each fact as the platform recorded it (`key`, `value`, `provenance`, `recordedBy`, `source`, `recordedAt`, `active`, `reason`). `page` is 0-based and `size` is at most 100; a larger size is served as 100. A superseded fact stays listed with `active` false. Facts are listed by the time the platform recorded them, so a correction is not guaranteed to list after the fact it replaced, and a fact recorded between two page reads can shift the later pages so one fact repeats and another is skipped: to read every fact exactly once, read all pages after writes to the job have stopped. A job with no facts returns `content == []`.
- **Missing job:** a job that does not exist raises `httpx.HTTPStatusError` (404), except in `get_job_cost_breakdown`, which leaves it out.
- **Team and retries:** team resolution and the retry knobs work as for `get_outcome_history()`.

### Outcome Exceptions

All outcome exceptions are importable from `revenium_middleware` and share the `OutcomeReportingError` base, so `except OutcomeReportingError:` catches the whole family:

| Exception | Raised when | What to do |
|-----------|-------------|------------|
| `OutcomeReportingError` | Base class — configuration failures (no API key available, unresolvable `team_id`) | Fix the key / team configuration |
| `OutcomeAlreadyReportedError` | Re-reporting a job that already has an outcome (backend 409) | Amend with `amend_outcome()` instead; the exception carries `reported_at` and `amendment_count` |
| `OutcomeNotReportedError` | Amending a job that has no outcome yet (backend 422) | Call `report_outcome()` first |
| `OutcomeAmendConflictError` | A concurrent amendment changed the outcome (backend 409, optimistic lock) | Re-check the outcome against `get_outcome_history()`, then retry with `expected_entity_version=conflict.current_entity_version` — the SDK does not auto-retry |

A metering key (`rev_mk_`), or a key holding a character outside visible ASCII, raises a plain `ValueError`, which `except OutcomeReportingError:` does not catch.

### Low-Level Client

For manual control over every metric (one `emit_completion` per LLM call, one `emit_tool_event` per tool/step), use `AgenticOutcomeClient` directly:

```python
from revenium_middleware.agentic_outcomes import AgenticOutcomeClient, AgenticOutcomeSettings

settings = AgenticOutcomeSettings(api_key="rev_sk_...")
client = AgenticOutcomeClient(settings)

client.emit_completion(...)                # one per LLM call
client.emit_tool_event(...)                # one per tool / step
client.report_outcome(job_id, {...})       # close the job with a terminal outcome
client.append_outcome_metrics(job_id, [...])  # append declared per-job facts later
client.close()
```

In an `emit_completion` payload the agent is named by `agent`. `agentName` and `currency` are not sent (Revenium does not store them); `emit_completion` names them in its one-time warning about unsent keys.

`cacheCreationTokenCount` is the whole cache write. When the provider reports how that write splits by cache lifetime, send the split beside it as `cacheCreation5mTokenCount`, `cacheCreation1hTokenCount` and `cacheCreation12hTokenCount` so each part is priced at its own rate; leave a bucket out when the provider does not report it rather than sending 0. `get_client().ai.create_completion` takes the same buckets as `cache_creation5m_token_count`, `cache_creation1h_token_count` and `cache_creation12h_token_count`.

`emit_completion` and `emit_tool_event` queue the record and return at once, like every automatic record: the SDK's background threads send it with the same timeouts and retries (see [Metering Delivery and Timeouts](#metering-delivery-and-timeouts)), and a record that fails with a timeout, a refused connection or a 5xx goes to the store-and-forward buffer and is sent when Revenium is reachable again. Delivery errors are logged, not raised; `emit_completion` still raises `ValueError` before anything is queued when the payload is missing a required key. Both calls return the payload you passed.

Records go to the address set in code with `initialize_metering(base_url=...)` or a `metering_key(..., base_url=...)` block when one is set, else `REVENIUM_METERING_BASE_URL`; pass `meter_base_url=` to `AgenticOutcomeSettings` to pin another address. They are always sent under the settings' `api_key`, never a `metering_key()` key. When that key holds a character an HTTP header cannot carry, building the settings does not raise, the records are not sent, and one warning, which never contains the key, says so. `http_client=` serves jobs and outcomes only.

A script that emits many records and exits right away has `REVENIUM_SHUTDOWN_TIMEOUT_SECONDS` (default 5) to send the records still queued; raise it if records are reported unsent at exit.

`emit_tool_event` sends one `Idempotency-Key` per call and reuses it when the buffer replays the event, so a tool event replayed after a gateway error is stored once.

The job is created implicitly by the first metric ingested for `agenticJobId`. Call `client.create_job(job_id)` explicitly if you need to record an agent run before emitting any metrics; it returns the created job resource merged over the fields you supplied, including the `entityVersion` an outcome amendment sends back as `expectedEntityVersion`.

See [`examples/agentic_outcomes/`](examples/agentic_outcomes/) for runnable demos (sales / coding / support) with configurable failure rates and outcome distributions.

**API reference:** [docs.revenium.io](https://docs.revenium.io) · per-endpoint reference at [revenium.readme.io/reference/meter_ai_completion](https://revenium.readme.io/reference/meter_ai_completion).

---

## Idempotency

Every metering POST from the provider middleware automatically includes an `Idempotency-Key` header. If the Revenium API receives the same key with the same body within 24 hours, it returns the cached response instead of double-billing — making metering submissions safe to retry.

### Default

A fresh UUID v4 is generated automatically for every metering call. No action required.

### Override

Use the `idempotency_key` context manager to tie metering to a business-level identifier so the same logical operation never double-meters across retries:

```python
from revenium_middleware import idempotency_key

with idempotency_key(f"order-{order_id}"):
    response = openai.chat.completions.create(...)
```

The context manager is backed by `contextvars`, so it scopes correctly across threads and asyncio tasks.

### Several calls in one block

- Each model call in a block gets its own key: `order-42`, then `order-42:2`, `order-42:3` and so on, in the order its usage record is delivered. That can differ from the order the calls were made, because records are delivered in the background. Every call in the block is recorded.
- A retry the SDK makes itself (an HTTP retry, or a replay from the delivery buffer) reuses the same key and is stored once.
- Rerunning the same block is refused call by call, up to the number of calls the original block made: each refusal is logged and counted as a metering error, and the rerun's provider spend is not recorded. Calls beyond the original count are recorded.
- A block key that ends in `:<number>`, such as `order-42:2`, can collide with another block's derived keys. Avoid that shape.
- Tool events are not keyed by the block; each tool event carries its own key (see [Tool Metering](#tool-metering)).
- fal queue jobs are not keyed by the block either; each job's record uses its own key, `fal-<request id>` (see [fal.ai](#falai)).
- If a derived key would be longer than 255 characters, the SDK uses the SHA-256 hex digest of the block key in its place, so the key stays valid and the same on every rerun.

### Backend behavior

| Scenario | Backend response |
| -- | -- |
| First call with key K and body B | Executes, caches for 24h |
| Retry with same K and same B | Returns cached response (no double-bill) |
| Same K with different B | `409 idempotency_key_mismatch` |
| Concurrent in-flight with same K | `409 idempotency_key_in_progress` + `Retry-After: 1` |
| Malformed key | `400 invalid_idempotency_key` |

See [docs.revenium.io/integrations/idempotency](https://docs.revenium.io/integrations/idempotency) for full backend semantics.

### Key format

`Idempotency-Key` must be 1–255 printable ASCII characters, with no leading or trailing spaces. `idempotency_key()` and `set_idempotency_key()` raise `ValueError` for an empty key and for any other key that breaks this rule (an accented or non-Latin letter, a line break, a tab, a leading or trailing space, or more than 255 characters), before anything in the block runs. UUID v4 is the recommended format and what the SDK generates by default.

---

## Webhook Signature Verification

Revenium signs every outbound webhook with HMAC-SHA256 when a signing secret is configured. The SDK ships a verification helper so your handler can validate signatures without writing crypto.

Two headers arrive on every signed delivery:

| Header | Value |
| -- | -- |
| `X-Revenium-Signature-256` | `sha256=<hex>`. During a 24h rotation overlap: `sha256=A, sha256=B`. |
| `X-Revenium-Webhook-Timestamp` | Unix seconds at signing time. |

### FastAPI example

```python
import os

from fastapi import FastAPI, Header, HTTPException, Request

from revenium_middleware.webhooks import verify_signature

app = FastAPI()
SIGNING_SECRETS = [os.environ["REVENIUM_WEBHOOK_SECRET"]]


@app.post("/webhooks/revenium")
async def receive(
    request: Request,
    x_revenium_signature_256: str = Header(...),
    x_revenium_webhook_timestamp: str = Header(...),
):
    body = await request.body()
    if not verify_signature(
        payload=body,
        signature_header=x_revenium_signature_256,
        timestamp_header=x_revenium_webhook_timestamp,
        secrets=SIGNING_SECRETS,
    ):
        raise HTTPException(status_code=401, detail="Invalid signature")

    # ... process the event
    return {"ok": True}
```

### Secret rotation

When you rotate a signing secret in the Revenium dashboard with the default 24-hour overlap, both the old and new secrets are active simultaneously and every webhook is signed with both. Supply both values in `SIGNING_SECRETS` during the overlap window; remove the old one once it expires.

### Webhooks without a signing secret

Webhook deliveries without a configured signing secret arrive without HMAC headers. If your endpoint receives both signed and unsigned traffic, branch on header presence: treat missing headers as legacy unsigned mode and missing-signature-on-signed-only endpoints as an authentication failure.

---

## Provider Usage Guides

### OpenAI

Supports chat completions, streaming, embeddings, function calling, vision/multimodal, and audio (speech, transcription and translation).

```python
from dotenv import load_dotenv
load_dotenv()

import openai
import revenium_middleware.openai  # Auto-initializes

client = openai.OpenAI()

# Basic chat completion
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}],
    usage_metadata={
        "organizationName": "AcmeCorp",
        "productName": "customer-chatbot",
        "trace_id": "session-123",
        "task_type": "chat"
    }
)

# Streaming
stream = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)

# Embeddings
embedding = client.embeddings.create(
    model="text-embedding-3-small",
    input="The quick brown fox"
)
```

**Usage on streamed chat calls:** OpenAI sends no token counts on a streamed chat call unless the request asks for them, so the middleware adds `stream_options: {"include_usage": true}` to every `chat.completions.create(stream=True)` (sync, async and the `stream()` helpers) and keeps the extra usage chunk out of your stream; your code sees the same chunks it would see without the SDK. A `stream_options` you pass yourself is kept and `include_usage` is turned on in it; if you set `include_usage` yourself you also see the usage chunk. The middleware does not add the field in three cases, and sends the request exactly as you wrote it:

- an `AzureOpenAI` or `AsyncAzureOpenAI` call on an api-version older than `2024-09-01-preview` (such as `2024-02-01` or `2024-06-01`), which rejects it: the client's `api_version`, or the `api-version` the call's own `extra_query` names (see [Azure OpenAI](#azure-openai));
- a call that passes `stream_options=None`, which is sent as `null`;
- every call, when `REVENIUM_OPENAI_OMIT_STREAM_OPTIONS=true`. Set it for an OpenAI-compatible server that answers `400 ... stream_options` (for example `Unrecognized request argument supplied: stream_options`), which the SDK cannot recognise from its address. It also stops the LangChain text-completion hook from asking (see [LangChain](#langchain)).

The same three cases apply to LangChain text-completion streams, which then send no record (see [LangChain](#langchain)).

Such a call is still recorded once, with its model, transaction id and stop reason, but with zero input, output and total tokens, so its cost shows as zero, and the SDK logs `No usage data found in streaming response!` as a warning. If the server sends usage anyway, the record carries it and you see that chunk, as you would without the SDK. A server that ignores the field is recorded the same way. The SDK does not retry a refused call without the field.

Not covered: these rules and `REVENIUM_OPENAI_OMIT_STREAM_OPTIONS` belong to the OpenAI integration and its LangChain text-completion hook. The LiteLLM integration asks for usage on a streamed call by its own rule, with `additional_drop_params=["stream_options"]` to leave the field off (see [LiteLLM](#litellm)), and that includes Griptape's `ReveniumLiteLLMDriver` called without a gateway. On the gateway route (`proxy_url=`), `ReveniumLiteLLMDriver` always sends `stream_options` with `include_usage` on to the gateway, even when you pass `stream_options=None`, whatever the setting or the Azure api-version; to keep the field from reaching the provider, set `additional_drop_params` in the gateway's `model_list` entry.

A chat or Responses call the provider refuses (a 400, 429 or 500, for example), streamed or not, sends one record with stop reason `ERROR`, zero tokens and the error's class and HTTP status as its error reason (plus the provider's redacted error message when both `REVENIUM_CAPTURE_ERROR_MESSAGES` and `REVENIUM_CAPTURE_PROMPTS` are `true`; a provider's error can quote the request, so it is never sent with prompt capture off), cut to 255 characters with its "(HTTP <status>)" ending kept; a stream that breaks off part-way is recorded with stop reason `ERROR` too. The HTTP status is also sent as the record's error code; a call that got no HTTP error answer (a connection error, a timeout, or a stream that broke off) has none. Your code still gets the original exception. Embeddings, `parse()` and calls a spending cap refuses send no error record.

#### Audio

`audio.transcriptions.create`, `audio.translations.create` and `audio.speech.create` (sync, async, `with_raw_response` and `with_streaming_response`, on `OpenAI` and `AzureOpenAI`) each send one audio record, with `usage_metadata` attribution like a chat call. Spending caps apply to them as they do to chat.

```python
transcript = client.audio.transcriptions.create(model="whisper-1", file=open("call.mp3", "rb"))
speech = client.audio.speech.create(model="tts-1", voice="alloy", input="Your order has shipped.")
```

What each record carries:
- **Transcription and translation:** the audio seconds OpenAI bills (`usage.seconds`, else the `duration` of a `verbose_json` response), or, for models OpenAI bills by token (`gpt-4o-transcribe`, `gpt-4o-mini-transcribe`), the input, output and audio input tokens. A streamed transcription is recorded once, when the stream ends or is closed.
- **Speech:** the number of characters in `input`, plus `voice`, `speed` and `response_format`. The audio itself is never read.

Some calls report no duration, so their record is stored with a duration of zero and no cost: transcriptions with `response_format` `text`, `srt` or `vtt`, translations in the default `json` format (use `verbose_json` to get the duration), anything called through `with_streaming_response`, and a `with_raw_response` call with `stream=True`. Revenium may also show $0 for models it prices by token, such as `gpt-4o-mini-tts`, as it does for the Go and Node SDKs.

The LiteLLM gateway (`ReveniumGuardrail`) does not record speech or transcription calls yet; see [Proxy Mode](#proxy-mode).

#### Azure OpenAI

The middleware automatically detects Azure OpenAI when using `AzureOpenAI()` and resolves deployment names to standard model names for accurate pricing. The model Azure reports (for example `gpt-4.1-nano-2025-04-14`) is recorded as is. A custom deployment name is recorded as the model it names (`prod-gpt-4o-search-preview` as `gpt-4o-search-preview`). A name that names no recognised model, such as `acme-prod-chat`, is recorded as is under provider `Azure` and may show $0 until it is mapped to its model in Revenium.

```python
from openai import AzureOpenAI
import revenium_middleware.openai

client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-01"
)

response = client.chat.completions.create(
    model="my-gpt4-deployment",  # Azure deployment name
    messages=[{"role": "user", "content": "Hello!"}]
)
# Model name automatically resolved for pricing
```

**Streamed calls and the api-version:** Azure added `stream_options` to the chat completions API in api-version `2024-09-01-preview` ([Microsoft's api-version changelog](https://learn.microsoft.com/azure/foundry/openai/api-version-lifecycle)), and an older version refuses a request that carries it. On an `AzureOpenAI` client whose `api_version` is older (the `2024-02-01` above included), or on a call whose `extra_query` names an older `api-version`, the middleware does not add `stream_options` to a streamed chat call, so the call works as it does without the SDK, and it is recorded with zero tokens. On those older versions a `stream_options` you pass yourself is sent as you wrote it, so it fails there as it would without the SDK. From `2024-09-01-preview` on, the middleware asks for usage as it does for OpenAI: it adds `stream_options: {"include_usage": true}`, or turns `include_usage` on in a `stream_options` you pass yourself, unless you pass `stream_options=None`. The record carries the token counts only if your deployment sends the usage chunk back. The published spec of the `2024-10-21` GA api-version does not declare `stream_options`, so a deployment on a newer version may ignore the field, and the call is then recorded with zero tokens, or refuse it; for a refusal, set `REVENIUM_OPENAI_OMIT_STREAM_OPTIONS=true` (see [Usage on streamed chat calls](#openai)).

**Azure environment variables:**
- `AZURE_OPENAI_ENDPOINT` - Your Azure OpenAI endpoint
- `AZURE_OPENAI_API_KEY` - Your Azure OpenAI API key
- `AZURE_OPENAI_DEPLOYMENT` - Default deployment name

**Examples:** `examples/openai/` - `openai_basic.py`, `openai_streaming.py`, `azure_basic.py`, `azure_streaming.py`

#### xAI (Grok)

Point the OpenAI client at xAI and calls are recorded with provider `XAI`, so xAI spend is priced and reported as xAI rather than OpenAI.

A spending cap on a Grok model also stops calls that use the short names xAI publishes for it, such as `grok-4.20`; see [Cost Controls / Enforcement](#cost-controls--enforcement) for how model filters treat vendor aliases.

On a Grok reasoning model the reasoning tokens xAI bills are counted as output, and each record carries xAI's own charge for the call (`cost_in_usd_ticks`) as its total cost. This applies when the client's base URL is on `x.ai`; Grok reached through a proxy or gateway is recorded as the OpenAI-compatible call it appears to be.

```python
import os
from openai import OpenAI
import revenium_middleware.openai

client = OpenAI(
    api_key=os.getenv("XAI_API_KEY"),
    base_url="https://api.x.ai/v1"
)

response = client.chat.completions.create(
    model="grok-4.20-0309-non-reasoning",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

#### OpenRouter

Point the OpenAI client at OpenRouter and calls are recorded with provider and model source `OPENROUTER`, so OpenRouter spend is reported as OpenRouter rather than OpenAI and a spending cap scoped to OpenRouter applies to it. This covers chat, Responses and embeddings calls, sync and async, streamed or not, on any base URL whose host is `openrouter.ai` or one of its subdomains; a proxy or gateway on your own domain is recorded as the OpenAI-compatible call it appears to be.

```python
import os
from openai import OpenAI
import revenium_middleware.openai

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

response = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

### Anthropic

Supports messages, streaming, vision/multimodal, and AWS Bedrock integration.

```python
from dotenv import load_dotenv
load_dotenv()

import anthropic
import revenium_middleware.anthropic  # Auto-initializes

client = anthropic.Anthropic()

# Basic message
message = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=100,
    messages=[{"role": "user", "content": "Hello!"}],
    usage_metadata={
        "organizationName": "AcmeCorp",
        "productName": "support-bot",
        "trace_id": "session-456"
    }
)

# Streaming
with client.messages.stream(
    model="claude-opus-4-7",
    max_tokens=200,
    messages=[{"role": "user", "content": "Tell me a story"}],
    usage_metadata={"task_type": "creative"}
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

Async streaming is metered the same way, with the same metadata:

```python
import asyncio
import anthropic
import revenium_middleware.anthropic

client = anthropic.AsyncAnthropic()

async def main():
    async with client.messages.stream(
        model="claude-opus-4-7",
        max_tokens=200,
        messages=[{"role": "user", "content": "Tell me a story"}],
        usage_metadata={"task_type": "creative"}
    ) as stream:
        async for text in stream.text_stream:
            print(text, end="", flush=True)
        # await stream.get_final_message() works too; either way the
        # completion is metered once when the block exits.

asyncio.run(main())
```

**Note:** The middleware meters `messages.create` (including `create(stream=True)`), `messages.stream` and `messages.parse`, and the same calls on `client.beta.messages` (`create`, `stream`, `parse`, each step of `tool_runner` and, on the Anthropic client, each turn of a `thread`), sync and async, including their `with_raw_response` and `with_streaming_response` forms, on the Anthropic, Bedrock and Vertex AI clients. `tool_runner` and `thread` do not accept `usage_metadata=`; set metadata for their calls with `@revenium_metadata` (see [Decorator Support](#decorator-support)). Calls listed under [Calls the SDK does not meter](#calls-the-sdk-does-not-meter), message batches among them, are not metered.

A call the provider refuses sends one record with stop reason `ERROR`, zero tokens and the error's class and HTTP status as its error reason (plus the provider's redacted error message when both `REVENIUM_CAPTURE_ERROR_MESSAGES` and `REVENIUM_CAPTURE_PROMPTS` are `true`; a provider's error can quote the request, so it is never sent with prompt capture off; at most 255 characters, keeping its "(HTTP <status>)" ending), as does a `create(stream=True)` stream that breaks off part-way. The HTTP status is also sent as the record's error code; a call that got no HTTP error answer (a connection error, a timeout, or a stream that broke off) has none. Your code still gets the original exception. A `messages.stream()` call on a plain `Anthropic` client pointed at a Bedrock URL (the Bedrock fast path) that Bedrock refuses or breaks off sends one such record too, with Bedrock's HTTP status. Other calls served through the Bedrock fast path, and calls a spending cap refuses, send no error record. A raw boto3 Claude stream metered with `REVENIUM_BEDROCK_TRANSPORT=1` (`invoke_model_with_response_stream`, `converse_stream`) that breaks off part-way carries the same error reason, and an error code only when the error carries an HTTP error status, but keeps the AWS request id as its transaction id and, with prompt capture on, its prompt and partial reply.

#### AWS Bedrock

The middleware meters Claude on AWS Bedrock through `AnthropicBedrock`, with automatic detection.

```python
import anthropic
import revenium_middleware.anthropic

# Bedrock is automatically detected when AWS credentials are available
# and base_url contains 'amazonaws.com'
client = anthropic.AnthropicBedrock(
    aws_region="us-east-1"
)

message = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=100,
    messages=[{"role": "user", "content": "Hello from Bedrock!"}]
)
```

**Provider detection** automatically routes between Bedrock and direct Anthropic API based on:
- AWS credentials availability (`aws configure`, IAM roles, environment variables)
- Base URL detection (when `base_url` contains `amazonaws.com`). The Anthropic SDK's Foundry and Google Cloud clients are labelled by their class first, so one behind an AWS-hosted gateway stays `Foundry` or `Google`
- Defaults to direct Anthropic API - Bedrock only used when explicitly configured

**Bedrock environment variables:**

| Variable | Description | Default |
|----------|-------------|---------|
| `AWS_REGION` | AWS region for Bedrock | `us-east-1` |
| `REVENIUM_BEDROCK_DISABLE` | Set to `1` to disable Bedrock support for Anthropic clients (Bedrock detection only - Foundry and Google Cloud detection are unaffected). Raw boto3 calls metered with `REVENIUM_BEDROCK_TRANSPORT`, and LangChain's `ChatBedrock` and `ChatBedrockConverse`, are recorded as Bedrock | Not set |
| `REVENIUM_BEDROCK_TRANSPORT` | Set to `1` or `true` to meter Claude models called through a raw `boto3.client("bedrock-runtime")` (`invoke_model`, `invoke_model_with_response_stream`, `converse`, `converse_stream`); other Bedrock models are never metered this way. Also needed, with `import revenium_middleware.anthropic`, for a LangChain `ChatBedrock` call by an application inference profile or Provisioned Throughput ARN to be recorded under its Claude model instead of the ARN at zero cost, and for a `ChatBedrockConverse` call by an application inference profile to carry its `us.` or `eu.` geography | Not set |

**AWS authentication**: an `AnthropicBedrock` client uses its own `aws_access_key` / `aws_secret_key` / `aws_session_token`, `aws_profile` or Bedrock `api_key`, exactly as without the middleware. A plain `anthropic.Anthropic` client with a Bedrock `base_url` uses the standard credential chain: environment variables, `~/.aws/credentials`, IAM roles, AWS SSO. Required permissions: `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream`.

**Raw boto3 calls, application inference profiles and Provisioned Throughput**: with `REVENIUM_BEDROCK_TRANSPORT=1`, raw `boto3.client("bedrock-runtime")` calls to Claude (`invoke_model`, `invoke_model_with_response_stream`, `converse`, `converse_stream`) are metered and capped. A call written as a cross-Region inference profile ARN or a foundation model ARN is recorded and priced under the model id the ARN names (`us.anthropic.claude-haiku-4-5-20251001-v1:0`, `anthropic.claude-haiku-4-5-20251001-v1:0`), as the same call by that plain id is. A Claude call through an application inference profile ARN (`arn:aws:bedrock:<region>:<account>:application-inference-profile/<id>`) also needs `bedrock:GetInferenceProfile`, and one through a Provisioned Throughput ARN (`arn:aws:bedrock:<region>:<account>:provisioned-model/<id>`) needs `bedrock:GetProvisionedModelThroughput`, because neither ARN names the model: the SDK looks each ARN up once per process, in the background, starting at its first call, and from then on records and caps the call under the Claude model it runs. The lookup never delays your call: a call made before it answers, usually only the first in a process, is not checked against spending caps, and its record is held and sent once the lookup answers, a few seconds late, with its real end time, under the Claude model the ARN runs. The lookup uses the proxy, client certificate and CA bundle set on your boto3 client. A Provisioned Throughput call is recorded under its foundation model (for example `anthropic.claude-haiku-4-5-20251001-v1:0`), so the cost Revenium shows is the on-demand equivalent of its tokens, not the hourly price AWS bills, and a cost cap fills at that rate: a breached cost BLOCK cap can stop calls on capacity you have already paid for. Without the permission the call still goes through, uncapped, and is recorded under the ARN with its token counts at no cost, and the SDK logs one warning per ARN naming the permission to grant. A raw `invoke_model` or `invoke_model_with_response_stream` call is recorded that way only when its body, passed as bytes or a string, is an Anthropic Messages request (it carries `anthropic_version`), since the SDK cannot otherwise tell it is Claude; other raw invoke calls stay unrecorded. A raw `converse` or `converse_stream` call is recorded that way whatever model the ARN runs, because a Converse request does not name one. A lookup that fails for a temporary reason (an outage, a dropped connection, an expired session token) is retried every 5 minutes in the background, and until then its calls are recorded under the ARN the same way. Held records are sent when the process exits and by `flush_metering()`, which first waits up to 2 seconds, and never more than half its time budget, for a lookup still running; a record whose model is still unknown then is sent under the ARN. At most 1,000 calls are held per process (200 with prompt capture on); beyond that the oldest is recorded under its ARN at once, with one warning. Once the lookup has answered, raw boto3 calls by profiles and Provisioned Throughputs that run a non-Claude model are not metered. A profile copied from a US or EU cross-Region profile is recorded and priced as that profile (for example `us.anthropic.claude-haiku-4-5-20251001-v1:0`), so its cost matches the regional rate AWS bills. A profile copied from an Australia, Japan, APAC, India or global cross-Region profile, or on a single Region, is recorded under the model id (`anthropic.claude-haiku-4-5-20251001-v1:0`). A cap on either id or on the Claude model name (`claude-haiku-4-5-20251001`) applies to the call. With cost controls on, a sync `AnthropicBedrock` call by an application inference profile ARN is also capped under the Claude model the profile routes to, using the same once-per-process lookup and the same `bedrock:GetInferenceProfile` permission; without the permission it is still metered but cannot be capped by model. A failed lookup is remembered only for the credentials that made it, so a client with the permission still looks the profile up and is metered and capped. An `AsyncAnthropicBedrock` call by a profile is capped that way once the profile has been looked up by a sync or raw boto3 call in the same process. LangChain `ChatBedrock` and `ChatBedrockConverse` calls by these ARNs follow the same rule: a call made before the lookup answers is held and recorded once under the Claude model, and a call whose lookup is denied or fails is recorded under the ARN with its token counts (the warning above names the permission to grant). A LangChain call by an ARN that runs a non-Claude model keeps its ARN record with its token counts. A `ChatBedrockConverse` call by an application inference profile is the exception, because langchain-aws names the profile's base model itself: a call made before the lookup answers is held and recorded under the model the lookup names, with the `us.` or `eu.` prefix of a profile copied from a US or EU cross-Region profile, and when its lookup is denied, fails, has not answered after 30 seconds or at exit, or finds a non-Claude model, it is recorded under that base model, never under the ARN. With the transport off, the default, a LangChain `ChatBedrock` call by an application inference profile or Provisioned Throughput ARN, or a `ChatBedrockConverse` call by a Provisioned Throughput ARN, is recorded under the ARN at zero cost, and the SDK logs one warning per process saying so (a `ChatBedrockConverse` call by an application inference profile is recorded under its base model without the geography prefix, and logs no warning); to record those calls under the Claude model they run, set `REVENIUM_BEDROCK_TRANSPORT=1` and add `import revenium_middleware.anthropic` to your code, which a LangChain-only setup does not import on its own.

**Supported Bedrock models:**

| Anthropic Model | Bedrock Model ID |
|----------------|------------------|
| `claude-opus-4-7` | `anthropic.claude-opus-4-7` |
| `us.claude-opus-4-7` | `us.anthropic.claude-opus-4-7` |
| `eu.claude-opus-4-7` | `eu.anthropic.claude-opus-4-7` |
| `au.claude-opus-4-7` | `au.anthropic.claude-opus-4-7` |
| `global.claude-opus-4-7` | `global.anthropic.claude-opus-4-7` |
| `claude-3-opus-20240229` | `anthropic.claude-3-opus-20240229-v1:0` |
| `claude-3-sonnet-20240229` | `anthropic.claude-3-sonnet-20240229-v1:0` |
| `claude-3-haiku-20240307` | `us.anthropic.claude-3-5-haiku-20241022-v1:0` |
| `claude-3-5-sonnet-20240620` | `anthropic.claude-3-5-sonnet-20240620-v1:0` |
| `claude-3-5-sonnet-20241022` | `anthropic.claude-3-5-sonnet-20241022-v2:0` |
| `claude-3-5-haiku-20241022` | `anthropic.claude-3-5-haiku-20241022-v1:0` |

For other models, the middleware uses the format `anthropic.{model_name}`.

Bedrock usage is reported with provider `Bedrock` and model source `ANTHROPIC` (or the model's vendor for LangChain `ChatBedrock`), and caps on `AWS` still match.

#### Microsoft Foundry

Claude served through Microsoft Foundry is metered by the same patched endpoints as the
direct Anthropic API - the Anthropic SDK's Foundry clients need no extra setup.

```python
import anthropic
import revenium_middleware.anthropic

# Foundry is detected from the client class, so a custom base_url is fine too
client = anthropic.AnthropicFoundry(
    resource="your-resource",  # or ANTHROPIC_FOUNDRY_RESOURCE
)

message = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=100,
    messages=[{"role": "user", "content": "Hello from Foundry!"}]
)
```

Foundry usage is reported with provider `Foundry` and model source `ANTHROPIC`, so the spend
is separated from direct-Anthropic totals while still priced against the Anthropic rate card
that Foundry bills at. `AsyncAnthropicFoundry` is metered the same way, as is
`client.messages.stream()`.

#### Google Cloud (Anthropic managed)

Claude reached through your Google Cloud project with the Anthropic SDK's Google Cloud
client (anthropic 2.4.0 or later) is metered by the same patched endpoints, with no extra setup.

```python
import anthropic
import revenium_middleware.anthropic

# Detected from the client class, so a custom base_url is fine too
client = anthropic.AnthropicGoogleCloud(
    project="your-project",
    location="global",
    workspace_id="your-workspace-id",
)

message = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=100,
    messages=[{"role": "user", "content": "Hello from Google Cloud!"}]
)
```

Google Cloud usage is reported with provider `Google` and model source `ANTHROPIC`, the
values the Node SDK sends for Google-billed Claude, because Google Cloud Marketplace bills
these calls. `AsyncAnthropicGoogleCloud` is metered the same way, as is
`client.messages.stream()`. A spending cap scoped to the `Google` provider counts these
calls; one scoped to `ANTHROPIC` does not. Claude through the older `AnthropicVertex`
client is still reported with provider `ANTHROPIC`.

**Examples:** `examples/anthropic/` - `anthropic-basic.py`, `anthropic-streaming.py`, `anthropic-bedrock.py`, `anthropic-advanced.py`

---

### Google AI (Gemini / Vertex AI)

Supports chat completions, streaming, embeddings, image generation (Imagen), and vision/multimodal. The Google AI SDK (`google-genai`) is the recommended path for both the Gemini Developer API (API key) and Vertex AI (`genai.Client(vertexai=True, ...)`): it counts chat tokens on both, and embedding tokens on Vertex AI. The SDK still meters calls made through the Vertex AI SDK (`vertexai`), but Google deprecated that SDK's generative AI modules (`generative_models`, `language_models`, `vision_models`) and its releases after June 24, 2026 do not include them; see [Google's notice](https://cloud.google.com/vertex-ai/generative-ai/docs/deprecations/genai-vertexai-sdk). Use google-genai with `vertexai=True` for new work.

```bash
# Google AI SDK (Gemini Developer API, or Vertex AI with vertexai=True)
pip install "revenium-python-sdk[google-genai]"

# Vertex AI SDK (vertexai package)
pip install "revenium-python-sdk[google-vertex]"
```

#### Google AI SDK

```python
from dotenv import load_dotenv
load_dotenv()

import revenium_middleware.google
from google import genai

client = genai.Client()
response = client.models.generate_content(
    model="gemini-2.0-flash-001",
    contents="Hello! Introduce yourself in one sentence.",
    usage_metadata={
        "organizationName": "AcmeCorp",
        "task_type": "chat"
    }
)
print(response.text)
```

The same call on Vertex AI, with the same metering:

```python
client = genai.Client(vertexai=True, project="your-gcp-project", location="us-central1")
response = client.models.generate_content(
    model="gemini-2.0-flash-001",
    contents="Hello! Introduce yourself in one sentence.",
    usage_metadata={"organizationName": "AcmeCorp", "task_type": "chat"}
)
print(response.text)
```

#### Vertex AI SDK (deprecated by Google)

Google deprecated the generative AI modules of this SDK; see the notice above. Use the google-genai example above for new code.

```python
from dotenv import load_dotenv
load_dotenv()

import revenium_middleware.google
import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(project="your-gcp-project", location="us-central1")
model = GenerativeModel("gemini-2.0-flash-001")
response = model.generate_content("Hello!")
print(response.text)
```

**Which SDK should I choose?**

| Use Case | Recommended SDK | Why |
|----------|----------------|-----|
| Quick prototyping | Google AI SDK | Simple API key setup |
| Production applications | Google AI SDK with `vertexai=True` | Full token counting, including embeddings, on Vertex AI |
| Embeddings-heavy workloads | Google AI SDK with `vertexai=True` | Vertex AI returns a token count for every embedded text |
| Existing Vertex AI SDK code | Vertex AI SDK (deprecated by Google) | Still metered; migrate to google-genai with `vertexai=True` |

**Note:** With the Vertex AI SDK (`vertexai`), a chat session that runs your Python tools through automatic function calling records a streamed `generate_content` or `generate_content_async` call that a tool makes, under the chat message that ran the tool. A streamed `send_message` that a tool makes is not recorded.

**Note:** On Vertex AI (`genai.Client(vertexai=True, ...)`) google-genai embeddings are recorded with the input tokens Google returns for every text. The Gemini API (API key) returns no token count for embeddings, so those calls are recorded with 0 tokens, and still tracked.

A `generate_content` or `generate_content_stream` call through the Google AI SDK (the Gemini API, or Vertex AI with `genai.Client(vertexai=True)`) that Google refuses (a 429 or 500, for example), sync, async or streamed, sends one record with stop reason `ERROR`, zero tokens and the error's class and HTTP status as its error reason; a stream that breaks off part-way is recorded with stop reason `ERROR` too. The HTTP status is also sent as the record's error code; a call that got no HTTP error answer (a connection error, a timeout, or a stream that broke off) has none. Your code still gets Google's own exception. Embeddings, Imagen, Veo, calls made with the `vertexai` library and calls a spending cap refuses send no error record.

**Images from Gemini image models:** an image made with `generate_content` or `generate_content_stream` on a Gemini image model (for example `gemini-3.1-flash-lite-image`), through google-genai (the Gemini API, or `genai.Client(vertexai=True)`) or the `vertexai` library, sync, async or streamed, sends two records that share the call's trace, job and customer. An image record (operation type `IMAGE`, transaction id the chat record's plus `-image`) carries the number of images and is priced at the model's per-image price in Revenium; the chat record carries only the answer's text tokens, with the image tokens Google reports removed. Known limits: the per-image price is one fixed price per model, so 2K and 4K images are under-billed; interim "thought" images are not counted, only the final images are; when Google does not report the image's token share, the image tokens also stay on the chat record; a call that fails or a stream that breaks off is recorded as chat only.

**Gemini images through LiteLLM and Griptape:** each Gemini image call made through the LiteLLM client (`litellm.completion` / `acompletion`, streamed or not, with a `gemini/...` or `vertex_ai/...` image model) or through the Griptape LiteLLM driver in direct mode (no `proxy_url` or `LITELLM_PROXY_URL`) now sends one extra image record and a smaller chat record: the image tokens move out of the chat record. Totals for those calls change, because images are priced per image. Calls made before the upgrade are not changed. The image record is sent under provider `Google` with the bare model name, so it matches the per-image price rows. The chat record of the same call is filed under provider `Google` too, as every LiteLLM record names the provider that served it (see the LiteLLM provider table), and the pre-call spending-cap check names the call `Google`, so a cap scoped to provider Google counts both records and can stop the call. Known limits: LiteLLM does not mark Gemini's interim thought images, so when the request asks for thoughts (`thinking`, `reasoning_effort` or a thinking config) at most one image per answer choice is counted; on LiteLLM 1.76.1 to 1.80.4, which return the image without its token share, the call stays one chat record; a failed call or a stream broken off by an error is recorded as chat only. The LiteLLM gateway (the Revenium guardrail and the deprecated callback, and so a Griptape driver pointed at a gateway) records Gemini images the same way, with the image record under the gateway's own source. The LangChain unified handler fallback splits an unstreamed LangChain `ChatVertexAI` Gemini image answer (`invoke`, `ainvoke`, `batch`) the same way, with the image record under provider `Google`. Two LangChain paths still record Gemini images as chat: a streamed `ChatVertexAI` call, because LangChain drops the per-modality usage from stream chunks, and `ChatGoogleGenerativeAI` without the google-genai integration, because its usage carries no per-modality detail. With `ChatVertexAI`, when thoughts are requested (`include_thoughts`) or the answer carries a thinking block, at most one image per answer is counted, because LangChain does not mark interim thought images.

**Google AI environment variables:**
- `GOOGLE_API_KEY` - For Google AI SDK
- `GOOGLE_CLOUD_PROJECT` - For Vertex AI SDK
- `GOOGLE_CLOUD_LOCATION` - Vertex AI region (default: `us-central1`)

**For Vertex AI**, authenticate with: `gcloud auth application-default login`

**Examples:** `examples/google/` - `getting_started_google_ai.py`, `getting_started_vertex_ai.py`, `simple_streaming_test.py`, `simple_embeddings_test.py`

---

### Ollama

Supports chat completions, text generation, embeddings, and streaming. Works with any Ollama model.

```python
from dotenv import load_dotenv
load_dotenv()

import ollama
import revenium_middleware.ollama  # Auto-initializes

# Chat completion
response = ollama.chat(
    model='qwen2.5:0.5b',
    messages=[{'role': 'user', 'content': 'Why is the sky blue?'}],
    usage_metadata={
        "organizationName": "AcmeCorp",
        "task_type": "chat"
    }
)
print(response['message']['content'])

# Streaming
for chunk in ollama.chat(
    model='qwen2.5:0.5b',
    messages=[{'role': 'user', 'content': 'Tell me a story'}],
    stream=True
):
    print(chunk['message']['content'], end='', flush=True)

# Text generation
response = ollama.generate(model='qwen2.5:0.5b', prompt='Once upon a time')

# Embeddings (single and batch)
response = ollama.embed(model='nomic-embed-text', input='Hello world')
response = ollama.embed(model='nomic-embed-text', input=['Text 1', 'Text 2', 'Text 3'])
```

**Supported endpoints:** `chat()`, `generate()`, `embed()` and the legacy `embeddings()`, whether called at module level (`ollama.chat()`) or on an explicit client such as `ollama.Client(host="http://my-ollama:11434")` or `ollama.AsyncClient(...)`, streamed or not.

A `chat()` or `generate()` call the Ollama server refuses (a 500, for example), streamed or not, sends one record with stop reason `ERROR`, zero tokens and the error's class and HTTP status as its error reason; a stream that breaks off part-way is recorded with stop reason `ERROR` too. The HTTP status is also sent as the record's error code; a call that got no HTTP error answer (a connection error, a timeout, or a stream that broke off) has none. Your code still gets Ollama's own exception. Embeddings and calls a spending cap refuses send no error record.

**OpenAI compatibility mode:** You can also use Ollama with the OpenAI SDK:

```python
import openai
import revenium_middleware.openai

openai.api_key = 'ollama'
openai.base_url = 'http://localhost:11434/v1/'

response = openai.chat.completions.create(
    model="gemma2:2b",
    messages=[{"role": "user", "content": "Hello!"}],
    usage_metadata={"organizationName": "AcmeCorp"}
)
```

**Prerequisites:** Ensure Ollama is running (`ollama serve`) before making API calls.

**Examples:** `examples/ollama/` - `getting_started.py`, `example_streaming.py`, `example_metadata.py`, `embeddings_example.py`

---

### LiteLLM

Supports all LLM providers available through LiteLLM with two integration patterns: client-side middleware and server-side proxy callbacks.

#### Client Mode

```python
from dotenv import load_dotenv
load_dotenv()

import revenium_middleware.litellm.client.middleware  # Auto-initializes
import litellm
import os

litellm.api_base = os.getenv("LITELLM_PROXY_URL")
litellm.api_key = os.getenv("LITELLM_API_KEY")

response = litellm.completion(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}],
    usage_metadata={
        "organizationName": "AcmeCorp",
        "task_type": "chat"
    }
)
```

Client mode meters `completion`, `acompletion`, `text_completion`, `atext_completion`, `completion_with_retries` and `acompletion_with_retries`, streamed or not, and `embedding` / `aembedding` as embedding calls. When you stream without `stream_options={"include_usage": True}`, the middleware asks LiteLLM for the usage chunk itself and keeps it out of your stream. LiteLLM forwards `stream_options` to OpenAI-compatible servers (it skips parameter validation for it and does not drop it), and the option is what makes LiteLLM append the usage chunk. The chunk carries the provider's token counts when the provider reports them, and LiteLLM's own token estimate when it does not. If your server refuses the option and answers a streamed call with an error, pass `additional_drop_params=["stream_options"]` on the call, or put it in a Router deployment's `litellm_params` (or the same key under `litellm_params` in a proxy `model_list` entry). LiteLLM then leaves the option out of the request, the call still succeeds, and it is still recorded once. For `completion` and `acompletion` the record carries the counts described above. The same holds for a streamed `text_completion`. On litellm releases before 1.63.12, LiteLLM stops reading a streamed `text_completion` at the server's usage chunk, which comes after the last text, and fills its own usage chunk with its token estimate even when the server sent real counts. The SDK reads the server's counts as LiteLLM parses that chunk and records them instead, so the record carries the server's counts on every release (measured on 1.53.1, 1.55.4 and 1.105.7). When the server sends no counts, the record carries LiteLLM's estimate. A streamed `atext_completion` on those releases is recorded with the server's counts too, where it was recorded with zero tokens; when the server sends no counts it is still recorded with zero tokens. Known limit, not fixed: on those releases (measured on 1.53.1 and 1.55.4) a streamed `atext_completion` reaches your code without its text, only its final chunk, because LiteLLM puts a zero usage on every chunk of that stream and the SDK hides those chunks as the usage chunk it asked for. For `completion` and `acompletion` this was checked on litellm 1.53.1, the oldest release pip can install under the SDK's pin, and on every later release tested. For `text_completion` it needs litellm 1.55.4 or later; on older releases the option is still sent. The SDK does not add a setting of its own for this. `litellm.responses` and `litellm.aresponses` are not metered, except on providers LiteLLM serves through `completion`. A completion that fails, or a stream that breaks off, sends one record with stop reason `ERROR`, zero tokens for a call that never started, and the error's class and HTTP status as its error reason (plus the provider's redacted error message when both `REVENIUM_CAPTURE_ERROR_MESSAGES` and `REVENIUM_CAPTURE_PROMPTS` are `true`; a provider's error can quote the request, so it is never sent with prompt capture off); your code still gets the original exception. The HTTP status is also sent as the record's error code; a call that got no HTTP error answer (a connection error, a timeout, or a stream that broke off) has none. LiteLLM gives a connection error a 500 and a timeout a 408 that no server answered, so those get no error code and no HTTP status in their error reason, including the `InternalServerError` LiteLLM raises for a refused connection on its `openai/` and `anthropic/` providers. When LiteLLM raises a real provider answer as a connection error or a timeout and keeps the HTTP answer in the error's chain, the call records the status the provider sent, such as a provider's 504 or 408. Failure records sent by the LiteLLM gateway (proxy) are described under Proxy Mode below. LiteLLM reads `base_url` as an alias of `api_base`, with `base_url` winning when both are given, and the SDK does the same: that address decides whether a call is Perplexity's and which provider the call is recorded under.

Every LiteLLM record, from client mode or the gateway, names the provider LiteLLM sent the call to, with the label the SDK's own integration for that provider sends, and a provider-scoped spending cap judges the call under the same label:

| LiteLLM provider | Recorded provider |
|------------------|-------------------|
| `anthropic`, `anthropic_text` | `ANTHROPIC` |
| `openai`, `text-completion-openai` | `OPENAI` |
| `azure`, `azure_text` | `Azure` |
| `bedrock` | `Bedrock` |
| `gemini`, `vertex_ai`, `vertex_ai_beta` | `Google` (`ANTHROPIC` for a Claude model on Vertex AI) |
| `azure_ai` (Microsoft Foundry) | `Foundry` for a Claude model, `LITELLM` for any other |
| `xai` | `XAI` |
| `perplexity` | `PERPLEXITY` |
| `ollama`, `ollama_chat` | `OLLAMA` |
| `mistral` | `MISTRAL` |
| `cohere`, `cohere_chat` | `COHERE` |
| `huggingface` | `HUGGINGFACE` |
| any other, or none named | `LITELLM` |

So a cap on Anthropic holds Claude through LiteLLM on Anthropic's API, Vertex AI and Microsoft Foundry; Claude on Bedrock is recorded under `Bedrock` and held by a cap on Bedrock, as a direct Bedrock call is.

In client mode an OpenAI-compatible route whose address (`base_url`, else `api_base`) has the host `perplexity.ai` or one of its subdomains counts as `perplexity`, with Perplexity's reported cost; a URL that only mentions Perplexity in its path or another host name does not, and is recorded under `OPENAI` with no reported cost. Behind a gateway or relay, route the call with the `perplexity/` prefix (or `custom_llm_provider="perplexity"`) to keep Perplexity's label and reported cost. On the gateway the label follows the provider LiteLLM routed the call to, so an operator's `openai/` deployment whose `api_base` names Perplexity is recorded under `OPENAI` while it still carries Perplexity's reported cost. `model_source` is `LITELLM` on every LiteLLM record. Each record also carries `model_host`, LiteLLM's own name for the provider it sent the call to (`anthropic`, `openai`, `azure`, `bedrock`, `gemini`, ...), spelled as coding-assistant records spell it: `vertex_ai` is sent as `vertex`, `azure_ai` as `foundry`, and LiteLLM's variant names such as `anthropic_text` or `ollama_chat` as their family. The platform's pricing reads `model_host` before `provider`, so Claude on Vertex AI is `ANTHROPIC` on `vertex`, Claude on Bedrock `Bedrock` on `bedrock` and Claude on Microsoft Foundry `Foundry` on `foundry`; a call whose provider LiteLLM did not name has no `model_host`, and on the gateway the model the caller requested never names it. Every record client mode, the guardrail and the deprecated callback send is labelled this way: completions, text completions and embeddings, streamed or not, failed calls, streamed `/v1/messages` and `/v1/responses` calls through the guardrail, and the advisor and compaction pass records, which take their main record's labels. Client mode checks caps under the same label, also for a call selective metering leaves unrecorded. The gateway checks caps before LiteLLM routes the call: under the provider every deployment of the requested model goes to, else the provider the requested model's prefix names (`anthropic/...`). When the deployments behind a model name go to different providers, a deployment names no provider, a name has no deployment and no prefix, the request's own `custom_llm_provider`, `api_base` or `base_url` sends it to another provider than its deployments, the request carries its own `user_config` (LiteLLM then serves it from a router built from the caller's model list, not the gateway's deployments), or its `model` names several models separated by commas, every provider-scoped cap applies to the call. The gateway reads its router for this only while the circuit breaker is on.

**Upgrading from a release that recorded every LiteLLM call as `LITELLM`:** a spending cap, alert or dashboard scoped to provider `LITELLM` stops counting, and a cap stops holding, LiteLLM calls to a provider in the table above; it still covers providers with no label. A cap scoped to one of those providers, such as Anthropic, starts counting their LiteLLM spend and refusing their LiteLLM calls once breached, so a cap already near its limit can start refusing calls it let through before. To keep a rule over the same calls, scope it to the providers they are now recorded under. Rows recorded before the upgrade keep `LITELLM`.

**Perplexity cost in client mode.** A Perplexity call through the LiteLLM client, plain or streamed with `completion` or `acompletion`, is recorded at the cost Perplexity reported, request and search fees included, with its input and output parts. On a stream the SDK reads it from Perplexity's own answer, not from the figure LiteLLM writes on the stream's usage chunk, which is LiteLLM's price and, with custom prices set on the call or on a Router deployment, that price instead. On an async stream LiteLLM keeps Perplexity's figure only in its own internal list of the stream's pieces, so the SDK reads it there; this was measured on LiteLLM 1.105.7 and 1.110.2. A later LiteLLM that drops that list leaves an async stream on the figure its usage chunk carries, unless LiteLLM marked that figure as its own bill, in which case no cost is sent. When Perplexity's answer carries no charge, or a total of zero, no cost is sent and Revenium prices the call by its tokens. A streamed `text_completion` or `atext_completion` to Perplexity still carries the figure on LiteLLM's usage chunk: on LiteLLM 1.105.7 and 1.110.2 its stream keeps Perplexity's breakdown on no chunk and in no list the SDK can read, so with custom prices that chunk holds LiteLLM's price (4.5 against Perplexity's 0.00876 in the SDK's test fixture).

Inside a LiteLLM proxy running `ReveniumGuardrail` with `default_on: true` and `post_call` among its modes, client mode leaves each proxied request to the guardrail, so the request is recorded once, with the guardrail's subscriber. The row names the deployment's model (the `litellm_params.model` behind the `model_name` your callers use, without its provider prefix), so a call to an alias is priced as the model it reached. The guardrail also meters streamed `/v1/responses` calls (Codex CLI, the OpenAI Agents SDK) for every provider. Client mode still records the proxied calls the guardrail does not meter, which today are streamed `/v1/completions` calls, and every call your own code in the proxy's process makes to LiteLLM directly. A streamed `/v1/completions` call that fails is recorded once, by the guardrail, when its `pre_call` hook ran on the request; with `post_call` only, or with `scan_raw_request`, client mode records it. A `/v1/completions` call whose `stream` is truthy but not `true` (such as `1`) and that the provider answers without a stream is recorded once by the guardrail, as not streamed. A failed attempt the router retries is not recorded on its own, as for chat calls; only the request's final outcome is.

A guardrail without `default_on: true` runs only on the requests that name it (`"guardrails": ["revenium"]` in the request body). Client mode leaves those requests to it too, so each one is recorded once, by the guardrail, with the caller's subscriber, organization and product. Requests that do not name it are recorded by client mode, as on a proxy with no guardrail. Three kinds of named request are still recorded once by client mode, without that attribution (with `REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER` on, they do name the key's owner as subscriber, and still no organization or product):

- a streamed `/v1/completions` call, whose end reaches none of the guardrail's hooks;
- a failed text completion or chat call, including a stream the provider breaks off, when the guardrail's `pre_call` hook did not run on the request (`post_call` only in its mode, a per-tag mode whose tag selects `post_call` only, or `scan_raw_request`), because the guardrail then records no failure; the same call's success is the guardrail's record. A failed embedding on such a request is recorded by neither, named or not: the client wrapper records no failed embedding;
- a streamed `/v1/responses` call that LiteLLM bridges through `litellm.acompletion`, because such a guardrail does not meter Responses streams. A provider's native Responses stream is not recorded.

With a per-tag mode, LiteLLM picks the hooks from the request's tags, and client mode asks the same question of the same request: a tag whose mode leaves out `post_call` leaves the request's success to client mode, while its failure is still recorded by the guardrail when the tag's mode includes `pre_call`, whose hook ran. This holds for a `default_on: true` guardrail with a per-tag mode too, on every request rather than only the ones that name it: each request whose tag runs `post_call` is recorded once, by the guardrail. A `default_on: true` guardrail whose mode leaves out `post_call` altogether, such as `pre_call` only, leaves every success to client mode and records each failed chat call or text completion itself, once.

#### Proxy Mode

`ReveniumGuardrail` is the LiteLLM proxy integration. It is a LiteLLM
`CustomGuardrail` that **enforces the caller's budget before** the proxied call and
**meters usage after** it: successes, failures and streamed responses alike,
except calls a spending cap refuses.

```bash
pip install "revenium-python-sdk[litellm-proxy]"   # requires Python 3.10+
```

The extra requires **LiteLLM 1.94.0 or newer**. On LiteLLM 1.93.x the proxy cannot
load the guardrail from the config below: it only looks for a module file beside
`config.yaml` and stops with `Could not find module file`.

```yaml
guardrails:
  - guardrail_name: "revenium"
    litellm_params:
      guardrail: revenium_middleware.litellm.proxy.guardrail.ReveniumGuardrail
      mode:
        - "pre_call"    # budget enforcement
        - "post_call"   # usage metering
      default_on: true
```

`guardrails` is a **top-level** key, not a member of `litellm_settings`. Nested
under `litellm_settings` it reaches LiteLLM's legacy v1 guardrail loader, which
expects a different shape and exits the proxy at startup with
`GuardrailItem() argument after ** must be a mapping, not str`.

`mode` must be a **list** to enable both hooks; a single string restricts the
guardrail to that one event type. `pre_call` alone enforces without metering.
`post_call` alone meters successful calls without enforcing, but records no failed
calls: a failed call is recorded only for a request the Revenium guardrail's
`pre_call` hook ran on, so a request LiteLLM refuses for a wrong or missing key
sends no record. Adding `pre_call` enforces no budget unless
`REVENIUM_CIRCUIT_BREAKER_ENABLED=true`.

**A failed call** sends one record with stop reason `ERROR`, zero tokens (or the
tokens the error reports), and the error's class as its error reason, followed by
its HTTP status when the call got an HTTP error answer: `RateLimitError (HTTP 429)`
for a provider's rate limit, `HTTPException (HTTP 400)` for a request another
guardrail refused. That status is also the record's error code. A timeout or a
refused connection no server answered, and a failure with no HTTP status
(`RuntimeError`, say), carry no error code; a timeout that wraps a provider's
own 504 or 408 answer records that status. The message is added only as for the other integrations: with
`REVENIUM_CAPTURE_ERROR_MESSAGES=true`, redacted, at most 255 characters, and for
a provider's error or a guardrail's refusal, which can quote the request, only with
`REVENIUM_CAPTURE_PROMPTS=true` as well. The duration runs from when LiteLLM
started on the request (LiteLLM 1.102.0 and later; on older releases, from when
it first handed the call to a provider) to the failure, and is 0 when LiteLLM
recorded neither: before 1.102.0 for a call refused before it reached a provider,
and on the moderation and audio routes. The time to first token is 0 and the
completion start time is the moment of failure, as on the other integrations'
failed records. A content block, whether a guardrail's or a provider's
content-policy refusal, is recorded as `ERROR` with its class as the reason, not
as `CONTENT_FILTER`. The deprecated callback's failure record carries the same
error reason and error code. Both the guardrail and the deprecated callback record streamed chat calls as streamed.

**Streamed Perplexity calls are stored at token price.** On LiteLLM 1.110 and later, a streamed Perplexity call through the gateway is stored at token price, because LiteLLM writes its own bill over Perplexity's figure on a stream and keeps no copy of Perplexity's charge that the gateway can read. On LiteLLM 1.105.7 a streamed call is stored at Perplexity's cost, except a stream that arrives without a readable cost, which is stored at LiteLLM's own token estimate. Both leave out Perplexity's request and search fees, so recorded spend for these calls is far too low, and budgets and spending caps on it trip late: in the SDK's test fixture the stored figure is 0.000009 against the 0.00876 Perplexity charged, about 970 times low. Unstreamed Perplexity calls through the gateway are stored at Perplexity's cost.

**Pass-through routes.** With `default_on: true` and `post_call` among its modes, `ReveniumGuardrail` records a successful call through a LiteLLM pass-through route, such as Claude Code pointed at `<proxy>/anthropic`, once, streamed or not, also while the deprecated callback is still configured. Without those settings, do not count on the guardrail to record these calls.

- **Measured:** `/anthropic/v1/messages`, `/openai/v1/chat/completions` and Gemini's `generateContent` and `streamGenerateContent` under `/gemini`, on LiteLLM 1.94.0, 1.105.7 and 1.115.1, against local stand-ins for the providers. **Not measured:** every other provider, such as `/vertex_ai` and `/bedrock`; check that their calls appear in Revenium before you rely on them.
- **Streams.** On LiteLLM 1.94.0 and 1.105.7 a streamed `/anthropic` call is recorded only when the gateway calls `api.anthropic.com` itself, not another address set in `ANTHROPIC_API_BASE`; 1.115.1 reads both. A streamed OpenAI chat call needs `"stream_options": {"include_usage": true}`: without it OpenAI sends no token counts, and the record carries LiteLLM's own estimate, which can be far too low.
- **Whose limits.** LiteLLM does not show the limit check the request headers of these calls. With spending limits on and `pre_call` among the guardrail's modes, a call is therefore checked and recorded as the owner and team of its key, and the subscriber and organization headers are ignored: a call on a key with no owner, such as a key several people share, is recorded without a person, unless the key's own metadata names one (an `email`), in which case every call on that key is checked and recorded as that person. A person or organization that the caller names in the request body's `metadata` (a `headers` mapping there) is still read by the limit check, and the call is then checked and recorded as them. With limits off, or without `pre_call`, no limit is checked on these calls and the record names the person and organization in those headers. The other `x-revenium-*` headers, such as the agent, reach the record but not the limit check. An unstreamed call to a pass-through endpoint whose own configuration lists `guardrails` is recorded without any of these headers, limits on or off.
- **Counted once or twice.** A call to `/anthropic` is recorded under the `request-id` of Anthropic's answer, the id Claude Code also reports, so a call that both report is counted once while the shared call id described below is on, as it is by default, and the guardrail has `pre_call` among its modes. Without either, the record carries the answer's own id and the call is counted twice. Two cases are still counted twice: an unstreamed call to an endpoint whose own configuration lists `guardrails`, and an `/anthropic` or `/gemini` call that your application also records with this SDK. Let only one of the two report those.

**Speech and transcription are not metered by the gateway.** `ReveniumGuardrail` checks spending caps before a `/v1/audio/speech` or `/v1/audio/transcriptions` call, but sends no usage record when the call succeeds, because LiteLLM does not hand a successful audio call to the guardrail. That spend is not recorded under the gateway caller and does not count toward the caller's budgets or spending caps. A gateway process that also imports `revenium_middleware.openai` records OpenAI audio calls, but without the caller's attribution. A failed audio call is recorded as a failed call with no cost. The gateway has no `/v1/audio/translations` route. To meter audio today, call OpenAI from your own code with the OpenAI integration (see [Audio](#audio)).

**Budget enforcement** reuses the SDK's own circuit breaker, so a proxy enforces
exactly what every other Revenium integration enforces — including department
budgets. An organization cap is checked against the organization the call names,
which a caller can choose by header unless you pin it to the key's team (see
"Organization caps and the organization header" below). Per-person and department
limits are checked against the person the call names, which a caller can likewise
choose unless you pin it to the key's owner (see "Per-person limits and the subscriber
headers" below). Enforcement is opt-in via `REVENIUM_CIRCUIT_BREAKER_ENABLED=true`; see
[Cost Controls](#cost-controls). A blocked call never reaches the provider, the
caller receives HTTP 429, and no failed-call record is sent, as with the OpenAI and
Anthropic integrations:

```json
{"error": {"message": "Request blocked by Revenium enforcement rule: Team Budget",
           "type": "budget_exceeded", "guardrail": "revenium", "model": "gpt-4o",
           "budgets": [{"name": "Team Budget", "ruleId": 7, "threshold": 10.0,
                        "currentValue": 11.5, "resetsAt": "2026-10-01T00:00:00Z",
                        "spendReadAt": null}]}}
```

When the rule carries a deny message, the body's `message` ends with it, as `BudgetExceededError.message` does (see [Exception Contract](#exception-contract)).

Enforcement **fails open**: if the enforcement path is unreachable or misbehaves,
the call proceeds, and it proceeds without waiting. The pre-call check reads the
rules the SDK already has cached and refreshes them on a background thread, so a
Revenium endpoint that hangs, refuses connections, returns errors or rejects your
key (403) neither blocks nor slows the proxy. A failed refresh is retried once
per `REVENIUM_CB_POLL_INTERVAL_SECONDS` (default 30 s, minimum 5 s), not once per request. Right after the
proxy starts, before the first rules fetch completes, no rules are cached and
calls go through; see [Fail-Open vs Fail-Closed](#fail-open-vs-fail-closed).
Metering is likewise non-disruptive — nothing in the post-call path can turn a
successful LLM call into an error for the client.

**Attribution** travels as `x-revenium-*` request headers (subscriber, organization,
product, trace, task type, agent, subscription, quality score, and `x-revenium-effort`
for reasoning effort), with the calling virtual key's metadata as the fallback —
`revenium_user_id`, `revenium_organization_name`, `revenium_key_name`, and
`revenium_agentic_job_*`. A call pinned to its key's owner reads neither
`revenium_user_id` nor `revenium_key_name` (see "Per-person limits and the subscriber
headers" below). Agentic job tags (`x-revenium-agentic-job-id`, `-name`,
`-type`, `-version`) ride along for cost/ROI correlation; the job id is required for
the others to be recorded. A malformed header value, such as a quality score of
`high` or an effort of `very high`, is left off the record with a WARNING in the
gateway log; the call is still recorded.

**LiteLLM identities.** Below those sources, the guardrail also reads what
LiteLLM itself resolved for the call:

| Revenium field | LiteLLM source | Used when |
|---|---|---|
| `subscriber.id` | The end user: the request's `user`, or the header named by LiteLLM's `user_header_name` | Nothing else named a subscriber id or email. A key with an owner keeps attributing to the owner, and the end user is never paired with the owner's email. |
| `subscriber.id` | The LiteLLM user id of the key's owner | `REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER` is on and LiteLLM has no email for the owner |
| `organizationName` | The alias of the LiteLLM organization the key belongs to | No header, team alias or `revenium_organization_name` key metadata named one |
| `productName` | The alias of the LiteLLM project the key belongs to | No `x-revenium-product-name` header or `product_name:` tag |

LiteLLM organizations and projects need a LiteLLM enterprise license; without
one these fallbacks never apply. Every record also carries `reasoningTokenCount`
from LiteLLM's normalized usage (it is already inside the output count, which is
unchanged). Of these, the deprecated callback reads only the owner's LiteLLM user id,
under the same setting. The record's `provider`
and `modelHost` follow the LiteLLM provider table above.

**Trace id.** The guardrail takes a record's trace id from `x-revenium-trace-id`.
Without that header it takes the LiteLLM session id the caller sent: the
`x-litellm-session-id` or `x-litellm-trace-id` header, or `litellm_session_id` or
`metadata.session_id` in the request body (`litellm_metadata.session_id` on
`/v1/messages`). Calls a customer groups into one LiteLLM session therefore read
as one trace in Revenium. Failing both, it uses Claude Code's
`x-claude-code-session-id`, so one Claude Code session is one trace. A call with
none of these has no trace id. The id LiteLLM generates for every request is never
used, because it would make each call a trace of its own, and neither is a session
id LiteLLM minted itself under its `missing_session_id: generate` policy. The
deprecated callback reads only `x-revenium-trace-id` and `x-claude-code-session-id`.

**Trace name.** The guardrail takes a record's trace name from
`x-revenium-trace-name`. Without that header it takes the trace name the caller
gave LiteLLM, `metadata.trace_name` in the request body (`litellm_metadata.trace_name`
on `/v1/messages`), the same field LiteLLM passes to its own logging integrations.
Failing both, it uses the gateway's `REVENIUM_TRACE_NAME`, and failing that, the
LiteLLM session id that became the trace id (see above), so a session the caller
did not title is still named. A call that sends its own `x-revenium-trace-id` is
never named after its LiteLLM session. A name over 256 characters is cut to 256. A call
with no LiteLLM session and no name has no trace name. The deprecated callback
reads only the header and `REVENIUM_TRACE_NAME`.

**Attribution from LiteLLM tags.** Six fields can also come from LiteLLM's own tags,
so a gateway caller needs no Revenium header to set them. A tag `<field>:<value>`
fills the field when its `x-revenium-*` header is absent or blank:

| Tag | Fills | Instead of |
|-----|-------|------------|
| `trace_type:<value>` | trace type | `x-revenium-trace-type` |
| `task_type:<value>` | task type | `x-revenium-task-type` |
| `agent:<value>` | agent | `x-revenium-agent` |
| `product_name:<value>` | product name | `x-revenium-product-name` |
| `environment:<value>` | environment | `x-revenium-environment` |
| `transaction_name:<value>` | transaction name | `x-revenium-transaction-name` |

The guardrail reads the tags LiteLLM has merged by the time it runs: the caller's
(body `metadata.tags` or root `tags`, or the `x-litellm-tags` header) and those of
the calling virtual key, team and project. For each field the header wins, then the
caller's tag, then a key, team or project tag, then the gateway setting such as
`REVENIUM_TRACE_TYPE`. Two different values at one level are ignored and the next
level decides; a WARNING names the field once per request. Values are validated as
the header's are. A key or team tag is a per-customer default; a request tag
describes one call:

```python
client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[...],
    extra_body={"metadata": {"tags": ["trace_type:research-brief", "agent:research-planner"]}},
)
```

A tag carries the same weight as its header. Agent, task type and product also
decide which spending caps apply, so a `product_name:`, `agent:` or `task_type:` tag
can move a call into or out of a cap filtered on that field, and a caller's request
tag overrides a key's or team's. On upgrade, a key or team that already carries tags
of this form starts setting these fields, for the record and the cap check alike;
review existing tags before upgrading if you filter caps on agent, task type or
product.

Tags reach the pre-call cap check only when the guardrail writes the record itself
(`default_on: true` with `post_call` in its mode), so a call is never checked under a
value its record lacks. The deprecated callback reads headers only.

LiteLLM records which tags the request itself sent (`caller_tags`), so a caller's tag
stays the caller's even when the key or team carries the same string. Body
`metadata.tags` on `/chat/completions` is the exception: LiteLLM leaves it out of
that record, so there a tag that is also a key or team tag counts as the key's or
team's.

Tags never set the organization, subscriber, subscription, agentic job or trace id:
those are billing identity and trace grouping, and keep coming from headers and the
virtual key.

**Organization caps and the organization header.** By default, except as described
under "Pass-through routes" above, the `x-revenium-organization-name` header (and the retired `x-revenium-organization-id`)
wins over the calling virtual key's team alias, for the budget check and the record
alike. That means anyone holding a team's key can send another organization's name
and move their spend off their own organization's cap: the call is checked against,
and recorded under, the name they sent. To make the key's team decide instead, set

```bash
export REVENIUM_LITELLM_PIN_ORGANIZATION_TO_KEY_TEAM=true
```

With it on, a call made with a key that belongs to a LiteLLM team is checked and
recorded under that team's alias whatever organization header it sends, so the team
alias is the organization: renaming the team in LiteLLM renames where its spend is
booked. A key with no team alias (none set, or blank) still takes the organization
from the header; on the guardrail, a key with neither falls back to its
`revenium_organization_name` metadata. `1`, `yes` and `on` also turn the setting on.
Unset, `false`, `0`, `no` and `off` leave it off; any other value leaves it off too,
and the proxy logs a warning at startup naming the setting. The deprecated callback
honours the same setting for its record.

**Trace fields** come from the gateway host's own settings, and a matching header wins
per call: `REVENIUM_ENVIRONMENT` (or `ENVIRONMENT`, or `DEPLOYMENT_ENV`) and
`x-revenium-environment`; `REVENIUM_REGION` (or `AWS_REGION`, `AWS_DEFAULT_REGION`,
`AZURE_REGION`, `GCP_REGION`, `GOOGLE_CLOUD_REGION`) and `x-revenium-region`;
`REVENIUM_CREDENTIAL_ALIAS` and `x-revenium-credential-alias`;
`REVENIUM_TICKET_ID` and `x-revenium-ticket-id`; `REVENIUM_TRANSACTION_NAME`, `REVENIUM_TRACE_TYPE`, `REVENIUM_TRACE_NAME`,
`REVENIUM_PARENT_TRANSACTION_ID`, `REVENIUM_RETRY_NUMBER` and `REVENIUM_SKILL_*`, with
the headers `x-revenium-transaction-name`, `-trace-type`, `-trace-name`,
`-parent-transaction-id`, `-retry-number`, `-skill-name`, `-skill-source`,
`-skill-kind`, `-skill-plugin-name`, `-skill-marketplace-name` and
`-skill-invocation-trigger`. The gateway does not fall back to the task type for the
transaction name, and sends a retry number only when the header or
`REVENIUM_RETRY_NUMBER` sets one. The credential alias names the credential only on
calls with no subscriber id or email and no virtual key alias; most virtual keys carry
their owner's email, so those calls keep the owner's own credential. A spending cap on
a credential alias therefore covers only calls with no subscriber identity, and on
those calls a caller's `x-revenium-credential-alias` wins over the host's alias, for
the cap check and the record alike. The agent's own version rides in
`x-revenium-agent-version`, per call only with no host setting, and is cut to 64
characters.

**Who made the call.** By default a proxied call is metered and budget-checked as the
owner of the virtual key it used, which is right when every person has their own key.
When several people share one key, have each client send
`x-revenium-subscriber-email` (and optionally `x-revenium-subscriber-id`) naming the
person making the call. Pass-through routes ignore both headers while spending limits
are on (see "Pass-through routes" above).
Per-person and department budgets are looked up by that email,
so without it a shared key's calls all count against its owner, and a blocked
developer keeps getting through on the owner's budget. A call that sends someone
else's email without an id carries no id at all, rather than the key's
`revenium_user_id`, so it is checked against that person's balance and not the owner's. The captured header wins over a
copy of the same key in the request's `metadata`; a blank value is ignored. Both are
taken as the caller sends them, unless you pin them to the key's owner as described
below: a shared key trusts its users to name themselves. On
a team with strict ingestion enabled, the email must belong to a registered user, or
the call's metering row is rejected instead of falling back to the key owner.

```bash
curl http://localhost:4000/v1/messages \
  -H "x-api-key: sk-shared-team-key" \
  -H "x-revenium-subscriber-email: dev@acme.com" \
  ...
```

**Per-person limits and the subscriber headers.** By default the subscriber a call
names wins over the owner of its key, for the budget check and the record alike, so
per-person and department limits apply to whoever the caller names. That suits a key
several people share. When each person has their own key, make the key's owner decide
instead:

```bash
export REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER=true
```

With it on, a call made with a key that has an owner is checked and recorded as that
owner whatever subscriber it names, in a header or in the request body (see below
for the deprecated callback on pass-through routes). The owner is
the email LiteLLM has for the key's user, with no id, or the LiteLLM user id when there
is no email; an id the owner sends beside their own email is dropped. The credential
name is the key's alias in LiteLLM. A key with no owner still takes the subscriber from
the call, except as described under "Pass-through routes" above. The setting takes the same values as the
organization pin above; an unrecognised value leaves it off and logs a warning at
startup, and the guardrail also warns at startup when limits are enforced and the
setting was never set. Set it to `false` to keep the default without that warning. The
deprecated callback honours the same setting for its record, and so does client mode for
the records it writes for a gateway, such as embeddings and streamed `/v1/completions`.
When a second guardrail also records an embedding, client mode's record of it carries no
subscriber, so the embedding counts once for the owner.

Before you turn it on:

- **Shared keys.** A key several people share stops accepting names if it has an owner:
  all its calls count as the owner. Reissue it as a LiteLLM
  [service account key](https://docs.litellm.ai/docs/proxy/service_accounts), which has
  no owner. LiteLLM's master key counts as having no owner too.
- **Owners need an email.** Departments are looked up by email, so an owner without one
  has no department limit (the gateway logs a warning the first time it sees one while
  limits are enforced), and LiteLLM's `user_header_mappings` with the
  `internal_user` role replaces the user id with a request header's value. With strict
  ingestion enabled, the owner's email must belong to a registered user, or the call's
  metering row is rejected. For an owner without an email, on a key without an alias,
  the LiteLLM user id must then be the external id of a registered credential.
- **`revenium_user_id` and `revenium_key_name`** in a key's metadata are no longer read
  for a key with an owner. A balance held under that user id starts again under the
  owner's email, and a limit filtered on that key name stops applying.
- **LiteLLM's records decide.** Keep the rights to create service account keys or keys
  for other members, and to change a user's email, with the administrators you trust to
  set who a key counts as. LiteLLM's admin-viewer and organization-admin roles include
  changing their own email.
- **Pass-through routes.** A gateway on the deprecated callback, or on the guardrail with
  spending limits off, needs LiteLLM 1.97.0 or later for the setting to hold on
  pass-through routes such as `/anthropic/v1/messages`. LiteLLM runs no guardrail on
  some other pass-through calls, such as a `/vllm` call to a model in the gateway's own
  list, so no limit is checked there.
- **Claude Code's own reporting.** When Claude Code also reports its usage to Revenium and
  the shared call id described below is on, the two copies of a call become one record,
  and the copy stored first decides the person on it.

The setting covers the person only. Agent, task type, product, job type and organization
still come from the call, and limits filtered on them follow it; a job type can also come
from the key's metadata, and the organization has its own pin above. A limit filtered on
a key's name follows its LiteLLM alias, which the key's owner can edit.

##### Counting a Claude Code call once (shared call id)

If you run Claude Code through your proxy **and** point Claude Code's own usage
reporting at Revenium, every call is recorded twice: Claude Code files it under an
identifier of its own making, the proxy files it under another, and the two can
never match. `ReveniumGuardrail` makes them match, and does so by default.

The guardrail mints one identifier per proxied `/v1/messages` request, returns it to
the client as the `request-id` and `x-revenium-transaction-id` response headers, and
reports the same value as the call's transaction id. Claude Code copies `request-id`
onto its own record, Revenium's duplicate check sees two records with one identifier,
and one call becomes one record.

**It is on by default.** To opt out, with no `request-id` header added (each
`/v1/messages` record then carries a per-request id the proxy assigns, never
Anthropic's `msg_` id):

```bash
export REVENIUM_LITELLM_SHARED_CALL_ID=false
```

Blank or unset means on; `true`, `1`, `yes`, `on` mean on; any other value turns it off and the guardrail logs that at startup.

New calls go straight back to two records when you do; records already merged stay
merged. Four things have to be true for it to work:

* **LiteLLM 1.94.0 or newer.** That is the floor of the `litellm-proxy` extra, which
  is what installs the guardrail. On an older LiteLLM the guardrail logs one warning
  at startup and behaves exactly as it does when opted out: no header is added,
  the provider's response id is reported, and you get two records rather than none.
* **`mode` includes `pre_call`.** The identifier is minted in the pre-call hook, and
  LiteLLM runs that hook only when the configured mode asks for it. A
  `mode: ["post_call"]` proxy mints nothing, and the guardrail says so at startup
  with one warning naming this variable. Add `pre_call` to the mode, or set the
  variable to `false` if the proxy only meters.
* **The Anthropic messages route.** Other routes are untouched, so the provider's own
  `request-id` on the pass-through route is never overwritten.
* **Both sides report to the same Revenium team.** The duplicate check is
  team-scoped.

**Point Claude Code at the proxy root, not at `/anthropic`.** Set `ANTHROPIC_BASE_URL`
to the proxy's own base URL so Claude Code calls `<proxy>/v1/messages`:

```bash
export ANTHROPIC_BASE_URL=https://proxy.example.com
```

LiteLLM also offers an Anthropic pass-through at `<proxy>/anthropic/v1/messages`, and
its own API reference recommends that route over `/v1/messages`. The guardrail records
those calls too, under the provider's own `request-id`, but its limit check does not see
their headers; "Pass-through routes" above lists what differs. The counter described
below does not cover that route.

Only the guardrail mints. A proxy still on the deprecated callback alone gets no
identifier and keeps reporting two records, which is one more reason to migrate.

One caution for a proxy running **both** the guardrail and the deprecated callback
without `default_on: true`. That configuration meters every call twice already, and
this flag hides the symptom rather than fixing it: both rows now carry the same
identifier and Revenium's duplicate check keeps one. The configuration is still
wrong. Delete the `litellm_settings.callbacks` entry.

Also do not register `ReveniumGuardrail` in `litellm_settings.callbacks` as well as
in the `guardrails` block. LiteLLM keys registered callbacks on the class name plus
its simple attributes, and the two instances differ, so both are registered and every
logging hook runs twice.

Run one Revenium guardrail per proxy. Each one records the requests it runs on, so a
second one, such as a `default_on: false` guardrail beside a `default_on: true` one,
records a request that names it a second time. Its failure hook also takes the first
guardrail's `pre_call` stamp as its own, so every failed request is recorded twice,
named or not.

If the flag is on and an Anthropic messages call is metered with no identifier on it,
the guardrail counts it and logs a warning at most once a minute with the running
total, so a mint that quietly stopped shows up in the proxy log rather than as a
return of double counting. Your other routes never carry an identifier and are never
counted or warned about, so a proxy that also serves chat completions or embeddings
stays quiet.

##### Restarts and shutdown

A proxy stopped by SIGTERM (a rolling restart, a scale-down) loses the usage
records the SDK still holds for its last calls unless you serve it as shown here.
uvicorn, which the `litellm` command starts, ends the process by re-raising SIGTERM
once its own graceful shutdown is over, before the SDK's exit flush can run (see
[Shutdown](#shutdown)), and LiteLLM calls no shutdown method on a guardrail or
callback (checked on LiteLLM 1.94.0, 1.105.7 and 1.109.1), so the `guardrails`
block cannot add one.

Serve the proxy with uvicorn, through the SDK's wrapper of LiteLLM's app, instead of
the `litellm` command:

```bash
CONFIG_FILE_PATH=config.yaml uvicorn revenium_middleware.litellm.proxy.asgi:app --host 0.0.0.0 --port 4000
```

It is LiteLLM's own app with one addition: once LiteLLM has finished its shutdown,
spend-log flush included, the SDK sends the records it still holds, queued or held
back while Revenium was not answering, before uvicorn ends the process. Requests
pass through untouched. The flush takes at most `REVENIUM_SHUTDOWN_TIMEOUT_SECONDS`
(5 seconds by default), so a Revenium that is slow or down delays the stop by that
much at most; records still unsent then are dropped and counted in one warning, as
at any other exit. An `on_metering_error` callback still running when that time is up
does not hold the stop either: the proxy stops without waiting for it and logs a
warning that says so. Leave room for it in the time your platform gives the proxy to
stop (Kubernetes `terminationGracePeriodSeconds`, 30 seconds by default), on top of
LiteLLM's own wait for in-flight requests. The flush ends metering in that process,
and each uvicorn worker process flushes its own records.

What the `litellm` command did before it started uvicorn is then yours to do. Its
options become uvicorn options or environment variables (`--num_workers` is
uvicorn's `--workers`), and a proxy with a database needs its schema set up first:
`litellm --config config.yaml --skip_server_startup` does that and exits, on
LiteLLM releases that have that option. An ASGI app you build around LiteLLM's
yourself gets the same flush from `DrainMeteringOnShutdown(app)` in
`revenium_middleware.litellm.proxy.shutdown`.

##### Migrating from the callback

`revenium_middleware.litellm.proxy.middleware.MiddlewareHandler` — the
`litellm_settings.callbacks` entry `proxy_handler_instance` — is **deprecated**. It
meters but never enforces a budget. It keeps working in this release and emits a
`DeprecationWarning` (and a log line) when the proxy builds it.

While the callback is listed, client mode leaves each proxied completion to it, so the
call is recorded once, with the subscriber, organization and product from the
`x-revenium-*` headers. Proxied embeddings are recorded by client mode, as the callback
has never metered them, and take the same subscriber, organization, product, trace id,
task type, agent, subscription id, transaction name and agentic job from those headers that a
chat call does. With `REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER` on, the owner of the
key replaces the subscriber headers on both. Two differences: an embedding sent with `x-revenium-task-type` and no
`x-revenium-transaction-name` is named after its task type, and a callback chat row is not;
and a blank value in one of these headers counts as absent on the embedding, while the
callback's chat row keeps it as sent, so a blank `x-revenium-trace-id` beside
`x-claude-code-session-id` gives the embedding the session id and the chat row the blank.

If your gateway has pass-through traffic, read "Pass-through routes" above first: with
spending limits on, the guardrail ignores the subscriber and organization headers of
those calls.

To migrate, delete the callbacks entry and add the `guardrails` block above:

```diff
 litellm_settings:
-  callbacks: ["revenium_middleware.litellm.proxy.middleware.proxy_handler_instance"]
+
+guardrails:
+  - guardrail_name: "revenium"
+    litellm_params:
+      guardrail: revenium_middleware.litellm.proxy.guardrail.ReveniumGuardrail
+      mode: ["pre_call", "post_call"]
+      default_on: true
```

Nothing else changes: the same headers, the same metered fields. Metered rows
record `middleware_source: "GUARDRAIL"` instead of `"PROXY"`.

Leaving both enabled would meter every call twice. As a safety net for a proxy
mid-migration, when the guardrail is configured to run on every request
(`default_on: true` with `post_call` among its modes) it claims metering ownership
and the deprecated callback stops submitting rows, logging once to say so. That net
does **not** apply to a guardrail without `default_on`, without `post_call`, or
configured with a per-tag `Mode` (which selects hooks per request): such a guardrail
may not run on a given request, and suppressing the callback could drop metering
entirely. A per-tag configuration logs, at info level, that it is not claiming
ownership. Delete the callbacks entry rather than relying on the net.

##### Client API and guardrails

`CustomGuardrail`'s lifecycle hooks cannot be hosted by LiteLLM's client API.
Verified against **litellm 1.100.1**: `async_pre_call_hook`,
`async_post_call_success_hook` and `async_post_call_failure_hook` are dispatched
only from `litellm/proxy/utils.py` (`ProxyLogging`) and
`litellm/proxy/common_request_processing.py`. The client path
(`litellm_core_utils/litellm_logging.py`) dispatches only the `CustomLogger`
logging events, so a `CustomGuardrail` added to `litellm.callbacks` without the
proxy running would be a logger with no pre-call hook and no ability to block a
call — the enforcement half would silently not exist.

So the client integration keeps its own path, unchanged: use
`revenium_middleware.litellm.client` as documented above. The LiteLLM client
wrapper runs the same pre-call circuit breaker with the caller's `usage_metadata`
(and any `@revenium_metadata` identity) and raises `BudgetExceededError` before
LiteLLM is called, so LiteLLM's retries never send a blocked call. That check runs
only outside the proxy: requests the proxy serves are enforced by this guardrail.
Both the guardrail and the client wrapper
already share their metering plumbing (`revenium_middleware._core`: field
extraction, cache-token extraction and `submit_ai_event`), so the guardrail adds no
second copy of it.

#### LiteLLM Decorators

LiteLLM provides additional tracking decorators beyond the standard `@revenium_metadata` and `@revenium_meter`:

| Decorator | Purpose |
|-----------|---------|
| `@track_agent()` | Identify the AI agent |
| `@track_task()` | Classify the type of work |
| `@track_trace()` | Set trace ID for distributed tracing |
| `@track_organization()` | Track multi-tenant organizations |
| `@track_subscription()` | Track subscription-based billing |
| `@track_product()` | Track product-specific usage |
| `@track_subscriber()` | Identify end users |
| `@track_quality()` | Track response quality scores |
| `@track_job()` | Inject agentic job fields for cost/ROI correlation, e.g. `@track_job(job_id="loan-app-12345", type="loan_processing")` |

The tracking decorators above support static values, extraction from function arguments (`name_from_arg`), or extraction from object attributes (`name_from_attr`); `@track_job` supports static values and argument extraction (`job_id_from_arg`, `type_from_arg`) but has no attribute variant.

#### CrewAI Integration

```bash
pip install "revenium-python-sdk[openai]" crewai
```

Pre-built wrapper for tracking CrewAI agent executions. Use the extra for your agents' models: `[openai]`, `[anthropic]`, `[google-genai]`, or `[litellm]` for models CrewAI sends through LiteLLM. CrewAI 1.x supports Python 3.10 to 3.13.

**Import the middleware for your agents' models before you build the crew.** CrewAI 1.x calls OpenAI, Anthropic and Gemini through their own SDKs, not through LiteLLM, so those calls are recorded by the matching Revenium middleware:

```python
import revenium_middleware.openai            # OpenAI models, e.g. LLM(model="gpt-4o-mini")
import revenium_middleware.anthropic         # Anthropic models, e.g. LLM(model="anthropic/claude-3-5-haiku-latest")
import revenium_middleware.google.google_ai  # Gemini models, e.g. LLM(model="gemini/gemini-2.5-flash")
import revenium_middleware.litellm.client.middleware  # LLM(..., is_litellm=True) and models CrewAI routes to LiteLLM
```

Each model call the crew makes during `kickoff()` or `kickoff_async()`, including a crew built with `stream=True` as you iterate it, is recorded once and carries the wrapper's organization, subscription, product, trace and agentic job fields. Importing more than one of these is safe: a call is still recorded once. When an agent's model has no matching middleware imported, the wrapper logs one warning naming the import to add.

What the wrapper does not cover:
- CrewAI's native Azure (`azure-ai-inference`), Bedrock (boto3 Converse) and Snowflake providers are not metered. Build those LLMs with `LLM(model=..., is_litellm=True)` and import the LiteLLM middleware.
- Only `kickoff()` and `kickoff_async()` are attributed. Calls started through the underlying crew's `akickoff()` or `kickoff_for_each*()` are not.

**Job outcome tracking:** pass the `agentic_job_*` kwargs to tie every LLM call in the crew to one agentic job, then report (or later amend) the job's business outcome. Requires a write-scope key (`rev_sk_`) — see [Agentic Outcomes](#agentic-outcomes-outcome-based-metering).

```python
from revenium_middleware.litellm.client.integrations.crewai import ReveniumCrewWrapper

crew = ReveniumCrewWrapper(
    agents=[support_agent],
    tasks=[triage_task],
    organization_name="AcmeCorp",
    subscription_id="82764738",
    product_name="Platinum",
    agentic_job_id="support-ticket-456",
    agentic_job_name="Support Ticket Triage",
    agentic_job_type="customer_support",
    agentic_job_version="2.0",
)
result = crew.kickoff()

crew.report_job_outcome(
    execution_status="SUCCESS",
    outcome_type="DEFLECTED",
    outcome_value=25.0,
)

# Later, if the business result changes:
# crew.amend_job_outcome(reason="Ticket reopened and escalated to a human agent",
#                        outcome_type="ESCALATED", outcome_value=0.0)
```

**LiteLLM environment variables:**
- `LITELLM_PROXY_URL` - Your LiteLLM proxy URL
- `LITELLM_API_KEY` - Your LiteLLM proxy API key

**Examples:** `examples/litellm/` - `getting_started.py`, `litellm_proxy_example.py`, `crewai_decorator_example.py`

---

### Perplexity

Supports both the OpenAI SDK (with Perplexity base URL) and the native Perplexity SDK, with streaming support.

An OpenAI client counts as calling Perplexity when its `base_url` host is `perplexity.ai` or one of its subdomains. A gateway URL that names Perplexity only in its path or in another host name is recorded under `OPENAI` by the OpenAI integration when `revenium_middleware.openai` is imported; with only `revenium_middleware.perplexity` imported, this integration still records it under `PERPLEXITY`. Either way Revenium metadata is kept off its requests.

#### Using OpenAI SDK

```python
from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
import revenium_middleware.perplexity  # Auto-patches OpenAI

client = OpenAI(
    api_key=os.getenv("PERPLEXITY_API_KEY"),
    base_url="https://api.perplexity.ai"
)

response = client.chat.completions.create(
    model="sonar",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    usage_metadata={"organizationName": "AcmeCorp"}
)
```

#### Using Native Perplexity SDK

```python
from perplexity import Perplexity
import revenium_middleware.perplexity  # Auto-patches Perplexity

client = Perplexity(api_key=os.getenv("PERPLEXITY_API_KEY"))

response = client.chat.completions.create(
    model="sonar",
    messages=[{"role": "user", "content": "Hello!"}],
    usage_metadata={"organizationName": "AcmeCorp"}
)
```

Both approaches work identically - the middleware automatically detects which SDK you're using. Both clients accept Revenium metadata as `usage_metadata=` or as `extra_body={"usage_metadata": ...}`, and the middleware removes it before the request reaches Perplexity. The one exception is the OpenAI client's `responses.stream()` helper, sync or async: it takes `usage_metadata=` only when `revenium_middleware.openai` is imported, and otherwise raises `TypeError` before any request is sent. With only `revenium_middleware.perplexity` imported, pass `extra_body={"usage_metadata": ...}` to that helper instead. With only `revenium_middleware.openai` imported, the native client takes `extra_body={"usage_metadata": ...}` only, and its calls are not metered: the metadata is removed and not used. Search, embeddings, contextualized embeddings, async chat and browser session calls on the native client are not metered or capped (see [Calls the SDK does not meter](#calls-the-sdk-does-not-meter)); metadata passed to them is removed and not used. An OpenAI-client embeddings call to Perplexity is recorded only when `revenium_middleware.openai` is imported.

With `revenium_middleware.perplexity` or `revenium_middleware.openai` imported, the middleware removes Revenium metadata from every request a Perplexity client sends, including calls it does not meter, such as `beta.responses.create`, `responses.compact`, `responses.input_tokens.count` and raw `client.post(...)` calls. At this last step before a request is sent, if the SDK cannot read or copy the request, or cannot tell where it is going, the request goes out as you made it and a debug line is logged. A failure inside the SDK's own check of whether a call made through an OpenAI client goes to Perplexity is caught: the call is then handled as one that does not go to Perplexity, and a debug line is logged. The same holds wherever the SDK reads an OpenAI client's base URL, including the provider label a spending cap judges and the provider a metered call is recorded under: a base URL that cannot be read names no provider, so such a call is checked and recorded as an OpenAI call, or as an Azure call when the client class is an Azure client. Two rules apply to an OpenAI client's base URL. The first decides how a call is metered: it is recorded as Perplexity's (`PERPLEXITY`, at the cost Perplexity reports) when the host is `perplexity.ai` or one of its subdomains. A base URL that names Perplexity anywhere else, such as a gateway path (`https://llm-gw.example.com/perplexity/v1`), is recorded as an OpenAI call (`OPENAI`, token-priced) when `revenium_middleware.openai` is imported, and as Perplexity's when only `revenium_middleware.perplexity` is, since nothing else would meter it. The second decides only where Revenium metadata is removed: from every request a client whose base URL contains "perplexity" anywhere, host or path, sends, after the integration that meters the call has read it from `usage_metadata=` or `extra_body`. A proxy whose URL does not contain "perplexity" is treated as any OpenAI-compatible server, so metadata in `extra_body` is sent on to it. Behind such a proxy, import `revenium_middleware.openai` and pass the metadata as the `usage_metadata=` keyword, which is removed before the request is sent. A proxy URL that contains "perplexity" also keeps the metadata off the request, but it keeps Perplexity's label and reported cost only when its host is `perplexity.ai`. Through LiteLLM, route the call with the `perplexity/` prefix (or `custom_llm_provider="perplexity"`) to keep Perplexity's label and reported cost behind a gateway.

A native Perplexity SDK `chat.completions.create` call that Perplexity refuses (a 400, 429 or 500, for example), streamed or not, sends one record with stop reason `ERROR`, zero tokens and the error's class and HTTP status as its error reason. The HTTP status is also sent as the record's error code; a call that got no HTTP error answer has none. Your code still gets Perplexity's own exception. A native stream that breaks off after it started, and calls a spending cap refuses, send no error record.

**Streaming:**

```python
stream = client.chat.completions.create(
    model="sonar-pro",
    messages=[{"role": "user", "content": "Write a poem"}],
    stream=True,
    usage_metadata={"task_type": "creative_writing"}
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

**Through LangChain:** `ChatPerplexity` keeps only token counts from Perplexity's answer, so the charge Perplexity reports (`usage.cost`, which includes its flat per-request fee) would never reach a LangChain record. When `perplexityai` is installed, importing `revenium_middleware.openai.langchain` therefore adds a read-only hook to the Perplexity SDK's `chat.completions.create` and `responses.create` (sync, async and streamed). Inside a LangChain run it hands the reported cost to the Revenium callback's record; it sends no record of its own, checks no spending cap, and leaves calls made outside a LangChain run untouched. Importing `revenium_middleware.perplexity` as well still works as above: its own record carries the cost for chat calls, and calls with a built-in tool (which go to the Responses API) are recorded by the callback.

**Examples:** `examples/perplexity/` - `getting_started.py`, `basic.py`, `streaming.py`, `example_decorator.py`

---

### fal.ai

Supports image, video, and audio generation through fal.ai with automatic media type detection. Language model endpoints (`fal-ai/any-llm`, the OpenRouter router `openrouter/router`) are recorded as chat completions with the tokens fal reports.

```python
import revenium_middleware.fal  # Auto-activates
import fal_client

result = fal_client.subscribe(
    "fal-ai/flux/dev",
    arguments={
        "prompt": "A beautiful sunset over mountains",
        "image_size": "landscape_16_9"
    },
    usage_metadata={
        "organizationName": "AcmeCorp",
        "task_type": "image-generation"
    }
)

for image in result.get("images", []):
    print(f"Image URL: {image['url']}")
```

**Supported methods:** `run`, `subscribe`, `stream` and the queue flow (`submit`, then `status` and `result` or the handle's `get()`), on the module-level functions (`fal_client.run`, `fal_client.run_async`, and so on) and on clients you construct yourself (`fal_client.SyncClient(key=...)`, `fal_client.AsyncClient(key=...)`). Pass `usage_metadata` to `run`, `subscribe`, `stream`, `submit`, `result` or the handle's `get()`.

**Queued jobs** are metered once, when the result is fetched: `submit` and `status` send nothing, fetching the same result again sends nothing more, and a job whose result is never fetched is not metered. A stream is metered from its last event once you have read it to the end.

**Jobs fetched in another process:** the tags given to `submit` stay in the process that submitted the job, because fal has no field that carries them with it. When another process fetches the result (another worker, a webhook handler, the same service after a restart), pass the tags there: `fal_client.result(application, request_id, usage_metadata={...})` or `handle.get(usage_metadata={...})`. Without them the job is recorded with no organization, product, subscriber, trace or agent, and the SDK logs a warning naming the request id. In the process that submitted the job, the tags given at submit win, and tags given at fetch fill only the fields the submit left unset.

Every record of a queued job is sent under `fal-<request id>`, as both its transaction id and its Idempotency-Key, so fetching the same job again in another process does not bill it twice: Revenium refuses the repeat. A repeat after the first record is stored is sent once, logged as one warning naming the request id, and counted as one metering error; a repeat built while Revenium is unreachable is held for replay and dropped quietly when the replay is refused (counted, logged at DEBUG, no request id). Revenium keeps the first record it receives for a transaction id, so this holds however long after the first fetch the repeat comes, and a later fetch without tags never replaces a tagged record.

**Media type detection:** The middleware automatically detects the type of media being generated (image, video, audio) based on the application name for accurate cost tracking.

**Environment variables:**
- `FAL_KEY` - Your fal.ai API key

---

### LangChain

Callback handler that automatically tracks LLM calls, chains, tools, and agent actions.

```bash
pip install "revenium-python-sdk[langchain]"
```

Wrap any LangChain chat model or LLM with `wrap()`; the Revenium callback handler is attached for you:

```python
from langchain_openai import ChatOpenAI
from revenium_middleware.openai.langchain import wrap

llm = wrap(
    ChatOpenAI(model="gpt-4o-mini"),
    usage_metadata={
        "trace_id": "session-123",
        "agent": "support_agent",
    },
)
response = llm.invoke("Hello!")
```

**With chains:**

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"topic": "programming"})
```

**With agents:**

```python
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"Sunny, 72F in {city}"

agent = create_react_agent(llm, [get_weather])
result = agent.invoke({"messages": [HumanMessage(content="Weather in NYC?")]})
```

**Async support:** the handler is async-native — wrap once and use `ainvoke`/`astream` directly:

```python
llm = wrap(ChatOpenAI(model="gpt-4o-mini"))
response = await llm.ainvoke("Hello!")
```

Async calls on a text model (`ainvoke`, `agenerate`) carry the agent, subscriber and trace you gave the handler, and spending caps set per agent or per subscriber apply to them, as they do for `invoke`.

**Supported providers:** OpenAI, Anthropic, Google, AWS Bedrock, Azure OpenAI, Cohere, HuggingFace, Mistral, Ollama. Provider is auto-detected from LangChain class name or model name prefix.

**LiteLLM:** a `ChatLiteLLM` call the callback records is labelled as the LiteLLM client wrap labels it: under the provider LiteLLM routes its model to (see the LiteLLM provider table), with that provider as `model_host` and `model_source` `LITELLM`, so `ChatLiteLLM(model="claude-haiku-4-5")` is recorded and cap-checked as `ANTHROPIC`. An OpenAI-compatible route whose `api_base` host is `perplexity.ai` or a subdomain, such as `ChatLiteLLM(model="openai/sonar", api_base="https://api.perplexity.ai")`, is `PERPLEXITY` on `model_host` `perplexity`, as in client mode. A model LiteLLM names no provider for stays `LITELLM`.

**Perplexity cost:** a `ChatPerplexity` record carries the cost Perplexity reported, per-request fee included, for chat calls and for calls with a built-in tool such as web search. Importing this module installs a read-only hook on the Perplexity SDK for this (see [Perplexity](#perplexity)); the hook sends nothing itself.

**Text-completion models:** streamed calls from `langchain_openai.OpenAI` and `AzureOpenAI` (`stream`, `astream`, and `invoke` or `ainvoke` with `streaming=True`) are recorded with the provider's token counts. Importing this module installs a read-only hook on the OpenAI SDK's legacy `completions.create` that asks the endpoint for its usage chunk during a LangChain stream and keeps that chunk out of your stream, except that a server whose usage chunk also carries an empty choice, such as the LiteLLM proxy, passes it through as one extra empty text chunk. The hook sends nothing itself, and a direct `completions.create` call outside LangChain is untouched and still not metered. A server that ignores the request gets a record with zero tokens and a warning. These streamed calls still send no record: a stream you stop reading early, Azure OpenAI api-versions before `2024-09-01-preview`, which reject the usage request, so it is not sent there, a stream whose `stream_options` you set to `None` yourself (for example through `model_kwargs`), which is sent as written, and every such stream while `REVENIUM_OPENAI_OMIT_STREAM_OPTIONS=true`, which stops the hook from asking.

**Azure text-completion model:** an `AzureOpenAI` text-completion call is recorded under the model Azure says served it, for `invoke`, `ainvoke`, `stream`, `astream`, `invoke` with `streaming=True` and a batched `generate` or `agenerate` (however many requests `batch_size` splits it into), because your deployment decides the model whatever name LangChain was built with. When Azure names no model, the record carries the model you set, else your deployment name. The name is mapped as for a direct `AzureOpenAI` call (see [Azure OpenAI](#azure-openai)), so `gpt-35-turbo-instruct-0914` is recorded as `gpt-3.5-turbo-instruct`. A name the mapping does not recognise, such as a custom deployment name or a Foundry deployment serving a non-OpenAI model (for example Claude) under provider Azure, is sent as it is and logged once as a warning, and may have no price in Revenium, so it can show zero or unknown cost. If you set `model="gpt-3.5-turbo-instruct"` yourself on Azure and Azure's answer names no model, the record carries your deployment name, mapped to Revenium's standard name where it is recognised, because LangChain sends that same name when no model is set. The fix does not reach Azure api-versions before `2024-09-01-preview`, because those streams still send no record. `langchain_openai.OpenAI` text calls keep the model they were built with.

**Claude advisor and compaction passes:** a `ChatAnthropic` call metered by the callback alone sends one record per advisor or compaction pass when LangChain does not stream the call. Whenever LangChain streams it, only the main call is recorded, because LangChain keeps no per-pass usage on a streamed result: `stream`, `astream`, `streaming=True`, a `stream=True` call keyword, `astream_events`, or a LangGraph run streamed in `messages` mode, even when your code calls `invoke`. To record the passes for those calls too, also `import revenium_middleware.anthropic`, which covers every form.

**Streams and jobs:** a LangChain stream is recorded under the job, the idempotency key, the `metering_key()` key and the `@revenium_metadata` fields that were active when it was created, whenever it is read. This covers `stream`, `astream` and `astream_events` on a model, a chain, a LangGraph graph or your own `Runnable`, so a stream returned unread from its blocks, for example as `StreamingResponse(chain.stream(...))`, stays in its job. Every model call a chain or agent makes while its stream is read is recorded under the same job, whichever Revenium integration meters it. Importing `revenium_middleware` installs a wrap on these methods of every LangChain `Runnable` class, including classes created later, once your code imports LangChain, that runs each stream in a copy of the context it was created in; it does not import LangChain and sends nothing itself.

**Attaching to an existing LLM:** use `attach_to()` to add tracking in-place, with any of the standard metadata fields (see [Metadata Fields](#metadata-fields)):

```python
from revenium_middleware.openai.langchain import attach_to

attach_to(llm, usage_metadata={
    "organizationName": "my_org",
    "productName": "my_product",
})
```

Calling `attach_to()` again on the same model replaces its Revenium handler rather than adding a second one. Attach once at startup with the fields every call shares. Do not call `attach_to()` per request on a model your requests share: overlapping requests would all be recorded under whichever person was attached last. To name the person per request, use one of these:

```python
from revenium_middleware import revenium_metadata
from revenium_middleware.openai.langchain import UnifiedReveniumCallbackHandler

# (a) Model attached once at startup; name the person inside the request handler.
def handle_request(user, question):
    @revenium_metadata(subscriber={"id": user.id, "email": user.email})
    def answer():
        return llm.invoke(question)
    return answer()

# (b) A model with no attach_to(); pass a handler with the call.
def handle_request(user, question):
    handler = UnifiedReveniumCallbackHandler(usage_metadata={"subscriber": {"id": user.id}})
    return bare_llm.invoke(question, config={"callbacks": [handler]})
```

With pattern (a), consume a stream inside the decorated function, or open the decorator around the iteration: a stream returned unconsumed (for example in a FastAPI `StreamingResponse`) is recorded without the decorator's fields.

Where the handler attached with `attach_to()` and `@revenium_metadata` both name a field (for example `subscriber`), the attached handler's value is used, on every model.

Combining a startup `attach_to()` with a per-call handler on the same model records each call once, with the attached handler's fields; the per-call handler's fields are used only when the attached handler has none.

**Embeddings models:** LangChain embeddings models run no callbacks, so `wrap()` and `attach_to()` return the model unchanged, attach nothing and log one warning per model class. Wrapping a chain or other runnable that has no callbacks field also attaches nothing and logs a warning; wrap the model inside it instead. `OpenAIEmbeddings` and `AzureOpenAIEmbeddings` calls are still recorded by the OpenAI middleware, without the `usage_metadata` given to `wrap()`; tag them with `@revenium_metadata` on the function that makes the call:

```python
from revenium_middleware import revenium_metadata
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

@revenium_metadata(organization_name="AcmeCorp", agent="support_agent", trace_id="session-123")
def embed(texts):
    return embeddings.embed_documents(texts)
```

Embeddings from vendors other than OpenAI, Azure OpenAI and Ollama through LangChain, such as `MistralAIEmbeddings`, are not metered (see [Calls the SDK does not meter](#calls-the-sdk-does-not-meter)).

**OpenAI Decisions, model router and auto mode:** a request made through langchain-openai's `OpenAIDecisions`, including the one `OpenAIModelRouterMiddleware` and `OpenAIAutoModeMiddleware` make on every agent run, is recorded with its input and output tokens when the handler reaches that run: pass it in the run's `config={"callbacks": [handler]}` (for example `agent.invoke(inputs, config={"callbacks": [handler]})`), or give the middleware a configured `OpenAIDecisions(...).with_config(callbacks=[handler])`. A handler attached to the chat model with `attach_to()` or `wrap()` does not see these requests. Decisions requests are not checked against spending caps, and a direct `client.decisions.create` call on the OpenAI client is not metered. With prompt capture on, these requests also store their prompt and answers (see [Prompt Capture](#prompt-capture)).

Credentials come from the standard environment variables (`REVENIUM_METERING_API_KEY`, `REVENIUM_METERING_BASE_URL`) or `revenium_middleware.initialize_metering(api_key=..., base_url=...)`. `revenium_middleware.configure()` sets the key for tool events only, so it does not meter LangChain calls.

---

### Griptape

Metered prompt and embedding drivers for [Griptape](https://github.com/griptape-ai/griptape) applications. Requires Python 3.10+.

> **Griptape through a LiteLLM gateway:** streamed and unstreamed calls are recorded only when the gateway runs Revenium's `ReveniumGuardrail` plugin, a one-time setup step in the gateway's config file (see [Proxy Mode](#proxy-mode)), not an SDK version. Without it, nothing is recorded for Griptape gateway calls. Streamed gateway calls used to be recorded twice, once untagged by the agent's own process; that second record is gone, and calls made before the upgrade are not corrected.

```bash
pip install "revenium-python-sdk[griptape,openai]"     # OpenAI
pip install "revenium-python-sdk[griptape,anthropic]"  # Anthropic
pip install "revenium-python-sdk[griptape,ollama]"     # Ollama
pip install "revenium-python-sdk[griptape,litellm,litellm-proxy]"  # 100+ providers via LiteLLM
```

`ReveniumDriver` auto-detects the provider from the model name (`gpt-*` → OpenAI, `claude-*` → Anthropic, `llama`/`mistral`/... → Ollama, anything else → LiteLLM) and wraps the matching Griptape prompt driver with Revenium metering:

```python
import os
from griptape.structures import Agent
from revenium_middleware import BudgetExceededError
from revenium_middleware.griptape import ReveniumDriver, enable_budget_errors

os.environ["REVENIUM_METERING_API_KEY"] = "your_revenium_key"
enable_budget_errors()  # once at startup, so a spending-cap refusal reaches your except block

agent = Agent(prompt_driver=ReveniumDriver(
    model="gpt-4o-mini",
    usage_metadata={"task_type": "demo"},
))
try:
    agent.run("Hello!")
except BudgetExceededError as e:
    print(f"Spending cap reached: {e.message}")
```

Force a provider with `force_provider="litellm"`, or wrap an existing driver with `ReveniumDriver(base_driver=...)`.

A wrapped OpenAI, Azure OpenAI, Claude or Ollama driver keeps every setting you gave it, including your own client, address, key, streaming and retry settings. A setting the Revenium driver cannot carry, such as an extra field on your own driver subclass, is named in a warning instead of being dropped silently.

A wrapped Azure OpenAI embedding driver calls your own Azure endpoint with your Azure key, and its usage records show the provider as Azure instead of OpenAI, so a dashboard grouped by provider moves these calls. A wrapped embedding driver built with your own `client` sends through that client even when `OPENAI_API_KEY` is set; before, it ignored the client and sent to api.openai.com with that key. A tokenizer you gave your embedding driver is kept, so long text is split by your limit and the number of embedding calls and records can change.

To route Griptape through a LiteLLM gateway, pass `proxy_url=` (and `proxy_api_key=`) to `ReveniumDriver`, either as a base address or ending in `/chat/completions`. On that route Griptape tools are not sent, and only the gateway records usage, streamed or not, when it runs `ReveniumGuardrail`; the agent's own process sends no record. `try_stream` yields Griptape `DeltaMessage` objects (read `.content.text`), so `run()` and `Agent.run()` with `stream=True` return the reply. The `LITELLM_PROXY_URL` environment variable alone does not change which provider a Griptape model uses, so `ReveniumDriver(model="gpt-4o-mini")` still calls OpenAI and records usage. Models that already route through LiteLLM (`force_provider="litellm"`, `gemini-*` and provider-qualified ids) still follow `LITELLM_PROXY_URL` through the LiteLLM driver's own setting. The proxy arguments are ignored, with a warning, when you wrap an existing driver.

**Spending caps:** Griptape turns any error inside a task into an error result, so without `enable_budget_errors()` an agent stopped by a cap returns the refusal text as its answer. With it, `agent.run(...)`, `Pipeline.run()` and `Workflow.run()` raise `BudgetExceededError`, in any thread. `run_stream` never raises: call `raise_if_budget_exceeded(agent)` after the stream ends, or after any run when you do not use the setup line. A refused call is never sent to the provider and is not retried. Nothing is installed on import: `enable_budget_errors()` sets Griptape's global observability driver, wrapping one you already set with `Observability.set_global_driver(...)` so it still sees every call, and `disable_budget_errors()` turns it off. If you use a `with Observability(...)` or `with GriptapeCloudStructure(observe=True)` block, call `enable_budget_errors()` inside each block, after it opens: leaving the block turns it off, and calling it before the block makes Griptape refuse the block. Pass your driver as `delegate=` only if you have already entered it or it has no enter or exit work.

Not covered: on the LiteLLM gateway route (`proxy_url=`) the gateway answers a cap with HTTP 429, which reaches you as `requests.HTTPError`, not `BudgetExceededError`. A refusal inside a tool (for example a vector-store embedding) reaches the model as the tool's output, not your `except`. The refusal is saved as the run's output in conversation memory, and Griptape still logs it at ERROR.

**Embeddings:**

```python
from revenium_middleware.griptape import ReveniumEmbeddingDriver

driver = ReveniumEmbeddingDriver(model="text-embedding-3-large")
```

**Provider-specific drivers:** for direct control, use `ReveniumOpenAiDriver`, `ReveniumAnthropicDriver`, `ReveniumOllamaDriver`, `ReveniumLiteLLMDriver` or `ReveniumOpenAiEmbeddingDriver` — each subclasses the corresponding Griptape driver and accepts a `usage_metadata` dict (see [Metadata Fields](#metadata-fields)).

**Migrating from `revenium-griptape`:** the standalone package is deprecated — install the `griptape` extra and change `from revenium_griptape import ReveniumDriver` to `from revenium_middleware.griptape import ReveniumDriver`. All driver class names are unchanged. One behaviour difference: the old package called `load_dotenv()` automatically at import time; the SDK never mutates your environment on import, so if you keep credentials in a `.env` file, call `load_dotenv()` yourself before creating a driver.

---

## Metadata Fields

Add business context to a call the SDK records by passing a `usage_metadata` dictionary. All fields are optional. The calls listed in [Calls the SDK does not meter](#calls-the-sdk-does-not-meter) record nothing from it; on LiteLLM's image generation, image edit, transcription, video generation and search calls, after `revenium_middleware.litellm` is imported, the SDK removes it before the request is sent, so it never reaches the provider.
These fields are shortened with a WARNING when longer than Revenium stores, so the call is still
recorded: `trace_id`, `task_type`, `agent`, `subscription_id`, `parent_transaction_id`, `environment`,
`region`, `transaction_name`, `operation_subtype`, `subscriber.id` and `subscriber.email` at 255
characters, and `product_name` at 224. Other text fields are sent as given. A spending cap filtered
on agent, task type or product judges the call by the shortened value, the one its record carries.

| Field | Description | Use Case |
|-------|-------------|----------|
| `trace_id` | Unique session or conversation identifier | Link multiple API calls together for debugging, session analytics, or distributed tracing |
| `task_type` | Type of AI task being performed | Categorize usage by workload (e.g., `"chat"`, `"code-generation"`, `"doc-summary"`) for cost analysis |
| `subscriber.id` | Unique user identifier | Track individual user consumption for billing, rate limiting, or analytics |
| `subscriber.email` | User email address | Identify users for support, compliance, or usage reports |
| `subscriber.credential.name` | Authentication credential name | Track which API key or service account made the request |
| `subscriber.credential.value` | Authentication credential value | Associate usage with specific credentials for security auditing |
| `organizationName` | Organization or company name | Multi-tenant cost allocation, usage quotas per organization. Auto-creates if not found |
| `subscription_id` | Subscription plan identifier | Track usage against subscription limits, identify plan upgrade opportunities |
| `productName` | Your product or feature name | Attribute AI costs to specific features (e.g., `"customer-chatbot"`, `"email-assistant"`). Auto-creates if not found |
| `agent` | AI agent or bot identifier | Distinguish between multiple AI agents or automation workflows |
| `response_quality_score` | Custom quality rating (0.0-1.0) | Track user satisfaction or automated quality metrics for model performance analysis |
| `effort` | Reasoning effort level requested of the model (free-form string, max 16 chars, `^[A-Za-z0-9_-]+$`) | Report what share of AI spend is high-effort reasoning, and compare cost per effort level |
| `entrypoint` | How the coding assistant that made the call was launched, such as `cli`, `sdk-py` or `claude-vscode` (completions only, 1 to 64 chars, `^[A-Za-z0-9._-]+$`) | Split coding-assistant spend between the terminal, the SDKs and the editor or chat integrations |
| `ccr_session_id` | The Claude Code cloud session the call ran in; `ccrSessionId` also accepted (completions only, 1 to 128 chars, `^[A-Za-z0-9_-]+$`) | Group the spend of one Claude Code cloud session |
| `inference_geo` | Where the provider reports the inference ran, such as `us`; `inferenceGeo` also accepted (completions only, 1 to 16 chars, `^[A-Za-z0-9_-]+$`) | Passed to Revenium with the call, except on a Claude call recorded under a provider other than `ANTHROPIC`, since only Anthropic's own API applies a US-inference rate. It is not stored as a dimension to group spend by |

**Example:**

```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}],
    usage_metadata={
        "trace_id": "conv-28a7e9d4",
        "task_type": "customer-support",
        "subscriber": {
            "id": "user-1234",
            "email": "user@example.com",
            "credential": {
                "name": "engineering-api-key",
                "value": "sk-1234567890abcdef"
            }
        },
        "organizationName": "AcmeCorp",
        "subscription_id": "pro-plan-Q1",
        "productName": "customer-support-chatbot",
        "agent": "support-agent",
        "response_quality_score": 0.92,
        "effort": "high"
    }
)
```

**Reasoning effort:** `effort` records how hard the model was asked to think, so
high-effort reasoning spend can be separated from the rest. It is a free-form
string, not an enum -- vendor vocabularies differ and drift, so `low`, `medium`,
`high`, `xhigh` and `ultra` are all real values, and a level this SDK release has
never heard of is passed through untouched rather than rejected or rewritten. The
Revenium backend rule is at most 16 characters, matching `^[A-Za-z0-9_-]+$`; a
value outside it, an empty one included, is left off the record with a WARNING, and the call is still
recorded with its tokens and cost. It is distinct from the reported reasoning token count,
which measures the tokens actually spent rather than the level requested.

Set it per call in `usage_metadata` on any provider integration. In LiteLLM proxy
mode, where per-call attribution travels as request headers rather than
`usage_metadata`, send `x-revenium-effort` instead.

**Coding-assistant entrypoint:** `entrypoint` records how the coding assistant
that made a completion was launched. Claude Code sends `cli`, `sdk-cli`,
`sdk-ts`, `sdk-py`, `claude-vscode` or `claude-in-slack`; any other value of
the same shape is sent as given, not rewritten. A value that is empty, longer
than 64 characters or holds anything but letters, digits, dots, hyphens and
underscores is left off the record with a WARNING, and the call is still
recorded. It is sent on completions only; image, video and audio calls ignore
it, and the LiteLLM proxy does not read it.

**Claude Code cloud session and inference geography:** `ccr_session_id` records
the Claude Code cloud session a completion ran in, and `inference_geo` records
where the provider says the inference ran. Both are values you supply per call;
the SDK does not read them from the environment or from the provider response.
`inference_geo` is sent exactly as given, with no lowercasing or allow-list;
the backend normalizes it. It is not stored as a dimension to group spend by,
so it cannot break spend down by geography. Only Anthropic's own API applies a
US-inference rate, so on a Claude call `inference_geo` is sent only when the call
is recorded with provider `ANTHROPIC` and no `model_host`, or `model_host` `anthropic`, as a LiteLLM Claude call
to Anthropic's own API is. On a Claude call recorded under any other provider, such as `Bedrock`, `Foundry`,
`Google` or `LITELLM`, it is left off, and so it is on a LiteLLM Claude call recorded as `ANTHROPIC` on another
host (`vertex`). Claude through the
older `AnthropicVertex` client is recorded as `ANTHROPIC` and still sends it.
Calls to other vendors' models, and a direct `client.ai.create_completion`
call, send it as given. A value that is empty, too long (128 characters
for `ccr_session_id`, 16 for `inference_geo`) or holds anything but letters,
digits, hyphens and underscores is left off the record with a WARNING, and the
call is still recorded. Both are sent on completions only; image, video and
audio calls ignore them, and the LiteLLM proxy does not read them.

**Deprecation notice:** The legacy field aliases `organizationId`, `organization_id`, `productId`, and `product_id` are accepted by this SDK only as an input-layer convenience and emit a `DeprecationWarning`. The Revenium backend no longer accepts them — they are translated to `organizationName` / `productName` before the wire call. Migrate to `organization_name` / `organizationName` and `product_name` / `productName` now; the input-layer aliases will be removed in the next major release.

**Flat subscriber keywords on media records:** `create_audio`, `create_image` and `create_video` on the metering client (sync and async) accept `subscriber_email` and `subscriber_id` and send them inside `subscriber`, as its `email` and `id`; they are never sent as top-level `subscriberEmail` / `subscriberId`. An email or id already set on `subscriber` wins over the keyword. A subscriber given an id or email this way takes no credential alias, as described under the trace fields below.

**API Reference:** [Complete metadata field documentation](https://revenium.readme.io/reference/meter_ai_completion)

---

## Trace Visualization & Distributed Tracing

Enhanced observability fields for tracking AI operations across environments, regions, and workflows. Fields can be set via environment variables (static/deployment-level defaults) or passed directly in `usage_metadata` (dynamic/per-request values). Direct values always take precedence.

### Available Fields

| Field | Environment Variable (Fallback) | Description | Use Case |
|-------|----------------------------------|-------------|----------|
| `environment` | `REVENIUM_ENVIRONMENT` (auto-detects: `ENVIRONMENT`, `DEPLOYMENT_ENV`) | Deployment environment | Track usage across `production`, `staging`, `dev` |
| `region` | `REVENIUM_REGION` (auto-detects: `AWS_REGION`, `AZURE_REGION`, `GCP_REGION`) | Cloud region identifier | Multi-region deployment tracking and latency analysis |
| `credential_alias` | `REVENIUM_CREDENTIAL_ALIAS` | Name of the provider API key used for the call, recorded as the subscriber's credential name | See usage and spend per provider key on calls with no subscriber id or email; a credential name or value you set on the subscriber wins |
| `trace_type` | `REVENIUM_TRACE_TYPE` | Workflow category (max 128 chars, alphanumeric/hyphens/underscores) | Group similar workflows (e.g., `"customer-support"`, `"data-analysis"`) |
| `trace_name` | `REVENIUM_TRACE_NAME` | Human-readable trace label (max 256 chars) | Label trace instances (e.g., `"Customer Support Chat"`) |
| `parent_transaction_id` | `REVENIUM_PARENT_TRANSACTION_ID` | Parent transaction ID | Link child operations to parents across microservices |
| `transaction_name` | `REVENIUM_TRANSACTION_NAME` | Human-friendly operation name | Label operations (e.g., `"Generate Response"`, `"Analyze Sentiment"`) |
| `retry_number` | `REVENIUM_RETRY_NUMBER` | Retry attempt number (0 = first attempt) | Track retry attempts for failed operations |
| `ticket_id` | `REVENIUM_TICKET_ID` | External ticket or issue ID (e.g., Jira, Linear) (max 256 chars) | Attribute AI costs to individual tickets or issues |
| `agent_version` | _(none — per call only)_ | Version of the AI agent that produced the call (max 64 chars) | Compare cost across agent releases; not `agentic_job_version`, which versions the job definition |
| `skill_name` | `REVENIUM_SKILL_NAME` | Name of the agent skill that produced the call (max 256 chars) | Attribute AI costs to the skill that generated them |
| `skill_source` | `REVENIUM_SKILL_SOURCE` | Where the skill was loaded from — accepted values: `bundled`, `projectSettings`, `userSettings`, `plugin` (case-sensitive) | Classify skill origin in the shared skill catalog |
| `skill_kind` | `REVENIUM_SKILL_KIND` | Kind of skill invoked — accepted value: `workflow` (omit otherwise) | Distinguish workflow skills in reporting |
| `skill_plugin_name` | `REVENIUM_SKILL_PLUGIN_NAME` | Plugin providing the skill, when `skill_source` is `plugin` (max 256 chars) | Attribute costs to a specific plugin |
| `skill_marketplace_name` | `REVENIUM_SKILL_MARKETPLACE_NAME` | Marketplace the skill or plugin was installed from (max 256 chars) | Track marketplace-sourced skill usage |
| `skill_invocation_trigger` | `REVENIUM_SKILL_INVOCATION_TRIGGER` | What triggered the skill (max 32 chars; common values: `user-slash`, `claude-proactive`, `nested-skill`) | Separate user-invoked from proactive skill usage |

**Note:** `operation_type` (e.g., `CHAT`, `EMBED`, `TOOL_CALL`) and `operation_subtype` (e.g., `function_call`, `streaming`) are automatically detected by the middleware and cannot be overridden. To label a function's calls, use `metadata={"task_type": "..."}` on `@revenium_meter` or a `transaction_name`.

### Usage

**Static fields via environment variables** (deployment-level defaults):

```bash
# .env file
REVENIUM_ENVIRONMENT=production
REVENIUM_REGION=us-east-1
REVENIUM_CREDENTIAL_ALIAS=prod-openai-key
REVENIUM_TRACE_TYPE=customer-support
```

**Dynamic fields via `usage_metadata`** (per-request values):

```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}],
    usage_metadata={
        "environment": "production",
        "region": "us-east-1",
        "trace_type": "customer-support",
        "trace_name": "Support Chat Session",
        "transaction_name": "Generate Response",
        "parent_transaction_id": "parent-txn-123",
        "ticket_id": "JIRA-123",
        "agent_version": "1.4.2"
    }
)
```

**Best practice:** Use environment variables for static deployment configuration (`environment`, `region`, `credential_alias`) and pass dynamic values (`trace_name`, `transaction_name`, `organizationName`) directly in `usage_metadata` or via decorators.

The credential alias is stored as the subscriber's credential name (`subscriber.credential.name`). A call with no subscriber id or email is recorded under a credential named after the alias. A call that names a subscriber, by id or email, keeps that subscriber's own credential, and the SDK does not send the alias on it, so different subscribers are never linked to one shared credential. A credential name or value you set on the subscriber yourself (`subscriber.credential`, or `subscriber_credential_name` / `subscriber_credential`) wins over the alias in what the SDK sends. If your team uses strict ingestion, register the alias as a credential first, or calls that carry it can be refused.

### Distributed Tracing Example

```python
import uuid

workflow_id = str(uuid.uuid4())

# Step 1: Parent operation
parent_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Analyze this document"}],
    usage_metadata={
        "trace_id": "analysis-session-456",
        "transaction_name": "Document Analysis",
        "task_type": "analysis"
    }
)

# Step 2: Child operation linked to parent
child_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Summarize findings"}],
    usage_metadata={
        "trace_id": "analysis-session-456",
        "parent_transaction_id": parent_response.id,
        "transaction_name": "Summarize Results",
        "task_type": "summarization"
    }
)
```

---

## Decorator Support

### `@revenium_metadata` - Automatic Metadata Injection

Automatically injects metadata into all API calls within a function's scope. Eliminates the need to pass `usage_metadata` to every API call.

```python
from revenium_middleware import revenium_metadata

@revenium_metadata(
    trace_id="session-12345",
    task_type="customer-support",
    organizationName="AcmeCorp",
    environment="production"
)
def handle_customer_query(question: str) -> str:
    # All API calls automatically include the decorator metadata
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": question}]
    )
    return response.choices[0].message.content

answer = handle_customer_query("How do I reset my password?")
```

**Features:**
- **DRY Principle**: Define metadata once, apply to all API calls in the function
- **Composable**: Decorators can be nested - inner decorators inherit and override outer ones
- **API-level override**: `usage_metadata` passed directly to API calls always takes precedence over decorator metadata; a `None` or empty per-call value leaves the decorator's value in place
- **Async and streaming support**: Works with sync and async functions, and with generator and async generator functions such as streaming endpoints. In a generator, the metadata applies to the calls the generator body makes, not to code that handles each yielded item. The same holds for a streaming function behind a retry, tracing or caching decorator, and for a plain or async function that returns a generator, and an async function behind a plain (sync) decorator
- **Thread-safe**: Uses `contextvars` for proper isolation

**Nested decorators (metadata merging):**

```python
@revenium_metadata(organizationName="AcmeCorp", environment="production")
def outer_function():
    # Gets: organizationName, environment
    response1 = client.chat.completions.create(...)

    @revenium_metadata(trace_id="inner-trace", task_type="analysis")
    def inner_function():
        # Gets: organizationName, environment (inherited) + trace_id, task_type (added)
        response2 = client.chat.completions.create(...)
        return response2

    return inner_function()
```

**API-level override:**

```python
@revenium_metadata(organizationName="AcmeCorp", task_type="default")
def mixed_metadata():
    # Uses decorator metadata
    response1 = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello"}]
    )

    # API-level metadata overrides decorator's task_type
    response2 = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello"}],
        usage_metadata={
            "task_type": "special-override",  # Overrides decorator
            "trace_id": "api-level-trace"     # Adds new field
            # organizationName still inherited from decorator
        }
    )
```

### `@revenium_meter` - Selective Metering

Control which functions are metered when selective metering mode is enabled. This is useful for metering only specific high-value operations while ignoring others.

**Note:** This decorator only has an effect when `REVENIUM_SELECTIVE_METERING=true` is set. By default, all API calls are metered automatically.

Calls outside a `@revenium_meter` function are not metered, but they still accept `usage_metadata`: the middleware removes it before the request reaches the AI provider. This covers LangChain models carrying the Revenium callback and raw boto3 Bedrock calls with `REVENIUM_BEDROCK_TRANSPORT=1`. A LangChain stream is judged where it is created and a raw boto3 stream when the call is made, so a stream created inside a metered function is recorded even if it is read to the end outside it, and a LangChain stream created outside one is not recorded even if it is read inside one. Spending caps (`REVENIUM_CIRCUIT_BREAKER_ENABLED=true`) still apply to calls outside a metered function, through every provider middleware. Nested `@revenium_meter` functions keep the outer function metered after the inner one returns. A decorated generator or async generator function, such as a streaming endpoint, has the calls its body makes metered and tagged. So does one that also carries another decorator listed below the Revenium ones, such as a retry, tracing or caching decorator, and a plain or async function that returns a generator, and an async function behind a plain (sync) decorator. A coroutine a plain decorated function returns unawaited, including a provider call such as `client.aio.models.generate_content(...)`, is metered when the caller awaits it; one an `async` decorated function returns is not. A generator handed back inside another object, such as `StreamingResponse(gen())`, is not seen: decorate the generator function itself.

```bash
# Enable selective metering
export REVENIUM_SELECTIVE_METERING=true
```

```python
from revenium_middleware import revenium_meter, revenium_metadata

@revenium_meter()
@revenium_metadata(task_type="premium-feature", organizationName="PremiumTier")
def premium_feature(prompt: str) -> str:
    # This WILL be metered (decorated with @revenium_meter)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def free_feature(prompt: str) -> str:
    # This will NOT be metered (no @revenium_meter decorator)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
```

**Accepted values for `REVENIUM_SELECTIVE_METERING`:**
- `"true"`, `"1"`, `"yes"`, `"on"` (case-insensitive) - Selective metering enabled
- `"false"`, `"0"`, `"no"`, `"off"`, or unset - All calls metered (default)

**Worker threads:** The metering mark of `@revenium_meter` and the tags of
`@revenium_metadata` follow `await`, asyncio tasks and `asyncio.to_thread`, but
not `ThreadPoolExecutor`, `threading.Thread` or `loop.run_in_executor`: those
start the thread in an empty context. AI calls made on such a thread are not metered when selective metering
is on, and are recorded without the decorator's tags when it is off.

To carry them, wrap the thread's target with `carry_context` inside the decorated
function, each time you hand work to a thread:

```python
from concurrent.futures import ThreadPoolExecutor
from revenium_middleware import carry_context, revenium_meter, revenium_metadata

@revenium_meter()
@revenium_metadata(task_type="premium-feature", organizationName="PremiumTier")
def summarize_all(docs: list[str]) -> list[str]:
    with ThreadPoolExecutor() as pool:
        return list(pool.map(carry_context(summarize), docs))
```

`carry_context` is not a decorator: a wrap made outside the decorated function
carries nothing. With selective metering on, a thread started outside any
decorated function is never metered through it; with it off, such calls are
still metered, without the decorator's tags. Wrapping an `async def` carries
nothing either, because its coroutine runs later on the event loop, outside the
copied context: wrap the sync function the thread runs instead, or copy the
context around the awaited call. It also carries a `metering_key()` or `idempotency_key()`
block in force where it is called. The first time selective metering skips a
call, the SDK logs one INFO line saying so.

**Decorator order matters:** Place `@revenium_meter` before `@revenium_metadata` (outer to inner).

---

## Tool Metering

The `@meter_tool` decorator lets you meter arbitrary tool/function calls (web scrapers, database lookups, API fetchers, image generators, etc.) alongside your automatic LLM API metering.

```python
import os
from revenium_middleware import meter_tool, configure

# Configure the metering client for tool calls
configure(
    metering_url=os.getenv("REVENIUM_METERING_BASE_URL", "https://api.revenium.ai"),
    api_key=os.environ["REVENIUM_METERING_API_KEY"],
)

# Decorate any tool function to automatically meter it
@meter_tool("customer-database", operation="lookup", agent="support-bot")
def lookup_customer(customer_id: str) -> dict:
    """Timing and success/failure are automatically tracked."""
    return {"name": "Jane Smith", "plan": "Enterprise"}

# The decorator reports the tool call to Revenium automatically
result = lookup_customer("CUST-42")
```

When the key holds a character an HTTP header cannot carry, `configure()` does not raise and your tools keep running. Their events are not recorded, under that key or any other, and one warning, which never contains the key, says so. Calling `configure()` with a valid key records them again.

When a decorated tool raises, the event is sent with `success: false` and the exception's class (for example `HTTPStatusError`) as `errorMessage`, and the exception is re-raised. The message itself often holds request URLs, keys or personal data, so it is sent only when `REVENIUM_CAPTURE_ERROR_MESSAGES=true`, as `<Class>: <message>` capped at 2048 characters, with `[REDACTED]` in place of card numbers, every key shape prompt capture masks (plus `pk-` and `Token` values), JSON Web Tokens, query-string values, `Bearer` and `Basic` tokens, URL user names and passwords, values under labels ending in a sensitive name (`password`, `secret`, `token`, `api_key`, `authorization` and the like) and emails. An exception raised from a provider's HTTP error (an OpenAI, Anthropic, LiteLLM, google-genai, Perplexity or Ollama error, an AWS error from boto3 or langchain-aws, or a langchain-mistralai HTTP error, or an exception raised while handling one) can quote the request, prompt included, so its message is sent only when `REVENIUM_CAPTURE_PROMPTS=true` as well; otherwise the class alone is sent.

**Manual reporting:**

```python
from revenium_middleware import report_tool_call

report_tool_call(
    tool_id="my-tool",
    operation="fetch",
    duration_ms=1234,
    success=True,
    usage_metadata={"records": 42},
)
```

Pass `cost_usd` when you know what the call cost, for example 30 minutes of a reviewer's time at $75 an hour:

```python
report_tool_call(
    tool_id="contract-review",
    operation="review",
    duration_ms=1_800_000,
    cost_usd=37.50,
)
```

The cost counts as tool cost, not human cost, unless the tool's type in Revenium is Human when the call is reported.

`cost_usd` is in US dollars, as a number or a `Decimal`, and is charged instead of any price set for the tool in Revenium, also when it is `0`. On a tool priced with volume tiers, the tiers still set the billed amount. Leave `cost_usd` out and the tool's own price applies, if it has one. A negative cost, or one that is not a number (text such as `"12.5"` included), is left off with a warning: the call is still recorded, and charged as if no cost was sent. Make the call inside a `JobContext` block to record the cost under that job.

**Transaction ids:** each tool event gets its own transaction id, so every tool call is recorded. A `transaction_id` you set through `context()`, `set_context()` or `report_tool_call()` groups tool calls: it is sent as the event's `traceId`, or as `usageMetadata.callerTransactionId` when you also set a `trace_id`. A retry the SDK makes itself (an HTTP retry, or a replay from the delivery buffer) reuses the event's id and is stored once. Calling `report_tool_call` twice records two events, even with identical arguments.

---

## Prompt Capture

Optional capture of prompts and responses for analytics and debugging. **Disabled by default** to protect sensitive data.

### Enable

```bash
export REVENIUM_CAPTURE_PROMPTS=true
```

### What Gets Captured

| Field | Description | Source |
|-------|-------------|--------|
| `system_prompt` | System prompt content | From `system` parameter / system message; for the OpenAI Responses API, `instructions` (else the first `system` or `developer` input item) |
| `input_messages` | User/assistant messages as JSON | From `messages` parameter, or the Responses API `input` |
| `output_response` | Assistant's response content | From response content blocks, or the text of a Responses API reply's messages |
| `prompts_truncated` | Truncation flag | Set to `true` if any field exceeded its maximum length |

Each field has a maximum length of **50,000 characters**. If exceeded, it's truncated with a `...[TRUNCATED]` marker. `input_messages` is always stored as valid JSON: when the messages do not fit, the longest texts are shortened first, each ending in the marker, and if that is not enough the oldest messages are left out. A `system_prompt` sent as a list of parts (an Anthropic `system` list, or a system or developer message whose content is a list) is shortened the same way and always parses; a plain-string system prompt is cut at the limit.

Credentials in these three fields are masked before they leave your process, both in the records the provider integrations send with prompt capture on and in the text values of `systemPrompt`, `inputMessages` and `outputResponse` sent with `AgenticOutcomeClient.emit_completion`: keys starting `sk-`, `sk-proj-`, `sk-ant-`, `pplx-`, `xai-`, `gsk_`, `AIza`, `AKIA`, `ghp_`, `ghs_`, `gho_`, `ghu_`, `ghr_`, `github_pat_`, `hf_`, `rev_sk_`, `rev_mk_` and `hak_`, Slack tokens (`xoxb-`, `xoxp-` and the other `xox?-` forms), the secret half of a fal key (`<key id>:<secret>`), PEM private key blocks (`-----BEGIN PRIVATE KEY-----` and the RSA, EC and OpenSSH forms), card numbers (also when stored as a JSON number, which then becomes the string `***REDACTED***`; any JSON number of 13 to 19 digits that passes the card checksum is masked this way, so a 16-digit order id can be masked too, and a masked number makes the whole JSON be written out again, so spacing and number formatting can change, for example `1e16` becomes `1e+16`), JSON Web Tokens, `Bearer` tokens, `Basic` credentials, the password in an address such as `postgres://user:password@host`, the signature of a presigned S3, Google Cloud Storage or Azure link, and the value after any label ending in `password`, `passwd`, `pwd`, `secret`, `secrets`, `token`, `api_key`, `credential` or `credentials`, or ending in `key` and naming a secret, private, access, API, auth, signing, client, session, master, encryption, account or storage key (so `AWS_SECRET_ACCESS_KEY=` and `private_key:` are masked, `password_hint:` and `max_tokens:` are not). For token, key and credential labels the value is also masked after just a space or a quote (`api_key "..."`, `token ...`) when it is at least 20 characters long, so a long identifier written after the word token in prose is masked too; password and secret labels still need `:` or `=`. The key's prefix, a fal key's id, a link's path and other parameters, and an address's user and host are kept; the secret is replaced with `***REDACTED***` (`***REDACTED_JWT***` for a JSON Web Token). A key glued to the letters or digits before it is not recognized.

Only signed JSON Web Tokens are masked to `***REDACTED_JWT***`, wherever the SDK masks them: three parts joined by dots, the first containing `eyJ` and the second starting with it. An encrypted five-part token and an unsigned token whose last part is empty are sent as written.

For LiteLLM, capture covers client mode chat calls (`completion`, `acompletion` and their streams), with the same fields and truncation as the OpenAI integration. Embeddings are not captured, and the LiteLLM gateway plugin does not capture the prompts or replies of the calls it proxies.

### Maximum Length

```bash
export REVENIUM_MAX_PROMPT_SIZE=20000
```

`REVENIUM_MAX_PROMPT_SIZE` sets the maximum length for every integration, as in the Go and Node SDKs. It must be a positive whole number; any other value is ignored with a warning. A value below 200 is raised to 200, the smallest length that still holds the `...[TRUNCATED]` marker, with a warning. Gemini and Vertex AI also read `REVENIUM_MAX_PROMPT_LENGTH`, and `REVENIUM_MAX_PROMPT_SIZE` wins when both are set. For Gemini and Vertex AI the length is capped at 1,000,000 characters; this cap is Python only.

The SDK reads these settings once, when it is imported, so call `load_dotenv()` before importing it.

The Go and Node SDKs also read `REVENIUM_ORGANIZATION_ID`, `REVENIUM_ORGANIZATION_NAME` and `REVENIUM_PRINT_SUMMARY`; the Python SDK does not.

### Example

```python
import os
os.environ["REVENIUM_CAPTURE_PROMPTS"] = "true"

import revenium_middleware.openai
from openai import OpenAI

client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    usage_metadata={"organizationName": "DemoOrg"}
)
# System prompt, input messages, and output response are now captured
```

Prompt capture works with both streaming and non-streaming requests, and with multimodal content (text, images, etc.).

For Claude, a streamed reply from `messages.create(stream=True)` (direct Anthropic, Foundry, or an `AnthropicBedrock` or `AnthropicVertex` client) or from the raw boto3 `invoke_model_with_response_stream` and `converse_stream` calls stores its tool calls and thinking blocks as JSON, one block per line, as the same call made without streaming does. Server-tool blocks (web search and the like) are left out of a streamed reply, and so is a very large redacted thinking block that is over the limit. A streamed reply that lost anything at the 50,000-character limit is flagged `prompts_truncated` even when its stored text is shorter. A boto3 stream that fails part way through is recorded with stop reason `ERROR`, and its partial reply, when there is one, is flagged `prompts_truncated`. That record keeps the captured prompt and reply and carries the error's class as its error reason, as a failed Anthropic call does (see [Anthropic](#anthropic)). A reply read through the `messages.stream()` helper, or through a plain `anthropic.Anthropic` client pointed at a Bedrock `base_url` (the middleware's boto3 shortcut), stores its text blocks only.

On the OpenAI Responses API, capture covers `responses.create` and `responses.stream`, sync or async, streamed or not, through `with_raw_response`, and background calls. Input items and their content parts may be plain dicts or OpenAI's typed objects (such as `ResponseInputText`, or output items passed back from an earlier reply); both are stored as JSON. A Responses call captures only its own `instructions` and `input`: earlier turns OpenAI holds for you through `previous_response_id` or `conversation`, and a stored prompt template passed as `prompt=`, are not captured. `output_response` holds the text of the assistant's messages only; tool calls, reasoning and refusals are not captured, as for chat calls. Calls the SDK does not meter at all are not captured either; see [Calls the SDK does not meter](#calls-the-sdk-does-not-meter).

LangChain calls the SDK records through its callback (chat models no Revenium client integration meters, for example ChatMistralAI, ChatCohere, Fireworks, Hugging Face and langchain-google-vertexai models, and text-completion models) capture the system prompt, input messages and reply too, sync or async, streamed or not. A text-completion prompt is stored as one `user` message. Tool calls inside a chat model's history are not captured, though the OpenAI chat integration keeps them; a tool message keeps its `tool_call_id`. A LangChain `OpenAIDecisions` request, including the ones the model-router and auto-mode middlewares make, stores its questions as the system prompt, its input as input messages and its answers as JSON in the reply. A conversation holding anything but human messages, and auto mode's state, is stored as one JSON `user` message, as LangChain sends it, with two exceptions: tool calls on assistant messages inside that history are not stored (the tool call being checked is), and a human message with list content is stored as its list of blocks, where LangChain posts the joined text. Auto mode's input carries the tool call it checks, with its arguments and the tool's description when it has one, and up to the last 30 conversation messages, including any images in them, inline up to the 50,000-character cap. `OpenAIClassifier` records now also store their questions as the system prompt and their answers as JSON in the reply, but not the text being classified: its request key is `state`, which is not read today. Because that state is one message, the cap cuts the end of its text rather than leaving out the oldest messages; the recent messages are stored last, so the cut falls on them and the tool call is kept.

### Security Considerations

- Prompts may contain sensitive user data
- Responses may include confidential information
- Only enable in environments where data capture is appropriate
- Ensure compliance with your data privacy policies
- Use selective metering with `@revenium_meter` to control which calls are captured

---

## Cost Controls / Enforcement

Block outbound provider requests client-side when a Revenium cost control trips. When the circuit breaker is enabled, the middleware polls compiled enforcement rules from the Revenium API in a background daemon thread and raises `BudgetExceededError` **before** the upstream call, preventing spend beyond the configured limit.

> **Terminology note:** The customer-facing entity is called a **cost control**, served by the backend at `/v2/api/ai/cost-controls`. This SDK polls a separate compiled-rules feed at `/v2/api/ai/enforcement-rules/{teamId}` and is unaffected by changes to the CRUD path — no SDK upgrade is required.

Every provider middleware checks the cap: OpenAI, Azure OpenAI, Anthropic (including Claude on Bedrock, Foundry and Google Cloud), Google Gemini and Vertex AI, Ollama, Perplexity, fal, the LiteLLM client and proxy, and the LangChain callback.

### Enable

```bash
pip install 'revenium-python-sdk[openai]'
```

```env
REVENIUM_CIRCUIT_BREAKER_ENABLED=true
REVENIUM_METERING_API_KEY=hak_your_key_here
REVENIUM_TEAM_ID=your_hashed_team_id
REVENIUM_ENFORCEMENT_BASE_URL=https://api.revenium.ai/profitstream  # optional: this is the default
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `REVENIUM_CIRCUIT_BREAKER_ENABLED` | `false` | Master switch. `true` / `1` / `yes` / `on` to enable. |
| `REVENIUM_BYPASS` | `false` | When `true`, every `check_enforcement` call short-circuits to a no-op. Useful for incident response. |
| `REVENIUM_TEAM_ID` | — | Hashed team ID. Path component on rule fetches; required when the breaker is enabled. Surrounding whitespace is ignored for rule fetches, and a value that is only whitespace counts as unset. |
| `REVENIUM_ENFORCEMENT_BASE_URL` | `https://api.revenium.ai/profitstream` | Base URL for the enforcement API, taken as given apart from surrounding whitespace, which is ignored. Empty or only whitespace counts as unset. When unset it is the address outcomes and jobs use (`REVENIUM_PROFITSTREAM_BASE_URL`, else the Revenium address `REVENIUM_METERING_BASE_URL` or `initialize_metering(base_url=...)` sits under, without its `/meter` segment) plus `/profitstream`. A rules fetch that answers 404 is retried once at the same address with `/profitstream` removed, or added if it was missing, and the address that answers with rules is used from then on, so a self-hosted server that serves the API at the root, or a value set without `/profitstream`, still reaches the rules. |
| `REVENIUM_CB_POLL_INTERVAL_SECONDS` | `30` | Seconds between background rule refreshes, and the wait before a failed refresh is retried. Whole seconds from a minimum of `5` to a maximum of `3600`: a lower value is raised to `5` with one warning per process start, and a higher one is capped at `3600`. Anything other than plain digits after trimming spaces (a sign, a decimal point, other text), an empty value and `0` use the default. Read once when polling starts, so a change takes effect when the process restarts. While calls are arriving, rules older than 120 seconds are refreshed on the next call whatever the interval, so a value above `120` only spaces out refreshes on an idle process and the retry after a failed refresh. |
| `REVENIUM_CB_FAIL_MODE` | `open` | `open` (default) lets calls through when no cache exists; `closed` raises `BudgetExceededError` until rules are loaded, and for a call a blocking limit covers while Revenium cannot read that limit's spend. |
| `REVENIUM_CACHE_DIR` | unset | When set, the rule cache is mirrored to `<dir>/revenium_enforcement_rules.<scope>.json` so a restarted process doesn't fail-closed on the very first call. `<scope>` is a short hash of the enforcement base URL and `REVENIUM_TEAM_ID`, so services for different teams can share one folder and each loads only its own rules. Nothing is saved without `REVENIUM_TEAM_ID`. |

On/off and mode settings ignore case and surrounding spaces or line endings; a value the SDK does not recognise keeps the default and logs one warning naming the setting.

### Public API

Enforcement starts with the first call any provider middleware checks, for example:

```python
import revenium_middleware.openai  # auto-instruments openai
import openai

client = openai.OpenAI()
```

The pre-call check fires before every call these middlewares meter, including streamed, raw-response, beta and async variants and calls selective metering leaves unmetered:

- OpenAI and Azure OpenAI: chat completions, responses, embeddings and audio.
- Anthropic, including Claude on Bedrock (`AnthropicBedrock`, and raw boto3 calls with `REVENIUM_BEDROCK_TRANSPORT=1`), Claude on Vertex AI (`AnthropicVertex`), Foundry and Google Cloud (`AnthropicGoogleCloud`): `messages.create`, `stream` and `parse`, and their beta twins.
- Google: google-genai content, embeddings, Imagen and Veo, and Vertex AI generation, chat, embeddings and Imagen.
- Ollama: chat, generate, embed and embeddings.
- Perplexity: the native client and the OpenAI-compatible client.
- fal: run, stream, submit and subscribe.
- LiteLLM: client completions and embeddings, and the proxy guardrail.
- LangChain: the callback checks every model unless its calls go through a Revenium middleware that is imported and checks them itself (OpenAI and Azure OpenAI, including DeepSeek, xAI, Together, Cerebras, Upstage and `ChatOpenAIMantle`; Anthropic, including `ChatAnthropicBedrock`, `ChatAnthropicMantle` and `ChatAnthropicVertex`; Gemini through `langchain-google-genai`; Ollama; LiteLLM; Perplexity; Claude on Bedrock with the Bedrock transport). So Groq, Fireworks, Mistral, Cohere, Hugging Face, `langchain-google-vertexai` Gemini and any vendor not listed here are checked by the callback. So are LangChain's text-completion models (`OpenAI`, `AzureOpenAI` and other `BaseOpenAI` subclasses): they call the legacy completions endpoint, which no middleware checks. `AnthropicLLM` and `OllamaLLM` are checked by their middleware. A refusal there is logged by LangChain at WARNING before it reaches your code.

LangChain embeddings models run no callbacks: `OpenAIEmbeddings` and `AzureOpenAIEmbeddings` are checked by the OpenAI middleware, Ollama embeddings are checked by the Ollama middleware, embeddings from other vendors are not checked.

When the circuit breaker is disabled, it is a no-op. When enabled:

1. A daemon thread (`revenium-enforcement-poll`) starts on first use.
2. It polls `GET {REVENIUM_ENFORCEMENT_BASE_URL}/v2/api/ai/enforcement-rules/{REVENIUM_TEAM_ID}` every `REVENIUM_CB_POLL_INTERVAL_SECONDS` (default 30 s, minimum 5 s) with the `x-api-key` header.
3. Rules are cached in-process. The pre-call check only reads that cache: it never makes a network request and never sleeps, so it is safe on an event loop (LiteLLM proxy, `AsyncOpenAI`). When the cache is more than 120 s old the check wakes the poller to refresh it early and carries on with the rules it has. Only one refresh runs at a time per process.
4. A refresh that fails (timeout, refused connection, 5xx, any 4xx such as a 403 for a wrong key or team id, or a successful answer, other than a 204, that holds no list of rules) keeps the cached rules, logs a warning, and is not retried for one `REVENIUM_CB_POLL_INTERVAL_SECONDS` (default 30 s, minimum 5 s), however much traffic arrives meanwhile. A 4xx answer the SDK does not retry (any but 408 and 429) is logged at WARNING with the URL and the status, so a wrong address (404) or a wrong key or team id (401, 403) is visible without debug logging.
5. `204 No Content` is treated as "no rules configured" — the cache is cleared.

A rule with filters (a cap scoped to an agent, model, provider, subscriber, credential, task type, job type, product or organization) blocks or warns only the calls that match all of them; a filter the SDK cannot evaluate, such as the model of a LiteLLM proxy request or a dimension this SDK version does not know, keeps the rule applying. A rule this SDK version cannot read (an entry that is not an object, an action it does not know, or a `shadowMode` that is not true or false; `null`, 0 or an empty value counts as false) does not by itself make the SDK refuse a call. The SDK logs warnings about such rules when they load, with the id and the place in the list; rules that share an id can share a warning, and guardrails on tool calls are left out. A department block Revenium reports for such a rule can still apply.

A job type filter is judged against the agentic job type the call's record carries: `usage_metadata["agentic_job_type"]` (or `agenticJobType`), else the job context, else `REVENIUM_AGENTIC_JOB_TYPE`. It ignores letter case, and a call with no job type is inside only an `is not` filter.

On the LiteLLM gateway a job type filter is judged only where the Revenium guardrail owns metering (`default_on: true` with `post_call` among its modes) and records the request itself. It is judged there against the job type that record carries: the `x-revenium-agentic-job-type` header, else the key's `revenium_agentic_job_type`, and only when a job id is sent too; never the gateway's own `REVENIUM_AGENTIC_JOB_TYPE`. Anywhere else on the gateway (a guardrail that is not `default_on` or whose mode leaves out `post_call`, a stream the guardrail leaves to the client wrapper, or a gateway where the deprecated callback writes the record) the record's job type cannot be known before the call, so a limit with a job type filter keeps applying to every call.

A guardrail on tool calls (`metricType` `TOOL_CALL_COUNT` or `TOOL_COST`) in the team's rules, or in the rules served to a scoped key (`lockedRules`), never blocks, warns on or refuses an AI call, even when it is over its limit. A department verdict is followed as the API sends it, whatever its rule counts, as the API's own check does; the API does not let a guardrail on tool calls be scoped to or grouped by department, so no verdict names one.

A model filter also holds a vendor's own aliases for the model it names, because Revenium records those calls under the model the vendor serves; an alias is honoured only on a call that can reach that vendor (its own client, a LiteLLM route to it, or a bare LiteLLM model name), so an Ollama model that shares the name is not held. A Gemini `-latest` alias (`gemini-flash-latest`, `gemini-flash-lite-latest`, `gemini-pro-latest`) is held by a `MODEL IS` or `MODEL IN` cap on any version of the same tier, such as `gemini-3.8-flash`, since Google moves the alias to each new model of that tier; a cap on another tier, or on a TTS, audio or image variant, does not hold it. A substring model filter (`CONTAINS`, `STARTS_WITH`, `ENDS_WITH`) whose value is a full model name of the same tier, such as `CONTAINS gemini-3.8-flash`, holds the alias the same way. A substring filter whose value is only part of a name, such as `STARTS_WITH gemini-3.8`, holds it only when the alias text itself matches, because which model Google will serve is not known before the call. Google's other `-latest` names that do not follow `gemini-<tier>-latest` (`antigravity-preview-latest`, `gemini-2.5-flash-native-audio-latest`) are held only by a cap on that name. On Vertex AI, which records the alias itself, a cap on the alias name holds it as well. An xAI short name such as `grok-4.20` or `grok-code-fast-1` is held by a cap on the full model xAI answers with (`grok-4.20-0309-reasoning`, `grok-build-0.1`), for every name xAI listed when this SDK version shipped; a name xAI adds or repoints later is held only after an SDK update.

### Exception Contract

```python
from revenium_middleware import BudgetExceededError
```

When a tripped rule matches the current request, the middleware raises before the provider call is made. `revenium_middleware.openai` still exports the same class. All structured fields are populated when the server provides them:

| Attribute | Type | Description |
|-----------|------|-------------|
| `message` | `str` | Human-readable reason, e.g. `"Request blocked by Revenium enforcement rule: monthly-gpt4-cap"` |
| `rule_name` | `str \| None` | Server-side rule name |
| `current_value` | `float \| None` | The metric value the block was judged on. While `spend_read_at` is set it is the value read at that time. |
| `threshold` | `float \| None` | The limit the block was judged against: your own limit on a per-person or department budget when the server publishes one, the rule's configured limit otherwise. `None` on a budget that gives each person their own number when the server publishes none for you. |
| `resets_at` | `str \| None` | ISO-8601 timestamp the rule next resets |
| `rule_id` | `str \| int \| None` | Server-side rule identifier |
| `deny_message` | `str \| None` | The message written for the rule, when it has one; also appended to `message` |
| `spend_read_at` | `str \| None` | Set only while Revenium cannot read the rule's spend: when it last read it, as an ISO-8601 timestamp. `None` otherwise. |

When the breached rule carries a deny message, `message` is the usual text followed by that message, for example `"Request blocked by Revenium enforcement rule: monthly-gpt4-cap. Ask the user before retrying."`, and `deny_message` holds the message alone, so your code can show it as written. Placeholders in it, such as `{spent}` or `{model}`, are shown exactly as written and not filled in by this SDK; read `current_value`, `threshold`, `rule_name` and `resets_at` from the exception for those values. A rule without a deny message keeps the usual text and leaves `deny_message` as `None`.

`BudgetExceededError` does **not** inherit from `ReveniumMiddlewareError`, and no provider middleware swallows it, so it reaches your `except` block, with two exceptions.

Griptape turns errors inside a task into an error result, so call `enable_budget_errors()` once at setup, or `raise_if_budget_exceeded(agent)` after a run; see [Griptape](#griptape).

`litellm.batch_completion` runs each item on its own thread and returns a refused item's `BudgetExceededError` as that item's entry in the result list instead of raising it, so check each entry:

```python
import litellm
from revenium_middleware import BudgetExceededError

batch = [[{"role": "user", "content": "Summarize A"}], [{"role": "user", "content": "Summarize B"}]]
results = litellm.batch_completion(model="gpt-4o-mini", messages=batch)
refused = [r for r in results if isinstance(r, BudgetExceededError)]
```

`litellm.batch_completion_models_all_responses` leaves a refused model out of its result list without raising.

```python
from revenium_middleware import BudgetExceededError
import openai

client = openai.OpenAI()

try:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Summarize the meeting notes"}],
    )
except BudgetExceededError as exc:
    print(f"Cost limit reached: {exc.message}")
    print(f"Rule {exc.rule_name}: {exc.current_value} / {exc.threshold}; resets {exc.resets_at}")
```

### Fail-Open vs Fail-Closed

By default (`REVENIUM_CB_FAIL_MODE=open`) enforcement failures never propagate to user code and never delay it. If the rule fetch errors (network, 5xx, auth, or an answer, other than a 204, with no list of rules), the previous in-memory cache is preserved, a warning is logged, and the next attempt waits one poll interval. If there is no cache yet — the first moments after a process starts, or the whole of an outage that began before the first successful fetch — enforcement behaves as if no rules are configured and the request continues immediately; it does not wait for the fetch.

Set `REVENIUM_CB_FAIL_MODE=closed` to refuse calls until at least one rule fetch (or `REVENIUM_CACHE_DIR` snapshot) succeeds. The refusal is immediate too: a call made before the first fetch completes raises `BudgetExceededError` rather than waiting for it. Pair with `REVENIUM_CACHE_DIR` so a process restart loads the last-known rules rather than refusing every call until the first poll completes.

When Revenium cannot read a limit's spend, it keeps sending the limit with `spendUnread` set and, when it still holds an earlier figure, `spendReadAt`. A limit whose last-read figure is over the limit blocks in either mode, and `spend_read_at` on the exception says when that figure was read. With `closed`, a call a `BLOCK` limit covers and is not known to be over is refused with `Request blocked by Revenium enforcement rule: <name>. Its spend could not be read and REVENIUM_CB_FAIL_MODE=closed.`, for as long as the last rules read carries the mark (a failed rules read keeps the previous rules, mark included); with `open` it is judged as before. Shadow-mode and warn-only limits never refuse, a per-person limit still judges each person on their own spend, and department budgets are not refused this way.

A budget that gives each person their own number (`ownNumbersOnly`) can also arrive with no per-person reading: its `groupBreakdown` is null or left out, without `spendUnread`. With `closed`, a call that names a subscriber and that such a `BLOCK` budget covers is refused with the same message, and `threshold` is `None`; a call that names nobody goes through. The refusal lasts until a later rules read brings the per-person rows, so it can outlast one polling interval when that read fails. With `open` both go through. An empty `groupBreakdown` without `spendUnread` is not refused.

While rules reads fail, a limit stops blocking when its budget period ends. A person whose own amount is $0 is the exception: with `open` and with `closed`, they stay blocked after the period ends, with no time limit, until a rules read succeeds and no longer has them at $0. `resets_at` on that exception can then be in the past. `REVENIUM_BYPASS=true` lifts the block, along with every other limit; with `open`, so does restarting a process that has no `REVENIUM_CACHE_DIR` snapshot. With `REVENIUM_CACHE_DIR` set, the block survives a restart, and a raised amount takes effect only once a process runs long enough to complete a rules read: a script that makes one call and exits can stay blocked until another process completes one or, with `open`, the saved files are deleted (with `closed`, a process with no saved files refuses its calls until its first rules read completes). A $0 that applies to the current period only is held the same way, because the SDK cannot tell it from a lasting one: that person can stay blocked into a period in which they have money again. The block still ends with the period for a call that names the person only by subscriber id, with no email, and for a call that names nobody, made with a Member's or Department Admin's key.

### Shadow Mode

Rules with `shadowMode: true` are observe-and-log: they are skipped by `check_enforcement`. Use shadow mode on the server side to audit a rule before flipping it to enforce.

### Inspecting a Rule, Its Roster and a Person's Limits

Three read-only calls answer "why was this caller blocked, who else does this rule cover, and which limits apply to this person?" without going anywhere near the pre-call path. They talk to the server directly, none is cached, and none reads or writes the cache `check_enforcement` evaluates — so what they report is what the server holds right now.

```python
from revenium_middleware._core import (
    fetch_enforcement_rule,
    fetch_enforcement_rule_roster,
)

rule = fetch_enforcement_rule("mN3xpQz")          # one rule, or None
roster = fetch_enforcement_rule_roster("mN3xpQz")  # who it measures, or None

if roster:
    print(f"{roster['blockedCount']} over the cap, {roster['warnedCount']} warned")
    for row in roster["rows"]:
        print(f"{row['label']}: ${row['spend']} / ${row['limit']} ({row['band']})")
```

`fetch_enforcement_rule_roster` takes `page`, `size`, `search` and `band` (`BLOCKED`, `WARNED`, `UNDER`, `ALL`); the server does the filtering, sorting, banding and paging, and the band counts (`blockedCount`, `warnedCount`, `underCount` and, from API 2.30.0, `notCheckedCount`) always describe the whole roster rather than the page you asked for. From 2.30.0 each row also says in `checked` whether the rule checks it against the cap at all: a person who has left the rule's department, or a deleted department, stays on the roster with `checked` false and band `UNDER` whatever its spend, is counted in `notCheckedCount` rather than `underCount`, and is left out by `band="UNDER"` but listed by `band="ALL"`. A row's `limit` is the person's own amount when they have one. Both calls return `None` rather than raising when the team has no such compiled rule, the rule has no reading yet, or the enforcement API cannot be reached — the same fail-open posture as the rest of the circuit breaker. An empty `rule_id` raises `ValueError`.

`fetch_enforcement_coverage` asks the other way round: which limits apply to one person or one department, in enforcement order, why each applies, what blocks now, recent events and changes, and who can change them. It reads `GET /v2/api/ai/enforcement-rules/{teamId}/coverage`, served from API 2.29.0, with the same key as the rules read.

```python
from revenium_middleware._core import fetch_enforcement_coverage

person = fetch_enforcement_coverage("jane@acme.com")       # by email or subscriber id
department = fetch_enforcement_coverage(department_id="173")  # by department id

if person:
    print(person["verdict"])
    for row in person["stack"]:
        print(row)
```

Pass exactly one of `subscriber` and `department_id`, or it raises `ValueError`. `rule` names the rule a block pointed at, and the answer then says in `linkedRuleHidden` whether that rule applies but is hidden from you; `blocked_now_offset` pages a department's `blockedNow` list and is refused for a person. The answer is the server's JSON as sent. From API 2.30.0 a `stack` row's `section` reads `SHADOW` where 2.29.0 sent `REHEARSAL` (the rules with `shadowMode: true` described under Shadow Mode above), the clear option `SWITCH_TO_REHEARSAL` reads `SWITCH_TO_SHADOW`, and a cost control row carries `periodEndsAt`, when its current period ends and so when a period-only raise made now would return, plus `hardLimitUntil` and `periodEndAction` (`RESTORE_LIMIT` or `RETURN_TO_SHARED_LIMIT`) while such a raise is waiting to return, and `hardLimitAfter`, the limit it returns to, only for a pending `RESTORE_LIMIT`. It is `None` when the API refuses the question (Check limits off for the team, a person or department outside the key's scope, a department of another team), when the API predates the read, or when it cannot be reached.

`fetch_blocked_people` lists everyone a budget is blocking right now, 25 people per page, across the team or one department and its sub-departments, and `search_blocked_people` says whether the people matching a name, email or subscriber id (or the start of one) are blocked. They read `GET /v2/api/ai/enforcement-rules/{teamId}/blocked-people` and `POST .../blocked-people/search`, served from API 2.30.0 to the same keys as the roster read.

```python
from revenium_middleware._core import fetch_blocked_people, search_blocked_people

page = fetch_blocked_people(department_id="173", sort="used", direction="desc")
while page:
    for person in page["people"]:
        print(person["label"], [budget["name"] for budget in person["blockedBy"]])
    if page["nextOffset"] is None:
        break
    page = fetch_blocked_people(department_id="173", sort="used", direction="desc", offset=page["nextOffset"])

matches = search_blocked_people("jane@acme.com")  # up to 8 people, each with blocked true, false or null
```

`fetch_blocked_people` takes `offset` (pass `nextOffset` back; one page per call), `sort` (`person`, `department`, `budget`, `used`, `limit` or `resets`; by number of blocking budgets when omitted) and `direction` (`asc` or `desc`), and raises `ValueError` for a negative offset, a `department_id` that is not digits, or an unknown sort or direction, without sending anything. `search_blocked_people` sends the term only in the request body, never in the address, and the SDK never logs it; a term shorter than 2 or longer than 320 characters after trimming, or holding a control character, raises `ValueError` without sending anything. Characters are counted as the API counts them: one outside the Basic Multilingual Plane, such as most emoji, counts as two. Both return the server's JSON as sent, and `None` when the API refuses the question (Check limits not available, outside your departments, no read access), when it predates the reads, or when it cannot be reached.

These calls, and `fetch_advisory_budgets` below, run on your thread and wait out a `Retry-After` of up to 20 seconds per call. When the API asks for longer, the call returns `None` at once, and every one of them then returns `None` without sending a request until that interval has passed (at most 300 seconds). That pause is theirs alone: the background refresh of the rules the pre-call check uses keeps its own schedule.

### Reading Advisory Budgets

Notify-only per-person budgets (alerts) never block a call, so the cost-limit cache does not carry them. `fetch_advisory_budgets()` reads them on demand, like the two calls above: it sends `include=advisory` on the team-wide enforcement read, which the API serves from 2.25.0, and returns only the advisory rows.

```python
from revenium_middleware._core import fetch_advisory_budgets

budgets = fetch_advisory_budgets()  # list of advisory rows, [] if none, None on failure

for budget in budgets or []:
    print(f"{budget['name']} (reading at {budget.get('readingAt')})")
    for person in budget.get("groupBreakdown") or []:
        print(f"  {person['groupValue']}: ${person['currentValue']}")
```

Each row has `source` `ANOMALY` and `action` `NOTIFY`, groups by `SUBSCRIBER` with a per-person `groupBreakdown`, and carries `readingAt` when the current window has a reading. The call returns `[]` when the team has no advisory budgets and `None` when the enforcement API cannot be reached.

The background poller is unaffected: it keeps reading the **whole team's** rules every `REVENIUM_CB_POLL_INTERVAL_SECONDS` (default 30 s, minimum 5 s). That is deliberate. The server computes the department-budget maps team-wide and attaches them to the team-wide read, so a poll narrowed to a single rule would stop receiving them and department budgets would quietly stop blocking anyone. Narrowing is an explicit, opt-in inspection call and never the refresh.

### End-to-End Example

See [`examples/openai/openai_blocking_demo.py`](examples/openai/openai_blocking_demo.py) for a runnable end-to-end demo using a seeded budget rule.

---

## Configuration Reference

### Required Environment Variables

| Variable | Description |
|----------|-------------|
| `REVENIUM_METERING_API_KEY` | Your Revenium API key (starts with `hak_` or `rev_`) |

### Configuring After Import

The metering client is normally built from the environment when
`revenium_middleware` is first imported. If your credentials only become
available later (a secrets-vault bootstrap, framework settings hooks, import
ordering), you don't need to restart: as soon as `REVENIUM_METERING_API_KEY`
appears in the environment, the next metered call picks it up automatically.
An address set before that with `initialize_metering(base_url=...)` is kept and
used for that key.
You can also configure programmatically at any time:

```python
import revenium_middleware

revenium_middleware.initialize_metering(
    api_key="hak_your_key",                    # defaults to REVENIUM_METERING_API_KEY
    base_url="https://api.revenium.ai",        # defaults to an address kept from an earlier call, else REVENIUM_METERING_BASE_URL
)
```

`initialize_metering()` returns `True` when metering is enabled after the
call; invoke it with no arguments to re-read the environment.

An address passed while there is no valid key is kept for the first valid key,
whether that key appears in the environment or is passed in a later call without
`base_url`. Once a valid key has been accepted, a call that changes the key must
pass `base_url` again, or the environment's address or the default is used. A
call with no arguments, or with `api_key=None` and no address, drops a kept
address.

For a malformed
key it returns `False` and logs one warning, which never contains the key: your
AI calls go on, and their usage is not recorded until a valid key is set. One
exception: with spending limits on and `REVENIUM_CB_FAIL_MODE=closed`, AI calls
are refused while no limits have loaded for the current address and team.
Spending limits are not updated while the process-wide key is malformed. After
a malformed key passed to `initialize_metering()`, a key that appears in the
environment is not picked up; call `initialize_metering()` again with a valid
key; an address passed with the malformed key need not be repeated.

#### Metering Several Customers in One Process

`initialize_metering()` sets one key for the whole process. The record of a non-streamed
OpenAI (chat, Responses or embeddings), Anthropic `messages.create` (including
Claude on Bedrock through the Anthropic client), LiteLLM, Ollama or Perplexity
call is filed under the key that is current when the call returns. The
exceptions are an Anthropic `with_streaming_response` call, an async OpenAI or
Azure OpenAI `with_streaming_response` call that is not streamed, and a Perplexity
response read raw or lazily, which keep the key from when they started. Every
other record, including streamed calls, `@meter_tool` tool events, and Google
Gemini, Vertex AI, OpenAI audio, fal.ai and raw boto3 Bedrock calls, keeps the
key that was current when it started; one started while metering was off is not
recorded. A call that fails with a provider error is also filed under the key
from when it started. A call made through LangChain, CrewAI or Griptape follows
the rule of the provider client it uses, except that a LangChain call recorded
by the Revenium callback rather than by a provider client, such as
`wrap(ChatOllama(...))` without the Ollama middleware, keeps the key from when the
run started. So switching keys with
`initialize_metering()` while another thread or asyncio task still has a call
or a metered tool running can send that record under the new key.

To meter several of your own customers at once, give each thread or asyncio
task its own key with `metering_key()`:

```python
import revenium_middleware

with revenium_middleware.metering_key("hak_customer_key"):
    client.chat.completions.create(...)
```

The key applies to the usage records and tool events of calls made inside the
block, on that thread or asyncio task only: a thread started inside the block
does not inherit it, while an asyncio task created inside it does. Wrap the
thread's target with `carry_context` to carry the key.
`base_url` is optional and defaults to the address set with
`initialize_metering()` or `REVENIUM_METERING_BASE_URL`. An empty key raises
`ValueError`. A malformed key switches recording off for the block: the calls
inside go on, their usage is recorded under no key, and one warning, which never
contains the key, says so.

- A key set with `configure(api_key=...)` still wins for tool events, and those events go to the address set with `configure(metering_url=...)`, else the process-wide address, never to the block's `base_url`. Without a `configure()` key, tool events in the block go out with the block's key and the block's address together, even when the block sets no `base_url` (the block's key then goes to the process-wide address); `configure(metering_url=...)` alone does not redirect them.
- Spending caps follow the process-wide key (the environment or
  `initialize_metering()`) and `REVENIUM_TEAM_ID`, never the key of a
  `metering_key()` block. A service that sets keys only with `metering_key()`
  has no process-wide key, so it gets no spending caps, and with
  `REVENIUM_CB_FAIL_MODE=closed` every call is refused.
- Outcomes and jobs are not covered: they need a write key (`rev_sk_`).
- One customer's outage does not hold back the others' usage records or tool
  events. Delivery is paused per key and address: when Revenium keeps
  rate-limiting or failing one block's key (429 or 5xx), or its address stops
  answering, only the records under that key to that address are held back,
  and they are replayed later under their own key. Records under every other
  key, or to another address, are still sent at once, replayed from the buffer
  at the usual rate, and delivered by `flush_metering()` while that customer
  still fails (see
  [Metering Delivery and Timeouts](#metering-delivery-and-timeouts)). Two
  things stay shared. The delivery threads and replay batches: until three of
  its records in a row have failed, an address that hangs instead of refusing
  holds each thread sending one of its records, and each replay batch holding
  one, until that send gives up, as any slow address does; with the default
  timeouts that can take all of `flush_metering()`'s time (see
  [Delivery Resilience](#delivery-resilience-store-and-forward)). And the
  one store-and-forward buffer: a long outage for one customer fills it with
  that customer's records, and once it is full, the records that entered it
  first are evicted first, whichever customer they belong to.

### Metering Delivery and Timeouts

Usage records are never sent on your request path. A metered call puts its
record on a bounded in-process queue and returns at once; a fixed pool of
background threads sends queued records to Revenium. The number of threads
does not grow with traffic, so a slow or unreachable metering endpoint costs
a few idle threads and the queue's memory, never a thread per call.

| Variable | Default | What it sets |
|----------|---------|--------------|
| `REVENIUM_METERING_WORKERS` | `32` | Background threads that send records |
| `REVENIUM_METERING_QUEUE_SIZE` | `1000` | Records that can wait for a thread |
| `REVENIUM_METERING_TIMEOUT_SECONDS` | `10` | Seconds one attempt waits for a response |
| `REVENIUM_METERING_CONNECT_TIMEOUT_SECONDS` | `5` | Seconds one attempt waits for a connection |
| `REVENIUM_METERING_MAX_RETRIES` | `2` | Retries after the first attempt |

The two timeouts also apply to tool events, including those sent with
`emit_tool_event`, which are sent once without retries, and a replay from the store-and-forward buffer is a single attempt
that waits at most `REVENIUM_METERING_TIMEOUT_SECONDS`.

Each thread sends one record at a time, so the threads keep up with about one
record per thread per round trip to Revenium. The 32 default threads send
about 100 records a second at a 300 ms round trip and keep up with 30 a
second until a round trip takes about a second. Measured against a local
endpoint answering in 250 ms and 300 ms, 30 calls a second for five minutes
delivered every record within 0.35 seconds of the call, and so did 60
records a second at 250 ms (a service that sends two records per call).
From one client in Brazil to a US East Revenium API host, a request on an
open connection took 113 ms (p50) and 123 ms (p99), and one that also opened
the connection 333 ms and 462 ms;
measure from your own region before sizing for a slower path. Idle, the 32
threads cost about 1.4 MB of memory. Raise `REVENIUM_METERING_WORKERS` for a
service that meters more than 30 records a second against a slow round trip;
the queue absorbs short bursts. When the queue is full, new records go
straight to the store-and-forward buffer below instead of waiting, and
`get_buffer_stats()["total_overflowed"]` counts them; one warning marks the
start of each such episode and one, with a count, its end.

When Revenium stops answering, the threads stop waiting on each record sent
to it. This is tracked per key and address, so a service that meters several customers with
`metering_key()` keeps sending every customer's records but the failing one's.
After three records in a row under one key to one address fail with a
retryable error, that key's new records for that address go straight to the
store-and-forward buffer without being sent, and one of them every 5 seconds
is still sent to find out whether it is answering again. That record is sent
with the client's retries, so to an address that hangs it holds a thread for
about 31 seconds at the defaults (three tries of
`REVENIUM_METERING_TIMEOUT_SECONDS` plus backoff): each such address that
keeps getting records keeps about 6 of the 32 threads busy, and about 6 of them
at once take every thread, so the other customers' records wait in the queue
and overflow to the buffer. The first one it
answers resumes sending and starts replaying the buffer at once, even when the
answer refuses the record: a revoked key's 401 shows the address answering, so
that key's records are sent, refused and dropped like any refused record
instead of waiting in the buffer. A warning marks each change and names the
address's scheme, host and port and a fingerprint of the key (the first 16 hex
characters of its SHA-256), never the key, nor the address's path, which a
gateway address can carry a credential in. The SDK keeps this state for up to
1,024 key and address pairs; past that it forgets a quarter of them at once,
the least recently used pairs that are not failing first. With more than
1,024 pairs failing at once, failing pairs are forgotten too, and a forgotten
pair's records are sent and replayed as if it answered until three more
failures in a row hold it back again. Tool events from
`@meter_tool` and `report_tool_call` are not held back: `configure()` can send
them to another endpoint, so they keep being sent, and the buffer replays them
even while the AI records ahead of them are still failing.

At exit, queued records get the first share of the shutdown budget (see
[Shutdown](#shutdown)).

### Delivery Resilience (Store-and-Forward)

Metering events that still fail after the client's own retries (network
outages, 5xx, rate limiting), and the records held back while Revenium is not
answering, are not lost: they are held in a bounded in-memory buffer and
replayed automatically in the background every 30 seconds, or as soon as a
delivery succeeds again, reusing each event's original `Idempotency-Key` so
replays can never double-bill. A backlog replays 16 records at a time, about
50 a second at a 300 ms round trip next to your live traffic. Each key and
address replays on its own, for usage records and tool events alike: while one
is still failing and not yet held back, a flush tries one batch of its oldest
records (up to 16, or 32 in the exit flush), sets the rest of that key's
records aside in order, and replays the records of other keys and addresses
behind them as usual. Tool events always replay this way, since no tool
address is ever held back. While a key and address are held
back after three failures, each replay batch sends just one of their records
to find out whether they answer again, and fills the rest of the batch from
the other keys and addresses; while that record waits on an address that
hangs, the next batches keep replaying the others. However many held-back
addresses hang at once, their records never take the last 8 slots of a batch,
so the other keys' records still replay; the held-back keys left without a
slot wait, in order, for one to free, or replay as usual once a live send finds
their address answering again. Before those three
failures, and for tool events, which are never held back, a batch waits for
each of its records until its send gives up: an address that hangs holds the
next batch back for `REVENIUM_METERING_TIMEOUT_SECONDS` (10 seconds by
default), or until a `flush_metering()` runs out of time if that comes first,
once per flush, after which the flush sets that address's records aside and
replays the others. With one record of such an address held ahead of another
customer's 100, `flush_metering(5)` delivered 31 of the 100 at the default
send timeout and left the rest buffered, and all 100 in 1.1 seconds with the
send timeout at 1 second. Permanent failures
(401/403/404/422) are never buffered, and buffered events expire after 24
hours. The buffer is drained on shutdown (see below).

The buffer holds up to 20,000 events, eleven minutes of an outage at 30
records a second. A typical LiteLLM record takes about 2.3 KB in memory, so a
full buffer holds about 45 MB; with `REVENIUM_CAPTURE_PROMPTS` each record
can also carry up to 50,000 characters per captured prompt field, so lower
`REVENIUM_BUFFER_MAX_SIZE` if you capture prompts. In a five-minute outage at
30 calls a second against the defaults, all 9,000 records were held and then
delivered within two and a half minutes of Revenium answering again, while
new traffic kept flowing. When the buffer is full the oldest
events are evicted and their usage is lost: one warning marks the first
eviction, the flush thread logs how many were evicted at most once per flush
interval, and `get_metering_status().evicted_count` and
`get_buffer_stats()["total_evicted"]` count them. Inspect it programmatically:

```python
from revenium_middleware import get_buffer_stats

print(get_buffer_stats())
# {'size': 0, 'max_size': 20000, 'total_buffered': 3, 'total_replayed': 3, 'total_evicted': 0, ...}
```

### Shutdown

The SDK does not install signal handlers: SIGTERM and SIGINT reach your
application or server exactly as they would without it. When the interpreter
exits normally, including after Ctrl+C, an `atexit` hook works through three
steps against one budget of `REVENIUM_SHUTDOWN_TIMEOUT_SECONDS` (5 seconds by
default), each using whatever time the previous ones left: it waits for the
background threads to send the records still queued, builds the records that
overflowed to the store-and-forward buffer, then flushes the buffer, oldest
first, up to 32 records at a time, one attempt per record. Once a usage record or a tool event fails
in a way worth retrying (unreachable, timed out, 429 or 5xx), the flush sends
no more records of that kind under that key to that address, leaving them
unsent, and keeps sending the rest, since each can go to a different endpoint.
A batch waits for each of its records until its send gives up, except the one
record it sends to a key and address already held back after three failures,
so an address that hangs without having failed three times in a row can use
up the rest of the budget. Records still queued, being sent, unbuilt
or unsent at the end are dropped and logged once, as a warning with a count.

A process ended by SIGTERM's default action skips `atexit`, and with it that
final flush. uvicorn, and so the LiteLLM proxy, ends that way once its own
graceful shutdown has finished; serve the proxy as described in
[Restarts and shutdown](#restarts-and-shutdown) to flush within that shutdown
instead. For a script or worker with no SIGTERM handling
of its own, set `REVENIUM_INSTALL_SIGNAL_HANDLERS=1`: SIGTERM then flushes
first and ends the process the same way. A SIGTERM handler your code installed
before importing the SDK is called unchanged, and one installed afterwards
replaces the SDK's. The flush then happens only if that handler exits
normally: a handler that restores SIGTERM's default action and re-raises it,
as uvicorn does after its own shutdown, ends the process before `atexit` runs.

#### Worker processes

A `multiprocessing` child started with the fork or forkserver start method
(the Linux default) ends through `os._exit`, which skips `atexit`. The SDK
therefore also flushes a `multiprocessing.Process` child when its target
returns, with the same budget and the same warning. Both start methods fork
the child from a process that has imported the SDK, and a forked child starts
with its own metering queue, buffer and connections: it never sends records
its parent queued, and its warning counts only its own records.

Some worker shapes still need a call from you, or are not covered:

- `multiprocessing.Pool` workers flush when the worker process exits (after
  `pool.close(); pool.join()`, or at `maxtasksperchild`), not after each task.
  Leaving a `with Pool() as pool:` block calls `terminate()`, which kills the
  workers and can still lose their last records.
- A raw `os.fork()` worker, or an RQ work horse, that ends with `os._exit`
  must call `flush_metering()` at the end of each job.
- Celery's prefork pool (billiard) is not covered; call `flush_metering()` at
  the end of a task if its worker processes end that way.
- Under fork and forkserver, records made by threads still running after the
  target returns are not delivered.

```python
import revenium_middleware

def job():
    ...  # model calls
    left = revenium_middleware.flush_metering()  # waits up to REVENIUM_SHUTDOWN_TIMEOUT_SECONDS
    # left == 0: every record was sent; otherwise that many are still unsent
```

`flush_metering(timeout_seconds=None)` sends the records queued or held so
far and returns how many are still unsent. Metering carries on afterwards, so
a long-lived worker can call it after every job. A negative or non-finite
timeout raises `ValueError`.

### Optional Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `REVENIUM_METERING_BASE_URL` | `https://api.revenium.ai` | Revenium API endpoint |
| `REVENIUM_LOG_LEVEL` | `INFO` | Log level: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `REVENIUM_CAPTURE_PROMPTS` | `false` | Enable prompt capture |
| `REVENIUM_CAPTURE_ERROR_MESSAGES` | `false` | Send the exception message, redacted and capped at 2048 characters, with failed `@meter_tool` events and auto-failed `JobContext` outcomes, and cut to 255 characters (keeping its "(HTTP <status>)" ending) on the record of a failed OpenAI, Anthropic, LiteLLM, Google, Perplexity or Ollama call; off sends the exception class only (with the HTTP status for a failed call). A provider HTTP error's message (a failed AWS call's error from boto3 or langchain-aws and a langchain-mistralai HTTP error included, also when one of them is anywhere in the chain of a failed OpenAI, Anthropic, LiteLLM, Google, Perplexity or Ollama call), or on a failed LiteLLM proxy call's record the `HTTPException` a guardrail refused it with, which can quote the request, is sent only when `REVENIUM_CAPTURE_PROMPTS` is also on |
| `REVENIUM_SELECTIVE_METERING` | `false` | Only meter `@revenium_meter` decorated functions |
| `REVENIUM_OPENAI_OMIT_STREAM_OPTIONS` | `false` | Set to `true` to stop the OpenAI integration adding `stream_options` to streamed requests, for an OpenAI-compatible server that refuses the field. Streamed chat calls are still recorded, with zero tokens unless the server sends usage anyway (see [OpenAI](#openai)); streamed LangChain text-completion calls (`langchain_openai.OpenAI` and `AzureOpenAI`) send no record (see [LangChain](#langchain)). It does not reach the LiteLLM integration or Griptape's `ReveniumLiteLLMDriver` |
| `REVENIUM_TEAM_ID` | - | Team ID for cost lookups and outcome reporting (JobContext team resolution). Optional when the account has one team. Set it when the account has more than one: without it, jobs, outcomes and job-type economics go to the first team the account lists, which may not be the API key's team, and the SDK logs a warning. A future release will refuse to guess |
| `REVENIUM_ENVIRONMENT` | - | Deployment environment (auto-detects from `ENVIRONMENT`, `DEPLOYMENT_ENV`) |
| `REVENIUM_REGION` | - | Cloud region (auto-detects from `AWS_REGION`, `AZURE_REGION`, `GCP_REGION`) |
| `REVENIUM_CREDENTIAL_ALIAS` | - | Provider API key name, recorded as the subscriber's credential name on calls with no subscriber id or email |
| `REVENIUM_TRACE_TYPE` | - | Workflow category identifier |
| `REVENIUM_TRACE_NAME` | - | Human-readable trace label |
| `REVENIUM_PARENT_TRANSACTION_ID` | - | Parent transaction ID for distributed tracing |
| `REVENIUM_TRANSACTION_NAME` | - | Human-friendly operation name |
| `REVENIUM_RETRY_NUMBER` | - | Retry attempt number |
| `REVENIUM_AGENTIC_JOB_ID` | - | Agentic job instance ID attached to all completions in the process (triggers backend job auto-creation; same format rule as `JobContext`) |
| `REVENIUM_AGENTIC_JOB_NAME` | - | Human-readable agentic job name |
| `REVENIUM_AGENTIC_JOB_TYPE` | - | Agentic job type category |
| `REVENIUM_AGENTIC_JOB_VERSION` | - | Agentic job version |
| `REVENIUM_WRITE_API_KEY` | - | Primary write-scope key (`rev_sk_`) for the agentic outcomes API (report/amend/history); falls back to `REVENIUM_OUTCOME_API_KEY` (deprecated), then `REVENIUM_METERING_API_KEY` |
| `REVENIUM_OUTCOME_API_KEY` | - | Deprecated fallback name for the write-scope key; used only when `REVENIUM_WRITE_API_KEY` is unset |
| `REVENIUM_PROFITSTREAM_BASE_URL` | same address as `REVENIUM_METERING_BASE_URL` | Agentic outcomes API base URL. Only needed when outcomes live at a different address than usage. By default it follows the `REVENIUM_METERING_BASE_URL` environment variable: a trailing `/meter` is removed and a path prefix is kept. `AgenticOutcomeClient` also follows a usage address set in code with `initialize_metering(base_url=...)` or a `metering_key(..., base_url=...)` block, for its jobs and outcomes as for its usage records, unless this variable or `profitstream_base_url=` sets an outcome address, or `meter_base_url=` names an address other than the one in `REVENIUM_METERING_BASE_URL`. The job-type economics calls (`report_period_facts`, `get_job_type_economics`, `upsert_job_type_economics`, `create_baseline`, `list_baselines`) follow the address set in code the same way, unless this variable or `profitstream_base_url=` is set. `JobContext` and the job reads do not follow an address set in code. |
| `REVENIUM_BEDROCK_DISABLE` | - | Set to `1` to stop Anthropic clients being detected as Bedrock; Foundry and Google Cloud detection are unaffected. Raw boto3 calls metered with `REVENIUM_BEDROCK_TRANSPORT`, and LangChain's `ChatBedrock` and `ChatBedrockConverse`, are recorded as Bedrock |
| `REVENIUM_BEDROCK_TRANSPORT` | - | Set to `1` or `true` to meter Claude models called through a raw `boto3.client("bedrock-runtime")` (`invoke_model`, `invoke_model_with_response_stream`, `converse`, `converse_stream`); other Bedrock models are never metered this way |
| `REVENIUM_BUFFER_MAX_SIZE` | `20000` | Store-and-forward buffer capacity (oldest events evicted when full) |
| `REVENIUM_BUFFER_FLUSH_INTERVAL` | `30` | Seconds between automatic replay attempts for buffered events |
| `REVENIUM_METERING_WORKERS` | `32` | Background threads that send usage records (see [Metering Delivery and Timeouts](#metering-delivery-and-timeouts)) |
| `REVENIUM_METERING_QUEUE_SIZE` | `1000` | Usage records that can wait for a sending thread; overflow goes to the store-and-forward buffer |
| `REVENIUM_METERING_TIMEOUT_SECONDS` | `10` | Seconds one attempt to send a usage record waits for a response |
| `REVENIUM_METERING_CONNECT_TIMEOUT_SECONDS` | `5` | Seconds one attempt waits for a connection |
| `REVENIUM_METERING_MAX_RETRIES` | `2` | Retries after the first attempt before a record moves to the buffer |
| `REVENIUM_SHUTDOWN_TIMEOUT_SECONDS` | `5` | Total seconds the exit hook may spend sending queued usage records, building overflowed ones and flushing the buffer |
| `REVENIUM_INSTALL_SIGNAL_HANDLERS` | `false` | Set to `1` to flush metering before SIGTERM's default action ends the process (see [Shutdown](#shutdown)) |

On/off and mode settings ignore case and surrounding spaces or line endings; a value the SDK does not recognise keeps the default and logs one warning naming the setting. `REVENIUM_DEBUG` and `REVENIUM_BEDROCK_DISABLE` are the exceptions: they ignore surrounding spaces or line endings, but `REVENIUM_DEBUG` accepts only `true`, `1` or `yes`, `REVENIUM_BEDROCK_DISABLE` accepts only `1`, and neither logs a warning for any other value.

Per-call `usage_metadata` values take precedence over the `REVENIUM_AGENTIC_JOB_*` environment variables, and the LiteLLM proxy path sources job fields from `x-revenium-*` headers only — these process-level env fallbacks do not apply to proxied traffic.

### Provider-Specific Environment Variables

| Variable | Provider | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | OpenAI | OpenAI API key |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI | Azure endpoint URL |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI | Azure API key |
| `AZURE_OPENAI_DEPLOYMENT` | Azure OpenAI | Default deployment name |
| `ANTHROPIC_API_KEY` | Anthropic | Anthropic API key |
| `AWS_REGION` | Bedrock | AWS region for Bedrock (default: `us-east-1`) |
| `GOOGLE_API_KEY` | Google AI | Google AI SDK API key |
| `GOOGLE_CLOUD_PROJECT` | Vertex AI | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI | GCP location (default: `us-central1`) |
| `PERPLEXITY_API_KEY` | Perplexity | Perplexity API key |
| `FAL_KEY` | fal.ai | fal.ai API key |
| `LITELLM_PROXY_URL` | LiteLLM | LiteLLM proxy URL |
| `LITELLM_API_KEY` | LiteLLM | LiteLLM proxy API key |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| **Middleware not working** | Verify `REVENIUM_METERING_API_KEY` is set correctly (must start with `hak_` or `rev_`) |
| **No data in dashboard** | Enable debug logging with `REVENIUM_LOG_LEVEL=DEBUG` |
| **Import errors** | Ensure the correct extra is installed (e.g., `pip install revenium-python-sdk[openai]`) |
| **Azure: wrong model name** | Middleware auto-resolves deployment names; check with debug logging |
| **Bedrock: AccessDenied** | Ensure `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` permissions; add `bedrock:GetInferenceProfile` for application inference profile ARNs with `REVENIUM_BEDROCK_TRANSPORT=1`, or with `AnthropicBedrock` and cost controls on, and `bedrock:GetProvisionedModelThroughput` for Provisioned Throughput ARNs with `REVENIUM_BEDROCK_TRANSPORT=1` |
| **Bedrock: requests go to Anthropic** | Verify AWS credentials: `aws sts get-caller-identity` |
| **Google: embeddings show 0 tokens** | Expected on the Gemini API, which returns no embedding token count; use google-genai with `vertexai=True` (Vertex AI) for counted embeddings |
| **Google: "No module named 'vertexai'"** | Install correct extra: `pip install "revenium-python-sdk[google-vertex]"` |
| **Vertex AI: authentication errors** | Run `gcloud auth application-default login` |
| **Ollama: connection errors** | Ensure Ollama is running: `ollama serve` |
| **LangChain: provider shows "unknown"** | Ensure you're using a supported LangChain LLM class |
| **Streaming errors** | Check provider credentials; middleware auto-falls back gracefully |

**Debug mode:** Set `REVENIUM_LOG_LEVEL=DEBUG` (or `REVENIUM_DEBUG=true`, which is the same for every integration) to see detailed provider detection, routing decisions, and metering payloads, with credentials, emails and prompt or reply text redacted. Token counts, ids, model names and attribution names still print.

**Stop Bedrock detection on Anthropic clients:** Set `REVENIUM_BEDROCK_DISABLE=1` to disable Bedrock auto-detection on Anthropic clients. It does not send your calls to Anthropic directly: an `AnthropicBedrock` call still goes to AWS and is billed by AWS, but is recorded as provider `anthropic` at the Anthropic price. Foundry and Google Cloud detection are unaffected - a Foundry client is still labelled `Foundry` and a Google Cloud client `Google`. Raw boto3 calls metered with `REVENIUM_BEDROCK_TRANSPORT` and LangChain's `ChatBedrock` and `ChatBedrockConverse` are recorded as Bedrock.

**Check initialization status (Anthropic):** Use `revenium_middleware.anthropic.is_initialized()` to verify setup.

---

## Logging

This module uses Python's standard logging system. Control the log level with the `REVENIUM_LOG_LEVEL` environment variable:

```bash
# Enable debug logging
export REVENIUM_LOG_LEVEL=DEBUG

# Or when running your script
REVENIUM_LOG_LEVEL=DEBUG python your_script.py
```

Available log levels:
- `DEBUG`: Detailed debugging information (provider detection, routing decisions, metering payloads)
- `INFO`: General information (default)
- `WARNING`: Warning messages only
- `ERROR`: Error messages only
- `CRITICAL`: Critical error messages only

`REVENIUM_DEBUG=true` is the same as `REVENIUM_LOG_LEVEL=DEBUG` for every integration, and takes precedence over `REVENIUM_LOG_LEVEL`. Both are read when `revenium_middleware` is first imported; a level your application sets on the `revenium_middleware` logger afterwards takes precedence.

## Compatibility

- Python 3.8+
- Works with all supported AI provider SDKs (latest versions recommended)
- Thread-safe and production-ready for concurrent applications

## Documentation

For detailed documentation, visit [docs.revenium.io](https://docs.revenium.io)

### Server-Side Cost Controls

Cost controls (spend limits, throttling, alerts) are managed server-side in Revenium, not in this SDK. The SDK reports usage; Revenium evaluates it against your configured cost controls.

The cost-controls API endpoint is `/v2/api/ai/cost-controls`. This Python SDK does not call the endpoint directly — no SDK changes are required to use cost controls. If you manage cost controls via the Revenium API, HTTP client, or `curl`, see [docs.revenium.io](https://docs.revenium.io) for the current API reference.

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md)

## Code of Conduct

See [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md)

## Security

See [SECURITY.md](./SECURITY.md)

## License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.

## Support

For issues, feature requests, or contributions:

- **Website**: [www.revenium.ai](https://www.revenium.ai)
- **GitHub Repository**: [revenium/revenium-python-sdk](https://github.com/revenium/revenium-python-sdk)
- **Issues**: [Report bugs or request features](https://github.com/revenium/revenium-python-sdk/issues)
- **Documentation**: [docs.revenium.io](https://docs.revenium.io)
- **Email**: support@revenium.io

---

**Built by Revenium**
