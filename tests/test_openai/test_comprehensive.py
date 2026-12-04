"""
Comprehensive tests for streaming, Azure, and LangChain integrations.

Tests cover:
- Streaming chat completions with usage tracking
- Azure OpenAI provider detection and configuration
- LangChain callback handlers (sync and async)
"""

import datetime
import os
from unittest.mock import patch, MagicMock, Mock
import pytest

# Set up test environment
os.environ["OPENAI_API_KEY"] = "test-key"
os.environ["REVENIUM_METERING_API_KEY"] = "test-revenium-key"


class TestStreamingSupport:
    """Tests for streaming chat completions."""

    @pytest.fixture
    def mock_streaming_response(self):
        """Create a mock streaming response with chunks."""
        # Create mock chunks
        chunk1 = MagicMock()
        chunk1.id = "chatcmpl-test"
        chunk1.model = "gpt-4o-mini"
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta = MagicMock()
        chunk1.choices[0].delta.content = "Hello"
        chunk1.choices[0].finish_reason = None
        chunk1.usage = None
        chunk1.system_fingerprint = "fp_test"

        chunk2 = MagicMock()
        chunk2.id = "chatcmpl-test"
        chunk2.model = "gpt-4o-mini"
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta = MagicMock()
        chunk2.choices[0].delta.content = " world"
        chunk2.choices[0].finish_reason = None
        chunk2.usage = None
        chunk2.system_fingerprint = "fp_test"

        # Final chunk with usage
        final_chunk = MagicMock()
        final_chunk.id = "chatcmpl-test"
        final_chunk.model = "gpt-4o-mini"
        final_chunk.choices = [MagicMock()]
        final_chunk.choices[0].delta = MagicMock()
        final_chunk.choices[0].delta.content = None
        final_chunk.choices[0].finish_reason = "stop"

        # Use spec to prevent auto-creation of input_tokens
        final_chunk.usage = MagicMock(spec=['prompt_tokens', 'completion_tokens', 'total_tokens', 'prompt_tokens_details'])
        final_chunk.usage.prompt_tokens = 10
        final_chunk.usage.completion_tokens = 5
        final_chunk.usage.total_tokens = 15
        final_chunk.usage.prompt_tokens_details = MagicMock()
        final_chunk.usage.prompt_tokens_details.cached_tokens = 0
        final_chunk.system_fingerprint = "fp_test"

        return [chunk1, chunk2, final_chunk]

    @pytest.fixture
    def mock_streaming_response_no_content(self):
        """Create a mock streaming response with only usage chunk (edge case)."""
        # Only final usage chunk, no content chunks
        final_chunk = MagicMock()
        final_chunk.id = "chatcmpl-test"
        final_chunk.model = "gpt-4o-mini"
        final_chunk.choices = []

        # Use spec to prevent auto-creation of input_tokens
        final_chunk.usage = MagicMock(spec=['prompt_tokens', 'completion_tokens', 'total_tokens', 'prompt_tokens_details'])
        final_chunk.usage.prompt_tokens = 10
        final_chunk.usage.completion_tokens = 0
        final_chunk.usage.total_tokens = 10
        final_chunk.usage.prompt_tokens_details = MagicMock()
        final_chunk.usage.prompt_tokens_details.cached_tokens = 0
        final_chunk.system_fingerprint = "fp_test"

        return [final_chunk]

    @pytest.mark.skip(reason="Integration test - async metering calls are complex to mock")
    @patch('revenium_middleware.openai.middleware.client')
    def test_streaming_with_chunks_and_usage(self, mock_client, mock_streaming_response):
        """Test streaming response with content chunks and final usage chunk."""
        from revenium_middleware.openai.middleware import handle_streaming_response

        # Mock the Revenium client to avoid real API calls
        mock_result = MagicMock()
        mock_result.id = 'completion-123'
        mock_client.ai.create_completion.return_value = mock_result

        request_time = datetime.datetime.now(datetime.timezone.utc)
        usage_metadata = {"trace_id": "stream-test-001"}

        # Create a mock stream object
        mock_stream = MagicMock()
        mock_stream.__iter__ = MagicMock(return_value=iter(mock_streaming_response))

        # Wrap and consume the stream
        wrapped_stream = handle_streaming_response(
            mock_stream,
            request_time,
            usage_metadata,
            client_instance=None
        )

        # Consume all chunks
        chunks = list(wrapped_stream)

        # Verify we got all chunks
        assert len(chunks) == 3

        # Verify Revenium client was called (logging happened)
        assert mock_client.ai.create_completion.called

    @pytest.mark.skip(reason="Integration test - async metering calls are complex to mock")
    @patch('revenium_middleware.openai.middleware.client')
    def test_streaming_edge_case_usage_only(self, mock_client, mock_streaming_response_no_content):
        """Test streaming response with only usage chunk (no content chunks)."""
        from revenium_middleware.openai.middleware import handle_streaming_response

        # Mock the Revenium client to avoid real API calls
        mock_result = MagicMock()
        mock_result.id = 'completion-456'
        mock_client.ai.create_completion.return_value = mock_result

        request_time = datetime.datetime.now(datetime.timezone.utc)
        usage_metadata = {"trace_id": "stream-edge-001"}

        mock_stream = MagicMock()
        mock_stream.__iter__ = MagicMock(return_value=iter(mock_streaming_response_no_content))

        wrapped_stream = handle_streaming_response(
            mock_stream,
            request_time,
            usage_metadata,
            client_instance=None
        )

        # Consume all chunks
        chunks = list(wrapped_stream)

        # Verify we got the usage chunk
        assert len(chunks) == 1

        # Verify logging was still called (this is the fix for the edge case bug)
        assert mock_client.ai.create_completion.called


class TestAzureOpenAISupport:
    """Tests for Azure OpenAI provider detection and configuration."""

    @pytest.fixture(autouse=True)
    def reset_azure_config(self):
        """Reset Azure config before each test."""
        from revenium_middleware.openai.azure_config import reset_azure_config
        from revenium_middleware.openai.provider import reset_provider_cache
        reset_azure_config()
        reset_provider_cache()
        yield
        reset_azure_config()
        reset_provider_cache()

    def test_azure_provider_detection_by_client_type(self):
        """Test Azure detection via AzureOpenAI client type."""
        from revenium_middleware.openai.provider import detect_provider, Provider

        # Mock Azure client
        mock_azure_client = MagicMock()
        mock_azure_client.__class__.__name__ = "AzureOpenAI"

        provider = detect_provider(client=mock_azure_client)
        assert provider == Provider.AZURE_OPENAI

    def test_azure_provider_detection_by_url(self):
        """Test Azure detection via URL substring."""
        from revenium_middleware.openai.provider import detect_provider, Provider

        provider = detect_provider(base_url="https://my-resource.openai.azure.com/")
        assert provider == Provider.AZURE_OPENAI

    def test_openai_provider_detection(self):
        """Test standard OpenAI detection."""
        from revenium_middleware.openai.provider import detect_provider, Provider

        mock_openai_client = MagicMock()
        mock_openai_client.__class__.__name__ = "OpenAI"

        provider = detect_provider(client=mock_openai_client)
        assert provider == Provider.OPENAI

    def test_azure_config_validation_complete(self):
        """Test Azure config validation with complete configuration."""
        from revenium_middleware.openai.azure_config import AzureConfig

        with patch.dict(os.environ, {
            'AZURE_OPENAI_ENDPOINT': 'https://test.openai.azure.com',
            'AZURE_OPENAI_DEPLOYMENT': 'gpt-4',
            'AZURE_OPENAI_API_VERSION': '2024-10-21',
            'AZURE_OPENAI_API_KEY': 'test-key'
        }):
            config = AzureConfig()
            assert config.is_valid()
            assert config.validate_deployment()

    def test_azure_config_validation_missing_endpoint(self):
        """Test Azure config validation with missing endpoint."""
        from revenium_middleware.openai.azure_config import AzureConfig

        with patch.dict(os.environ, {}, clear=True):
            config = AzureConfig()
            assert not config.is_valid()

    def test_azure_config_headers(self):
        """Test Azure config header generation."""
        from revenium_middleware.openai.azure_config import AzureConfig

        with patch.dict(os.environ, {
            'AZURE_OPENAI_ENDPOINT': 'https://test.openai.azure.com',
            'AZURE_OPENAI_API_KEY': 'test-api-key'
        }):
            config = AzureConfig()
            headers = config.get_headers()
            assert headers['api-key'] == 'test-api-key'

    @pytest.mark.skip(reason="Integration test - requires full OpenAI SDK setup")
    @patch('revenium_middleware.client')
    @patch('revenium_middleware.openai.middleware.get_azure_config')
    def test_azure_config_validation_in_middleware(self, mock_get_config, mock_client):
        """Test that Azure config is validated in middleware."""
        from revenium_middleware.openai.middleware import create_wrapper

        # Mock Azure config
        mock_config = MagicMock()
        mock_config.is_valid.return_value = True
        mock_config.to_dict.return_value = {'endpoint': 'test', 'is_valid': True}
        mock_config.validate_deployment.return_value = True
        mock_get_config.return_value = mock_config

        # Mock Azure client
        mock_instance = MagicMock()
        mock_instance._client = MagicMock()
        mock_instance._client.__class__.__name__ = "AzureOpenAI"

        # Mock wrapped function - needs to accept *args, **kwargs
        def mock_wrapped_func(*args, **kwargs):
            mock_response = MagicMock()
            # Use spec to prevent auto-creation of input_tokens
            mock_response.usage = MagicMock(spec=['prompt_tokens', 'completion_tokens', 'total_tokens', 'prompt_tokens_details'])
            mock_response.usage.prompt_tokens = 10
            mock_response.usage.completion_tokens = 5
            mock_response.usage.total_tokens = 15
            mock_response.usage.prompt_tokens_details = MagicMock()
            mock_response.usage.prompt_tokens_details.cached_tokens = 0
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].finish_reason = "stop"
            mock_response.model = "gpt-4"
            return mock_response

        # Call wrapper
        kwargs = {
            "messages": [{"role": "user", "content": "test"}],
            "model": "gpt-4"
        }

        with patch('revenium_middleware.openai.middleware.detect_provider') as mock_detect:
            from revenium_middleware.openai.provider import Provider
            mock_detect.return_value = Provider.AZURE_OPENAI

            create_wrapper(mock_wrapped_func, mock_instance, [], kwargs)

        # Verify Azure config was checked
        assert mock_get_config.called
        assert mock_config.is_valid.called


def _chat_response_reporting(model):
    from types import SimpleNamespace
    usage = SimpleNamespace(
        prompt_tokens=11,
        completion_tokens=5,
        total_tokens=16,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    return SimpleNamespace(
        id="chatcmpl-model-name-test",
        model=model,
        usage=usage,
        choices=[SimpleNamespace(finish_reason="stop")],
        system_fingerprint=None,
    )


def _usage_data_for(client, model):
    from revenium_middleware.openai.middleware import OperationType, extract_usage_data
    usage_data, _ = extract_usage_data(
        _chat_response_reporting(model),
        OperationType.CHAT,
        "2026-10-08T12:00:00Z",
        "2026-10-08T12:00:01Z",
        1000,
        client_instance=client,
    )
    return usage_data


class AzureOpenAI:
    base_url = "https://example.openai.azure.com/"


class OpenAI:
    def __init__(self, base_url="https://api.openai.com/v1"):
        self.base_url = base_url


class TestAzureModelNameResolution:
    """BACK-3987: Azure records keep the model id Azure reports."""

    @pytest.fixture(autouse=True)
    def clear_azure_model_cache(self):
        from revenium_middleware.openai.azure_model_resolver import clear_model_cache
        clear_model_cache()
        yield
        clear_model_cache()

    @pytest.mark.parametrize("model", [
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-4.1-nano-2025-04-14",
        "o4-mini",
        "o4-mini-2025-04-16",
        "gpt-4o-2024-08-06",
    ])
    def test_azure_records_the_model_azure_reports(self, model):
        usage_data = _usage_data_for(AzureOpenAI(), model)

        assert usage_data["model"] == model
        assert usage_data["provider"] == "Azure"

    @pytest.mark.parametrize("deployment_name, expected", [
        ("my-gpt4-dev", "gpt-4"),
        ("gpt41-prod", "gpt-4.1"),
        ("prod-gpt-4.1-mini", "gpt-4.1-mini"),
        ("gpt-4.1-mini-v2", "gpt-4.1-mini"),
        ("GPT-4.1-Mini", "gpt-4.1-mini"),
        ("my-o4-mini", "o4-mini"),
        ("o4mini-prod", "o4-mini"),
        ("sql-proto4", "sql-proto4"),
        ("gpt-4-1106-preview", "gpt-4-1106-preview"),
        ("gpt-4-vision", "gpt-4-vision-preview"),
        ("gpt-4-mini", "gpt-4"),
        ("gpt-4-32k-0613", "gpt-4-32k-0613"),
        ("gpt-4o-mini-realtime-preview-2024-12-17", "gpt-4o-mini-realtime-preview-2024-12-17"),
        ("gpt-35-turbo", "gpt-3.5-turbo"),
        ("prod-gpt-4o-search-preview", "gpt-4o-search-preview"),
        ("prod-gpt-4o-audio-preview", "gpt-4o-audio-preview"),
        ("prod-gpt-4o-mini-search-preview", "gpt-4o-mini-search-preview"),
        ("prod-o1-preview", "o1-preview"),
        ("prod-o3-deep-research", "o3-deep-research"),
        ("my-o3-deep-research-2025-06-26", "o3-deep-research"),
        ("prod-o4-mini-deep-research", "o4-mini-deep-research"),
        ("prod-o4", "prod-o4"),
        ("acme-o2-chat", "acme-o2-chat"),
        ("prod-gpt-4-0613", "gpt-4"),
        ("prod-gpt-4-32k-0613", "gpt-4-32k"),
        ("prod-gpt-4-5", "gpt-4.5-preview"),
        ("gpt-45-preview", "gpt-4.5-preview"),
        ("prod-gpt-4.5-preview", "gpt-4.5-preview"),
        ("acme-prod-gpt-4o", "gpt-4o"),
        ("acme-prod-chat", "acme-prod-chat"),
        ("gpt-4o-prod-mini", "gpt-4o-mini"),
        ("prod-gpt4o-search-preview", "gpt-4o-search-preview"),
        ("prod-o4mini-deep-research", "o4-mini-deep-research"),
    ])
    def test_azure_custom_deployment_names_map_to_their_family(self, deployment_name, expected):
        from revenium_middleware.openai.azure_model_resolver import resolve_azure_model_name

        assert resolve_azure_model_name(deployment_name) == expected

    def test_azure_unrecognised_deployment_is_sent_as_named_under_provider_azure(self):
        usage_data = _usage_data_for(AzureOpenAI(), "acme-prod-chat")

        assert usage_data["model"] == "acme-prod-chat"
        assert usage_data["provider"] == "Azure"

    def test_direct_openai_model_name_is_untouched(self):
        usage_data = _usage_data_for(OpenAI(), "gpt-4.1-nano-2025-04-14")

        assert usage_data["model"] == "gpt-4.1-nano-2025-04-14"
        assert usage_data["provider"] == "OPENAI"


class TestLangChainIntegration:
    """Tests for LangChain integration."""

    @pytest.fixture
    def mock_langchain_llm(self):
        """Create a mock LangChain LLM."""
        mock_llm = MagicMock()
        mock_llm.callbacks = []
        return mock_llm

    def test_wrap_function_exists(self):
        """Test that wrap function is exported."""
        try:
            from revenium_middleware.openai.langchain import wrap
            assert callable(wrap)
        except ImportError:
            pytest.skip("LangChain not installed")

    def test_attach_to_function_exists(self):
        """Test that attach_to function is exported."""
        try:
            from revenium_middleware.openai.langchain import attach_to
            assert callable(attach_to)
        except ImportError:
            pytest.skip("LangChain not installed")

    def test_wrap_adds_callback_handler(self, mock_langchain_llm):
        """Test that wrap() adds callback handler to LLM."""
        try:
            from revenium_middleware.openai.langchain import wrap
        except ImportError:
            pytest.skip("LangChain not installed")

        wrapped_llm = wrap(mock_langchain_llm)

        # Verify callback was added
        assert len(wrapped_llm.callbacks) == 1

    def test_wrap_with_metadata(self, mock_langchain_llm):
        """Test that wrap() accepts usage_metadata."""
        try:
            from revenium_middleware.openai.langchain import wrap
        except ImportError:
            pytest.skip("LangChain not installed")

        metadata = {
            "trace_id": "langchain-test-001",
            "task_type": "qa",
            "subscriber": {"id": "user-123"}
        }

        wrapped_llm = wrap(mock_langchain_llm, usage_metadata=metadata)

        # Verify LLM was wrapped
        assert wrapped_llm is not None


class TestProviderMetadata:
    """Tests for provider metadata generation."""

    def test_openai_provider_metadata(self):
        """Test OpenAI provider metadata."""
        from revenium_middleware.openai.provider import Provider, get_provider_metadata

        metadata = get_provider_metadata(Provider.OPENAI)
        assert metadata['provider'] == 'OPENAI'
        assert metadata['model_source'] == 'OPENAI'

    def test_azure_provider_metadata(self):
        """Test Azure OpenAI provider metadata."""
        from revenium_middleware.openai.provider import Provider, get_provider_metadata

        metadata = get_provider_metadata(Provider.AZURE_OPENAI)
        assert metadata['provider'] == 'Azure'
        assert metadata['model_source'] == 'OPENAI'

    def test_xai_base_url_is_recorded_as_xai(self):
        usage_data = _usage_data_for(OpenAI("https://api.x.ai/v1"), "grok-4.20-0309-non-reasoning")

        assert usage_data["provider"] == "XAI"
        assert usage_data["model_source"] == "XAI"

    def test_real_openai_client_pointed_at_xai_is_detected_as_xai(self):
        import openai
        from revenium_middleware.openai.provider import detect_provider

        client = openai.OpenAI(base_url="https://api.x.ai/v1", api_key="test")

        assert detect_provider(client=client).name == "XAI"

    @pytest.mark.parametrize("base_url", [
        "https://max.aiproxy.example/v1",
        "https://evil-x.ai/v1",
        "https://x.ai.evil.com/v1",
        "https://api.openai.com/v1",
    ])
    def test_lookalike_host_stays_openai(self, base_url):
        from revenium_middleware.openai.provider import detect_provider, Provider

        assert detect_provider(base_url=base_url) == Provider.OPENAI
        assert detect_provider(client=OpenAI(base_url)) == Provider.OPENAI

    def test_azure_client_is_never_relabelled(self):
        from revenium_middleware.openai.provider import detect_provider, Provider

        class AzureOpenAI:
            base_url = "https://api.x.ai/v1"

        assert detect_provider(client=AzureOpenAI()) == Provider.AZURE_OPENAI


class TestMetadataStructure:
    """Tests for nested subscriber metadata structure."""

    @pytest.mark.skip(reason="Integration test - requires full OpenAI SDK setup")
    @patch('revenium_middleware.client')
    def test_nested_subscriber_metadata(self, mock_client):
        """Test that nested subscriber structure is properly passed through."""
        from revenium_middleware.openai.middleware import create_wrapper

        mock_instance = MagicMock()
        mock_instance._client = MagicMock()

        # Mock wrapped function - needs to accept *args, **kwargs
        def mock_wrapped_func(*args, **kwargs):
            mock_response = MagicMock()
            # Use spec to prevent auto-creation of input_tokens
            mock_response.usage = MagicMock(spec=['prompt_tokens', 'completion_tokens', 'total_tokens', 'prompt_tokens_details'])
            mock_response.usage.prompt_tokens = 10
            mock_response.usage.completion_tokens = 5
            mock_response.usage.total_tokens = 15
            mock_response.usage.prompt_tokens_details = MagicMock()
            mock_response.usage.prompt_tokens_details.cached_tokens = 0
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].finish_reason = "stop"
            mock_response.model = "gpt-4o-mini"
            return mock_response

        # Use nested subscriber structure
        kwargs = {
            "messages": [{"role": "user", "content": "test"}],
            "model": "gpt-4o-mini",
            "usage_metadata": {
                "subscriber": {
                    "id": "user-123",
                    "email": "user@example.com",
                    "credential": {
                        "name": "api-key-1",
                        "value": "key-value"
                    }
                },
                "organization_id": "org-456",
                "trace_id": "trace-789"
            }
        }

        # Mock the Revenium client
        mock_client.ai.create_completion.return_value = {'status': 'success'}

        create_wrapper(mock_wrapped_func, mock_instance, [], kwargs)

        # Verify Revenium client was called
        assert mock_client.ai.create_completion.called

        # Verify nested structure was passed
        call_kwargs = mock_client.ai.create_completion.call_args[1]
        assert 'subscriber' in call_kwargs
        # Subscriber should be a dict with nested structure
        if isinstance(call_kwargs['subscriber'], dict):
            assert call_kwargs['subscriber']['id'] == 'user-123'
