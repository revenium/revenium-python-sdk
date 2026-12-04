"""
Revenium driver for LiteLLM (Tier 2 provider support).

This driver provides support for 100+ LLM providers via LiteLLM, including Google/Gemini,
Cohere, Azure OpenAI, AWS Bedrock, and many others not directly supported by Griptape.
"""
import inspect
import logging
import os
import re
import requests
import json
import unicodedata
import urllib.parse
from collections.abc import Mapping
from contextlib import closing
from typing import Dict, Any, Iterator, Optional, List, Tuple

from griptape.drivers.prompt.base_prompt_driver import BasePromptDriver
from griptape.common import DeltaMessage, TextDeltaMessageContent
from griptape.common.prompt_stack.prompt_stack import PromptStack
from griptape.common.prompt_stack.messages.message import Message
from griptape.tokenizers import BaseTokenizer, DummyTokenizer

from revenium_middleware._core.log_sanitize import sanitize_for_logging

from ._metadata import strip_revenium_auth_keys
from ._retry import stop_retrying_budget_errors

# Import LiteLLM for actual API calls
try:
    import litellm
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False
    logging.warning(
        "LiteLLM package is not installed. "
        "Install it with: pip install litellm"
    )

# Try to import OpenAI tokenizer as fallback
try:
    from griptape.tokenizers import OpenAiTokenizer
    DEFAULT_TOKENIZER_CLASS = OpenAiTokenizer
except ImportError:
    OpenAiTokenizer = None
    DEFAULT_TOKENIZER_CLASS = DummyTokenizer

# Import the Revenium middleware for LiteLLM
# Client middleware: for direct litellm.completion() calls
try:
    import revenium_middleware.litellm.client  # noqa: F401
    CLIENT_MIDDLEWARE_AVAILABLE = True
except ImportError:
    CLIENT_MIDDLEWARE_AVAILABLE = False
    
# Proxy middleware: for LiteLLM proxy server calls
try:
    import revenium_middleware.litellm.proxy  # noqa: F401
    PROXY_MIDDLEWARE_AVAILABLE = True
except ImportError:
    PROXY_MIDDLEWARE_AVAILABLE = False

# Overall middleware availability
MIDDLEWARE_AVAILABLE = CLIENT_MIDDLEWARE_AVAILABLE or PROXY_MIDDLEWARE_AVAILABLE

if not MIDDLEWARE_AVAILABLE:
    logging.warning(
        "LiteLLM middleware could not be loaded. "
        "Install it with: pip install 'revenium-python-sdk[litellm,litellm-proxy]'"
    )

logger = logging.getLogger(__name__)


def _gateway_base_url(proxy_url: Optional[str]) -> Optional[str]:
    """The gateway address without a trailing slash or a trailing /chat/completions, query kept."""
    if not proxy_url:
        return proxy_url
    address, separator, query = proxy_url.partition("?")
    address = address.rstrip("/")
    if address.endswith("/chat/completions"):
        address = address[: -len("/chat/completions")]
    return address + separator + query


def _chat_completions_url(proxy_url: Optional[str]) -> Optional[str]:
    """The address a gateway answers chat requests on, for a base address or a full one."""
    if not proxy_url:
        return proxy_url
    address, separator, query = _gateway_base_url(proxy_url).partition("?")
    return address + "/chat/completions" + separator + query


SERVER_SENT_EVENTS_ENCODING = "utf-8"

HEADER_KWARGS = frozenset({"extra_headers"})
STREAMED_AUTH_KWARGS = frozenset({"api_key"})

TokenUsage = Tuple[Optional[int], Optional[int]]


def _warn_about_tools(prompt_stack: Optional[PromptStack]) -> None:
    if getattr(prompt_stack, 'tools', None):
        logger.warning(
            "ReveniumLiteLLMDriver does not support Griptape tool calling; "
            "configured tools will not be sent to the model. Use a Tier-1 "
            "driver (OpenAI/Anthropic/Ollama) for tool support."
        )


def _raise_for_stream_error(chunk: Any, response: Any) -> None:
    """A gateway reports a failure after the stream has started as a data event carrying an error object."""
    if not isinstance(chunk, dict) or "error" not in chunk:
        return
    error = chunk["error"]
    message = error.get("message") if isinstance(error, dict) else error
    raise requests.HTTPError(f"The gateway's stream reported an error: {message}", response=response)


def _gateway_chunk_parts(chunk: Dict[str, Any]) -> Tuple[Optional[str], Optional[TokenUsage]]:
    """The text and token usage in one parsed chunk of a gateway's chat stream."""
    choices = chunk.get("choices") or []
    text = (choices[0].get("delta") or {}).get("content") if choices else None
    usage = chunk.get("usage")
    if not usage:
        return text, None
    return text, (usage.get("prompt_tokens"), usage.get("completion_tokens"))


def _litellm_chunk_parts(chunk: Any) -> Tuple[Optional[str], Optional[TokenUsage]]:
    """The text and token usage in one chunk of a litellm.completion stream."""
    choices = getattr(chunk, "choices", None)
    text = choices[0].delta.content if choices else None
    usage = getattr(chunk, "usage", None)
    if not usage:
        return text, None
    return text, (getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))


class ReveniumLiteLLMDriver(BasePromptDriver):
    """
    LiteLLM prompt driver with Revenium usage metering.
    
    This driver provides access to 100+ LLM providers through LiteLLM with
    automatic Revenium usage metering for tracking and cost monitoring.
    
    Supported providers include:
    - Google/Gemini (gemini-pro, gemini-1.5-flash, etc.)
    - Cohere (command, command-r, etc.)
    - Azure OpenAI (azure/gpt-4, etc.)
    - AWS Bedrock (bedrock/claude-v2, etc.)
    - And 100+ more via LiteLLM
    
    Proxy Support:
    - LITELLM_PROXY_URL: LiteLLM proxy server URL (e.g., http://localhost:4000/chat/completions)
    - LITELLM_API_KEY: Proxy master key or virtual key (e.g., sk-1234)
    
    Environment variables follow LiteLLM conventions:
    - GEMINI_API_KEY for Google/Gemini
    - COHERE_API_KEY for Cohere
    - AZURE_API_KEY for Azure OpenAI
    - AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY for Bedrock
    - See LiteLLM docs for complete list

    Limitations:
    - Griptape tool calling is not supported: configured tools are not sent
      to the model and tool-call responses are not parsed. Use the Tier-1
      drivers (OpenAI/Anthropic/Ollama) for tool support.
    - Through the LiteLLM proxy, subscriber.id and subscriber.email are
      forwarded from a nested subscriber object; other subscriber fields have
      no header path. A tag value that cannot travel in an HTTP header (a line
      break or control character, or text outside latin-1) is dropped with a
      warning instead of failing the call.
      A tag whose name cannot be an HTTP header name (anything but ASCII letters,
      digits, hyphens and underscores, or a key that is not a string) is
      skipped with one warning per key instead of failing the call.
    """

    def __init__(self, 
                 model: str,
                 usage_metadata: Optional[Dict[str, Any]] = None,
                 tokenizer: Optional[BaseTokenizer] = None,
                 proxy_url: Optional[str] = None,
                 proxy_api_key: Optional[str] = None,
                 proxy_timeout: float = 60,
                 **kwargs):
        """
        Initialize the Revenium LiteLLM driver.

        Args:
            model: LiteLLM model name (e.g., "gemini-pro", "cohere-command", "azure/gpt-4")
            usage_metadata: Optional metadata for Revenium tracking
            tokenizer: Optional tokenizer (defaults to DummyTokenizer)
            proxy_url: Optional LiteLLM proxy URL (overrides LITELLM_PROXY_URL env var).
                Must come from trusted, operator-controlled configuration (the proxy
                API key and prompt content are sent to it), never from end-user input.
            proxy_api_key: Optional proxy API key (overrides LITELLM_API_KEY env var)
            proxy_timeout: Request timeout in seconds for direct proxy HTTP calls (default 60)
            **kwargs: Additional keyword arguments, split by name: kwargs matching
                Griptape BasePromptDriver parameters (e.g. temperature, max_tokens,
                stream) are passed to the base driver; all other kwargs are treated
                as LiteLLM completion parameters and forwarded to LiteLLM/proxy calls
        """
        # Use a default tokenizer if none provided
        if tokenizer is None:
            if DEFAULT_TOKENIZER_CLASS is not DummyTokenizer:
                # OpenAiTokenizer requires a model parameter
                tokenizer = OpenAiTokenizer(model="gpt-3.5-turbo")  # Default model for tokenization
            else:
                tokenizer = DEFAULT_TOKENIZER_CLASS()
            
        # Partition kwargs: names accepted by Griptape's BasePromptDriver go to
        # the base constructor; everything else is a LiteLLM completion parameter.
        base_param_names = set(inspect.signature(BasePromptDriver.__init__).parameters) - {"self"}
        base_kwargs = {key: value for key, value in kwargs.items() if key in base_param_names}
        litellm_kwargs = {key: value for key, value in kwargs.items() if key not in base_param_names}

        super().__init__(model=model, tokenizer=tokenizer, **base_kwargs)
        stop_retrying_budget_errors(self)

        # Store metadata for injection into LiteLLM calls
        self.usage_metadata = usage_metadata or {}
        self._reported_unsendable_tag_names = set()

        # Store additional LiteLLM parameters
        self.litellm_kwargs = litellm_kwargs
        
        # Store proxy configuration
        self.proxy_url = proxy_url or os.getenv("LITELLM_PROXY_URL")
        if self.proxy_url:
            scheme = urllib.parse.urlparse(self.proxy_url).scheme
            if scheme not in ("http", "https"):
                raise ValueError(
                    f"Invalid proxy_url scheme '{scheme}': only http and https are supported. "
                    f"Got: {self.proxy_url}"
                )
        self.proxy_api_key = proxy_api_key or os.getenv("LITELLM_API_KEY")
        self.proxy_timeout = proxy_timeout
        
        self.proxy_base_url = _gateway_base_url(self.proxy_url)
        self.proxy_chat_completions_url = _chat_completions_url(self.proxy_url)

        # Check dependencies
        if not LITELLM_AVAILABLE:
            raise ImportError(
                "LiteLLM package is required for this driver. "
                "Install it with: pip install litellm"
            )
            
        # Check and configure appropriate middleware
        if self.proxy_url:
            if PROXY_MIDDLEWARE_AVAILABLE:
                logger.info(
                    "Using LiteLLM proxy with Revenium proxy middleware - "
                    "usage metadata will be handled by the proxy middleware."
                )
            else:
                logger.warning(
                    "LiteLLM proxy configured but revenium_middleware.litellm.proxy not available. "
                    "Usage metering may not work correctly."
                )
        else:
            if CLIENT_MIDDLEWARE_AVAILABLE:
                logger.info(
                    "Using direct LiteLLM with Revenium client middleware - "
                    "usage metadata will be injected via usage_metadata parameter."
                )
            else:
                logger.warning(
                    "Direct LiteLLM configured but revenium_middleware.litellm.client not available. "
                    "Usage metering will not be available."
                )
        
        # Log proxy configuration
        if self.proxy_url:
            logger.info(f"Initialized LiteLLM driver for model: {model} via proxy: {self.proxy_url}")
        else:
            logger.info(f"Initialized LiteLLM driver for model: {model} (direct API)")

    def try_run(self, prompt_stack: PromptStack) -> Message:
        """
        Execute the LiteLLM completion request.
        
        This method converts the Griptape prompt stack to LiteLLM format,
        makes the API call, and returns the response as a Griptape Message.
        """
        # Convert prompt stack to LiteLLM messages format
        messages = self._prompt_stack_to_litellm_messages(prompt_stack)
        
        if self.proxy_url:
            # Use direct OpenAI client for proxy calls to preserve model names
            return self._make_proxy_call(messages)
        else:
            # Use standard LiteLLM for direct provider calls
            return self._make_litellm_call(messages, prompt_stack)

    def _build_revenium_headers(self, encoding: str = "latin-1") -> Dict[str, str]:
        """
        Build x-revenium-* attribution headers from usage_metadata.

        Returns a dict containing only the x-revenium-* headers (no
        Content-Type or Authorization). Empty dict if no usage_metadata.
        Values that cannot be sent in ``encoding`` are dropped; the default is
        latin-1, the header text requests sends on both gateway calls.
        """
        metadata = strip_revenium_auth_keys(self.usage_metadata) if self.usage_metadata else {}
        tags, unsendable_keys = _attribution_tags(metadata)
        self._warn_once_about_unsendable_tag_names(unsendable_keys)
        headers: Dict[str, str] = {}
        for header, (key, value) in tags.items():
            text = _header_value(key, value, encoding)
            if text is not None:
                headers[header] = text
        return headers

    def _warn_once_about_unsendable_tag_names(self, keys: List[Any]) -> None:
        for key in keys:
            if key in self._reported_unsendable_tag_names:
                continue
            self._reported_unsendable_tag_names.add(key)
            logger.warning(f"Usage metadata key {key!r} cannot be an HTTP header name; "
                           f"it is not sent to the LiteLLM proxy")

    def _proxy_request(
        self, messages: List[Dict[str, str]], streamed: bool
    ) -> Tuple[Dict[str, str], Dict[str, Any]]:
        """
        Build the headers and JSON body of a gateway chat request.

        Authorization is attached only when a key is found, so a literal
        "Bearer None" is never sent. A caller's ``extra_headers`` travel as
        headers but never replace Content-Type, Authorization or an
        x-revenium-* header. A streamed request picks its key the way
        litellm.completion did and sends a caller's ``api_key=`` only as that
        key; an unstreamed request keeps sending ``api_key=`` in the body, as
        it always has.
        """
        api_key = self._streamed_gateway_key() if streamed else self.proxy_api_key
        excluded_kwargs = HEADER_KWARGS | (STREAMED_AUTH_KWARGS if streamed else frozenset())
        logger.debug(f"Available usage_metadata keys: {list(self.usage_metadata.keys())}")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if self.usage_metadata:
            headers.update(self._build_revenium_headers())
            logger.debug(f"Injected usage metadata via headers: {sanitize_for_logging(list(headers))}")
        else:
            logger.warning("No usage_metadata provided to proxy call")

        reserved = {name.lower() for name in headers}
        caller_headers = {
            name: value
            for name, value in (self.litellm_kwargs.get("extra_headers") or {}).items()
            if str(name).lower() not in reserved
        }

        body = {
            "model": self.model,  # Preserved exactly as specified
            "messages": messages,
            "temperature": self.temperature,
            **{key: value for key, value in self.litellm_kwargs.items() if key not in excluded_kwargs},
        }
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if streamed:
            body["stream"] = True
            caller_stream_options = self.litellm_kwargs.get("stream_options")
            body["stream_options"] = {
                "include_usage": True,
                **(caller_stream_options if isinstance(caller_stream_options, Mapping) else {}),
            }

        logger.debug(f"Making official Revenium proxy call to: {self.proxy_url}")
        logger.debug(f"Request body keys: {list(body.keys())}")
        return {**caller_headers, **headers}, body

    def _streamed_gateway_key(self) -> Optional[str]:
        """The gateway key for a streamed call: a caller's ``api_key=``, then the proxy key. A model litellm
        routes to OpenAI then falls back to litellm's own and the OpenAI key, as litellm.completion did on its
        OpenAI route; any other model never sends them, since litellm.completion sent that provider's key."""
        explicit_key = self.litellm_kwargs.get("api_key") or self.proxy_api_key
        if explicit_key or self._litellm_provider() != "openai":
            return explicit_key
        return (
            getattr(litellm, "api_key", None)
            or getattr(litellm, "openai_key", None)
            or os.getenv("OPENAI_API_KEY")
        )

    def _litellm_provider(self) -> Optional[str]:
        """The provider litellm.completion would have routed this model to, or None when it cannot place it."""
        try:
            return litellm.get_llm_provider(
                model=self.model, custom_llm_provider=self.litellm_kwargs.get("custom_llm_provider")
            )[1]
        except Exception:
            return None

    def _make_proxy_call(self, messages: List[Dict[str, str]]) -> Message:
        """
        Make API call using official Revenium LiteLLM proxy approach.

        Uses requests.post with Authorization Bearer header and x-revenium-* headers
        as documented in the official Revenium LiteLLM proxy integration guide.
        """
        try:
            logger.debug(f"Making proxy call with model: {self.model} via {self.proxy_url}")
            headers, data = self._proxy_request(messages, streamed=False)

            # Make the API call using the official approach
            response = requests.post(
                self.proxy_chat_completions_url,
                headers=headers,
                data=json.dumps(data),
                timeout=self.proxy_timeout
            )
            
            # Check for errors
            response.raise_for_status()
            
            # Parse response
            response_data = response.json()
            content = response_data['choices'][0]['message']['content']
            
            # Return as simple Message - let Griptape handle proper artifact wrapping
            return Message(
                content=content,
                role=Message.ASSISTANT_ROLE
            )
            
        except Exception as e:
            logger.error(f"Official Revenium proxy API call failed: {e}")
            raise

    def _make_litellm_call(self, messages: List[Dict[str, str]], prompt_stack: PromptStack) -> Message:
        """
        Make API call using standard LiteLLM for direct provider APIs.
        """
        # Build parameters for LiteLLM call
        params = self._build_litellm_params(prompt_stack)
        params['messages'] = messages
        
        logger.debug(f"Making LiteLLM completion call with model: {self.model}")
        
        try:
            # Make the LiteLLM API call (middleware will intercept for metering)
            response = litellm.completion(**params)
            
            # Extract response content
            content = response.choices[0].message.content
            
            # Return as simple Message - let Griptape handle proper artifact wrapping
            return Message(
                content=content,
                role=Message.ASSISTANT_ROLE
            )
            
        except Exception as e:
            logger.error(f"LiteLLM API call failed: {e}")
            raise

    def try_stream(self, prompt_stack: PromptStack) -> Iterator[DeltaMessage]:
        """
        Stream the completion as Griptape deltas: one per piece of text, and one
        carrying token usage when the stream reports it.

        Through a gateway the request is posted directly, as unstreamed calls are,
        so only the gateway records usage. Without one, litellm.completion is used
        and the LiteLLM client wrapper records usage with the caller's tags.
        """
        messages = self._prompt_stack_to_litellm_messages(prompt_stack)
        if self.proxy_url:
            _warn_about_tools(prompt_stack)
            chunks, read = self._stream_from_gateway(messages), _gateway_chunk_parts
        else:
            chunks, read = self._stream_from_litellm(messages, prompt_stack), _litellm_chunk_parts

        with closing(chunks):
            for chunk in chunks:
                text, usage = read(chunk)
                if text:
                    yield DeltaMessage(content=TextDeltaMessageContent(text))
                if usage is not None:
                    input_tokens, output_tokens = usage
                    yield DeltaMessage(usage=DeltaMessage.Usage(input_tokens=input_tokens, output_tokens=output_tokens))

    def _stream_from_gateway(self, messages: List[Dict[str, str]]) -> Iterator[Dict[str, Any]]:
        """The gateway's server-sent event chunks, parsed; the connection closes when the caller stops reading.

        Lines are split as bytes, so only CR and LF end one: decoded text would also break on U+2028,
        U+2029 and U+0085, which a gateway leaves raw inside its JSON.
        """
        headers, body = self._proxy_request(messages, streamed=True)
        logger.debug(f"Making streaming proxy call with model: {self.model} via {self.proxy_url}")
        try:
            with requests.post(
                self.proxy_chat_completions_url,
                headers=headers,
                data=json.dumps(body),
                stream=True,
                timeout=self.proxy_timeout,
            ) as response:
                response.raise_for_status()
                for raw_line in response.iter_lines():
                    line = raw_line.decode(SERVER_SENT_EVENTS_ENCODING)
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:"):].strip()
                    if payload == "[DONE]":
                        return
                    chunk = json.loads(payload)
                    _raise_for_stream_error(chunk, response)
                    yield chunk
                raise requests.HTTPError("The gateway's stream ended before [DONE]", response=response)
        except Exception as e:
            logger.error(f"Official Revenium proxy streaming call failed: {e}")
            raise

    def _stream_from_litellm(self, messages: List[Dict[str, str]], prompt_stack: PromptStack) -> Iterator[Any]:
        params = self._build_litellm_params(prompt_stack)
        params['messages'] = messages
        params['stream'] = True
        logger.debug(f"Making streaming LiteLLM completion call with model: {self.model}")
        try:
            yield from litellm.completion(**params)
        except Exception as e:
            logger.error(f"LiteLLM streaming API call failed: {e}")
            raise

    def _build_litellm_params(self, prompt_stack: PromptStack) -> Dict[str, Any]:
        """
        Build parameters for a direct LiteLLM API call (no gateway).

        Injects Revenium usage metadata for the LiteLLM client wrapper.
        """
        _warn_about_tools(prompt_stack)

        params = {
            'model': self.model,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
        }
        params.update(self.litellm_kwargs)

        # Auth keys are stripped so they never reach a provider API call.
        if CLIENT_MIDDLEWARE_AVAILABLE and self.usage_metadata:
            filtered_metadata = strip_revenium_auth_keys(self.usage_metadata)
            if filtered_metadata:
                params['usage_metadata'] = filtered_metadata
                logger.debug(f"Injected usage metadata for direct call: {list(filtered_metadata.keys())}")
        elif not CLIENT_MIDDLEWARE_AVAILABLE:
            logger.debug("Client middleware not available - no metadata injection for direct calls")

        return params

    def _prompt_stack_to_litellm_messages(self, prompt_stack: PromptStack) -> List[Dict[str, str]]:
        """
        Convert Griptape PromptStack to LiteLLM messages format.
        
        Args:
            prompt_stack: Griptape prompt stack
            
        Returns:
            List of message dictionaries for LiteLLM
        """
        messages = []
        
        for message in prompt_stack.messages:
            # Convert Griptape message to LiteLLM format
            content = self._extract_message_content(message)
            
            litellm_message = {
                'role': self._map_role(message.role),
                'content': content
            }
            messages.append(litellm_message)
            
        return messages

    def _extract_message_content(self, message: Message) -> str:
        """Extract text content from Griptape message."""
        if message.content:
            # Handle list of artifacts
            if isinstance(message.content, list):
                content_parts = []
                for item in message.content:
                    # Handle TextMessageContent objects (newer Griptape format)
                    if hasattr(item, 'artifact') and hasattr(item.artifact, 'value'):
                        value = item.artifact.value
                    # Handle direct artifacts (older format)
                    elif hasattr(item, 'value'):
                        value = item.value
                    else:
                        continue

                    if not isinstance(value, str):
                        raise ValueError(
                            f"ReveniumLiteLLMDriver supports text content only; "
                            f"got non-text content item of type "
                            f"{type(item).__name__} (value type: "
                            f"{type(value).__name__}). Multimodal content is "
                            f"not supported on this path."
                        )
                    content_parts.append(value)

                return '\n'.join(content_parts)
            # Handle single artifact
            elif hasattr(message.content, 'value'):
                value = message.content.value
                if not isinstance(value, str):
                    raise ValueError(
                        f"ReveniumLiteLLMDriver supports text content only; "
                        f"got non-text content item of type "
                        f"{type(message.content).__name__} (value type: "
                        f"{type(value).__name__}). Multimodal content is "
                        f"not supported on this path."
                    )
                return value
            # Handle string content
            else:
                return str(message.content)
        return ""

    def _map_role(self, griptape_role: str) -> str:
        """Map Griptape role to LiteLLM role."""
        role_mapping = {
            Message.SYSTEM_ROLE: 'system',
            Message.USER_ROLE: 'user', 
            Message.ASSISTANT_ROLE: 'assistant'
        }
        return role_mapping.get(griptape_role, 'user')

    def __repr__(self) -> str:
        """String representation showing LiteLLM and Revenium status."""
        proxy_status = f", proxy={self.proxy_url}" if self.proxy_url else ""
        return (f"ReveniumLiteLLMDriver(model={self.model}, "
                f"middleware_enabled={MIDDLEWARE_AVAILABLE}{proxy_status})") 


# Lower-or-digit followed by upper marks a camelCase word boundary.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
# A tag is skipped rather than cleaned into this shape: cleaning would let a
# key such as "subscriber id" forge the x-revenium-subscriber-id header.
_SENDABLE_HEADER_NAME = re.compile(r"x-revenium-[a-z0-9-]+")

# Which spelling wins when two metadata keys map to one header: a nested
# subscriber object first, then the snake_case key, then its camelCase twin.
_NESTED_SUBSCRIBER, _SNAKE_CASE, _CAMEL_CASE = range(3)
_FORWARDED_SUBSCRIBER_FIELDS = ("id", "email")


def _header_name(key: str) -> str:
    return "x-revenium-" + _CAMEL_BOUNDARY.sub("-", key).replace("_", "-").lower()


def _sendable_header_name(key: Any) -> Optional[str]:
    if not isinstance(key, str) or not key.isascii():
        return None
    header = _header_name(key)
    return header if _SENDABLE_HEADER_NAME.fullmatch(header) else None


def _key_rank(key: Any) -> int:
    return _CAMEL_CASE if isinstance(key, str) and key != key.lower() else _SNAKE_CASE


def _subscriber_tags(subscriber: Dict[str, Any]):
    dropped = sorted(set(subscriber) - set(_FORWARDED_SUBSCRIBER_FIELDS))
    if dropped:
        logger.warning(
            f"Subscriber fields {dropped} have no supported header path through the "
            f"LiteLLM proxy; only subscriber.id and subscriber.email are forwarded"
        )
    for field in _FORWARDED_SUBSCRIBER_FIELDS:
        if field in subscriber:
            yield f"subscriber_{field}", f"subscriber.{field}", subscriber[field], _NESTED_SUBSCRIBER


def _ranked_tags(metadata: Dict[str, Any]):
    for key, value in metadata.items():
        if key == "subscriber" and isinstance(value, dict):
            yield from _subscriber_tags(value)
        else:
            yield key, key, value, _key_rank(key)


def _attribution_tags(metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Any]]:
    """Header name to (metadata key, value), one entry per header, chosen by rank,
    and the metadata keys skipped because no header name can carry them."""
    chosen: Dict[str, Any] = {}
    unsendable_keys: List[Any] = []
    for name_key, key, value, rank in _ranked_tags(metadata):
        if value is None:
            continue
        header = _sendable_header_name(name_key)
        if header is None:
            unsendable_keys.append(key)
            continue
        if header not in chosen or rank < chosen[header][0]:
            chosen[header] = (rank, key, value)
    tags = {header: (key, value) for header, (_, key, value) in chosen.items()}
    return tags, unsendable_keys


def _header_value(key: str, value: Any, encoding: str) -> Optional[str]:
    """The tag value as header text, or None when no header can carry it.

    Warnings name the metadata key only: tag values can be personal data.
    """
    text = str(value).strip()
    if not text:
        return None
    if any(unicodedata.category(char) == "Cc" for char in text):
        logger.warning(f"Usage metadata '{key}' contains a line break or control character; "
                       f"it is not sent to the LiteLLM proxy")
        return None
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        logger.warning(f"Usage metadata '{key}' is not representable in an HTTP header; "
                       f"it is not sent to the LiteLLM proxy")
        return None
    return text
