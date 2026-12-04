"""Tests for the Revenium LiteLLM Griptape driver."""
import logging
import re

import pytest

pytest.importorskip("griptape")


def test_module_imports():
    """The driver module must import even when litellm is not installed."""
    import revenium_middleware.griptape.litellm_driver  # noqa: F401


def test_build_revenium_headers():
    """_build_revenium_headers returns x-revenium-* headers only (no Authorization)."""
    from revenium_middleware.griptape.litellm_driver import ReveniumLiteLLMDriver

    # Bypass __init__ so the test works without litellm installed
    driver = ReveniumLiteLLMDriver.__new__(ReveniumLiteLLMDriver)
    driver.usage_metadata = {
        "trace_id": "trace-123",
        "task_type": "unit-test",
        "subscriber": {"id": "sub-1", "email": "user@example.com"},
    }

    headers = driver._build_revenium_headers()

    assert headers["x-revenium-trace-id"] == "trace-123"
    assert headers["x-revenium-task-type"] == "unit-test"
    # Nested subscriber dict is flattened to the headers the proxy
    # middleware actually reads.
    assert headers["x-revenium-subscriber-id"] == "sub-1"
    assert headers["x-revenium-subscriber-email"] == "user@example.com"
    assert "x-revenium-subscriber" not in headers
    # Only x-revenium-* headers, never credentials
    assert "Authorization" not in headers
    assert all(key.startswith("x-revenium-") for key in headers)


def test_build_revenium_headers_empty_metadata():
    """No usage_metadata yields an empty header dict."""
    from revenium_middleware.griptape.litellm_driver import ReveniumLiteLLMDriver

    driver = ReveniumLiteLLMDriver.__new__(ReveniumLiteLLMDriver)
    driver.usage_metadata = {}

    assert driver._build_revenium_headers() == {}


def _make_driver(monkeypatch, **kwargs):
    """Construct a driver even without litellm installed (init guards on the flag)."""
    import revenium_middleware.griptape.litellm_driver as driver_module

    monkeypatch.setattr(driver_module, "LITELLM_AVAILABLE", True)
    return driver_module.ReveniumLiteLLMDriver(**kwargs)


def test_litellm_only_kwarg_routed_to_litellm_kwargs(monkeypatch):
    """A LiteLLM-only kwarg must not reach BasePromptDriver.__init__ (no TypeError)
    and must be stored for LiteLLM/proxy requests."""
    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        api_version="2024-01-01",
    )

    assert driver.litellm_kwargs == {"api_version": "2024-01-01"}


def test_base_driver_kwarg_not_leaked_into_litellm_kwargs(monkeypatch):
    """A Griptape base-driver kwarg goes to the base driver only, not to LiteLLM params."""
    import inspect

    from griptape.drivers.prompt.base_prompt_driver import BasePromptDriver

    # Guard: `stream` must actually be a BasePromptDriver constructor parameter.
    assert "stream" in inspect.signature(BasePromptDriver.__init__).parameters

    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        stream=True,
    )

    assert "stream" not in driver.litellm_kwargs
    assert driver.stream is True


@pytest.mark.parametrize(
    "proxy_url",
    [
        "ftp://example.com/chat/completions",
        "proxy.internal/chat",  # schemeless
        "ws://proxy.internal",
    ],
)
def test_invalid_proxy_url_scheme_raises(monkeypatch, proxy_url):
    """A proxy_url without an http(s) scheme is rejected at construction time."""
    with pytest.raises(ValueError):
        _make_driver(
            monkeypatch,
            model="gemini/gemini-1.5-flash",
            proxy_url=proxy_url,
        )


def test_https_proxy_url_accepted(monkeypatch):
    """An https proxy_url is accepted and the base URL strips /chat/completions."""
    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
    )

    assert driver.proxy_base_url == "https://proxy.internal"


def test_mixed_case_https_proxy_url_accepted(monkeypatch):
    """urllib.parse.urlparse lowercases the scheme, so HTTPS:// is accepted."""
    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="HTTPS://proxy.internal/chat/completions",
    )

    assert driver.proxy_base_url == "HTTPS://proxy.internal"


class _StubResponse:
    """Minimal stand-in for requests.Response as consumed by _make_proxy_call."""

    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": "stub reply"}}]}


def _patch_requests_post(monkeypatch):
    """Replace requests.post in the driver module's namespace, capturing kwargs."""
    import revenium_middleware.griptape.litellm_driver as driver_module

    captured = {}

    def fake_post(url, headers=None, data=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["data"] = data
        captured["timeout"] = timeout
        return _StubResponse()

    monkeypatch.setattr(driver_module.requests, "post", fake_post)
    return captured


def test_proxy_call_omits_authorization_without_key(monkeypatch):
    """Without a proxy API key, no Authorization header (not 'Bearer None'), even with an OpenAI key set."""
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    captured = _patch_requests_post(monkeypatch)

    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
    )
    message = driver._make_proxy_call([{"role": "user", "content": "hi"}])

    assert "Authorization" not in captured["headers"]
    assert message.to_text() == "stub reply"


def test_proxy_call_sends_bearer_with_key(monkeypatch):
    """With a proxy API key, the Authorization header carries the bearer token."""
    captured = _patch_requests_post(monkeypatch)

    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
        proxy_api_key="sk-1",
    )
    driver._make_proxy_call([{"role": "user", "content": "hi"}])

    assert captured["headers"]["Authorization"] == "Bearer sk-1"


def test_proxy_call_omits_null_max_tokens(monkeypatch):
    """max_tokens is omitted from the body when left unset (None)."""
    import json

    captured = _patch_requests_post(monkeypatch)

    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
    )
    assert driver.max_tokens is None
    driver._make_proxy_call([{"role": "user", "content": "hi"}])

    body = json.loads(captured["data"])
    assert "max_tokens" not in body


def test_proxy_call_includes_max_tokens_when_set(monkeypatch):
    """max_tokens is included in the body when explicitly set."""
    import json

    captured = _patch_requests_post(monkeypatch)

    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
        max_tokens=128,
    )
    driver._make_proxy_call([{"role": "user", "content": "hi"}])

    body = json.loads(captured["data"])
    assert body["max_tokens"] == 128


def test_litellm_params_strip_auth_keys(monkeypatch):
    """Revenium auth keys never reach the usage_metadata sent to LiteLLM."""
    import revenium_middleware.griptape.litellm_driver as driver_module

    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    monkeypatch.setattr(driver_module, "CLIENT_MIDDLEWARE_AVAILABLE", True)

    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        usage_metadata={"trace_id": "t", "revenium_api_key": "secret"},
    )

    params = driver._build_litellm_params(None)

    assert params["usage_metadata"] == {"trace_id": "t"}


def test_revenium_headers_strip_auth_keys(monkeypatch):
    """Revenium auth keys are never turned into x-revenium-* headers."""
    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        usage_metadata={"trace_id": "t", "revenium_api_key": "secret"},
    )

    headers = driver._build_revenium_headers()

    assert headers == {"x-revenium-trace-id": "t"}
    assert "x-revenium-revenium-api-key" not in headers
    assert "secret" not in str(headers)


def test_proxy_call_redacts_authorization_in_logs(monkeypatch, caplog):
    """DEBUG logs never contain the proxy API key; Authorization and the subscriber email are redacted."""
    import logging

    captured = _patch_requests_post(monkeypatch)

    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
        proxy_api_key="sk-secret-123",
        usage_metadata={"trace_id": "t", "subscriber": {"id": "jane@example.com"}},
    )

    with caplog.at_level(
        logging.DEBUG, logger="revenium_middleware.griptape.litellm_driver"
    ):
        driver._make_proxy_call([{"role": "user", "content": "hi"}])

    # The key is still sent on the wire...
    assert captured["headers"]["Authorization"] == "Bearer sk-secret-123"
    # ...but never appears in logs.
    assert "sk-secret-123" not in caplog.text
    assert "'Authorization'" in caplog.text
    assert "Injected usage metadata via headers" in caplog.text
    assert "Bearer" not in caplog.text
    assert captured["headers"]["x-revenium-subscriber-id"] == "jane@example.com"
    assert "jane@example.com" not in caplog.text


class _StubArtifact:
    """Minimal artifact stub with a .value attribute."""

    def __init__(self, value):
        self.value = value


class _StubContentItem:
    """Minimal TextMessageContent-style stub (.artifact.value shape)."""

    def __init__(self, value):
        self.artifact = _StubArtifact(value)


class _StubMessage:
    """Minimal Griptape message stub with a list-of-content-items shape."""

    def __init__(self, items):
        self.content = items


def test_extract_message_content_rejects_non_text(monkeypatch):
    """Non-text (e.g. bytes) content raises a clear ValueError, not a TypeError."""
    driver = _make_driver(monkeypatch, model="gemini/gemini-1.5-flash")

    message = _StubMessage([_StubContentItem(b"\x89PNG fake image bytes")])

    with pytest.raises(ValueError, match="text content only"):
        driver._extract_message_content(message)


def test_extract_message_content_joins_text(monkeypatch):
    """Multiple text content items are joined with a newline."""
    driver = _make_driver(monkeypatch, model="gemini/gemini-1.5-flash")

    message = _StubMessage([_StubContentItem("hello"), _StubContentItem("world")])

    assert driver._extract_message_content(message) == "hello\nworld"


def test_revenium_headers_flatten_subscriber_id_and_email(monkeypatch):
    """A nested subscriber object becomes the flat headers the proxy middleware reads."""
    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        usage_metadata={"subscriber": {"id": "user-123", "email": "u@example.com", "credential": "c"}},
    )

    headers = driver._build_revenium_headers()

    assert headers == {"x-revenium-subscriber-id": "user-123", "x-revenium-subscriber-email": "u@example.com"}
    assert "x-revenium-subscriber" not in headers


PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
DRIVER_LOGGER = "revenium_middleware.griptape.litellm_driver"


def _lowercased(headers):
    return {key.lower(): value for key, value in headers.items()}


def _revenium_headers_sent(captured):
    return {key: value for key, value in _lowercased(captured["headers"]).items() if key.startswith("x-revenium-")}


def _user_stack():
    from griptape.common import PromptStack

    stack = PromptStack()
    stack.add_user_message("hi")
    return stack


class _ProxyStub:
    """A real HTTP server on localhost that answers like the LiteLLM proxy and records request headers."""

    def __init__(self):
        import http.server
        import json
        import threading

        received = self.received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                received.append({key.lower(): value for key, value in self.headers.items()})
                body = json.dumps({"choices": [{"message": {"content": "stub reply"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/chat/completions"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def proxy_stub(monkeypatch):
    for name in PROXY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    stub = _ProxyStub()
    yield stub
    stub.close()


def test_proxy_headers_use_names_the_proxy_reads(monkeypatch):
    """camelCase keys and the nested subscriber email reach the header names the proxy reads."""
    captured = _patch_requests_post(monkeypatch)
    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
        usage_metadata={
            "traceId": "t-1", "taskType": "triage", "agenticJobId": "job-1", "organizationName": "Acme",
            "subscriber": {"id": "u-1", "email": "dev@example.com"},
        },
    )

    driver._make_proxy_call([{"role": "user", "content": "hi"}])

    assert _revenium_headers_sent(captured) == {
        "x-revenium-trace-id": "t-1",
        "x-revenium-task-type": "triage",
        "x-revenium-agentic-job-id": "job-1",
        "x-revenium-organization-name": "Acme",
        "x-revenium-subscriber-id": "u-1",
        "x-revenium-subscriber-email": "dev@example.com",
    }


@pytest.mark.parametrize("metadata,expected", [
    pytest.param({"trace_id": "snake", "traceId": "camel"}, {"x-revenium-trace-id": "snake"}, id="snake-first"),
    pytest.param({"traceId": "camel", "trace_id": "snake"}, {"x-revenium-trace-id": "snake"}, id="camel-first"),
    pytest.param({"subscriber": {"email": "nested@example.com"}, "subscriber_email": "flat@example.com"},
                 {"x-revenium-subscriber-email": "nested@example.com"}, id="nested-subscriber-first"),
    pytest.param({"subscriberEmail": "flat@example.com", "subscriber": {"email": "nested@example.com"}},
                 {"x-revenium-subscriber-email": "nested@example.com"}, id="flat-subscriber-first"),
])
def test_proxy_headers_collision_rules(monkeypatch, metadata, expected):
    """Two spellings of one tag produce one header, chosen by rule rather than by dict order."""
    driver = _make_driver(monkeypatch, model="gemini/gemini-1.5-flash", usage_metadata=metadata)

    assert _lowercased(driver._build_revenium_headers()) == expected


UNSENDABLE_TAGS = [
    pytest.param({"organization_name": "株式会社"}, "x-revenium-organization-name", None, id="non-latin"),
    pytest.param({"trace_id": "t-1\n"}, "x-revenium-trace-id", "t-1", id="trailing-newline"),
    pytest.param({"task_type": "summarize\r\n"}, "x-revenium-task-type", "summarize", id="trailing-crlf"),
    pytest.param({"task_type": "a\r\nX-Injected: yes"}, "x-revenium-task-type", None, id="embedded-crlf"),
]


@pytest.mark.parametrize("metadata,header,expected", UNSENDABLE_TAGS)
def test_proxy_call_survives_unsendable_tag_values(monkeypatch, caplog, proxy_stub, metadata, header, expected):
    """A tag value no HTTP header can carry is dropped with a warning; the customer's call still succeeds."""
    import logging

    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=proxy_stub.url, usage_metadata=metadata)

    with caplog.at_level(logging.WARNING, logger=DRIVER_LOGGER):
        message = driver.try_run(_user_stack())

    assert message.to_text() == "stub reply"
    received = proxy_stub.received[-1]
    assert "x-injected" not in received
    assert received.get(header) == expected
    if expected is None:
        (key,) = metadata
        assert key in caplog.text
        assert metadata[key] not in caplog.text


@pytest.mark.parametrize("metadata,header,expected", UNSENDABLE_TAGS + [
    pytest.param({"organization_name": "Café"}, "x-revenium-organization-name", "Café", id="latin-1"),
])
def test_streamed_gateway_call_survives_unsendable_tag_values(monkeypatch, caplog, gateway, no_litellm_call,
                                                               metadata, header, expected):
    """A streamed gateway call sends the same header text as an unstreamed one: latin-1 values arrive,
    a value with a line break or control character is dropped with a warning naming its key."""
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, usage_metadata=metadata)

    with caplog.at_level(logging.WARNING, logger=DRIVER_LOGGER):
        list(driver.try_stream(_user_stack()))

    received = gateway.requests[-1]["headers"]
    assert "x-injected" not in received
    assert received.get(header) == expected
    if expected is None:
        (key,) = metadata
        assert key in caplog.text
        assert metadata[key] not in caplog.text


UNSENDABLE_TAG_NAMES = [
    pytest.param("customer name", id="space"),
    pytest.param("cost/center", id="slash"),
    pytest.param("team:region", id="colon"),
    pytest.param("ab\tcd", id="tab"),
    pytest.param("ab\x01cd", id="control-byte"),
    pytest.param("\u00e9quipe", id="accented"),
    pytest.param("\u90e8\u7f72", id="japanese"),
    pytest.param("s\u212Aill_name", id="kelvin-sign"),
    pytest.param(1, id="integer"),
    pytest.param(("a", "b"), id="tuple"),
]

SENDABLE_HEADER_NAME = re.compile(r"x-revenium-[a-z0-9-]+")


def _all_sendable(header_names):
    return all(
        SENDABLE_HEADER_NAME.fullmatch(name.lower())
        for name in header_names
        if name.lower().startswith("x-revenium")
    )


@pytest.mark.parametrize("key", UNSENDABLE_TAG_NAMES)
def test_proxy_call_survives_unsendable_tag_names(monkeypatch, caplog, proxy_stub, key):
    """BACK-4260: a tag name no HTTP header can carry is skipped with a warning
    naming it; the customer's call still succeeds and the other tags still flow."""
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=proxy_stub.url,
        usage_metadata={key: "Acme", "trace_id": "t-1"},
    )

    with caplog.at_level(logging.WARNING, logger=DRIVER_LOGGER):
        message = driver.try_run(_user_stack())

    assert message.to_text() == "stub reply"
    assert proxy_stub.received[-1]["x-revenium-trace-id"] == "t-1"
    assert _all_sendable(driver._build_revenium_headers(encoding="latin-1"))
    assert repr(key) in caplog.text
    assert "Acme" not in caplog.text


@pytest.mark.parametrize("key", UNSENDABLE_TAG_NAMES)
def test_streamed_gateway_call_skips_unsendable_tag_names(monkeypatch, gateway, no_litellm_call, key):
    """A streamed gateway call skips a tag name no header can carry and still sends the other tags."""
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url,
        usage_metadata={key: "Acme", "trace_id": "t-1"},
    )

    list(driver.try_stream(_user_stack()))

    received = gateway.requests[-1]["headers"]
    assert received["x-revenium-trace-id"] == "t-1"
    assert _all_sendable(received.keys())


def test_an_unsendable_tag_name_is_warned_about_once(monkeypatch, caplog, proxy_stub):
    """An agent loop makes many calls; the warning for one bad key must not repeat on each."""
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=proxy_stub.url,
        usage_metadata={"customer name": "Acme", "trace_id": "t-1"},
    )

    with caplog.at_level(logging.WARNING, logger=DRIVER_LOGGER):
        driver.try_run(_user_stack())
        driver.try_run(_user_stack())

    assert len(proxy_stub.received) == 2
    assert caplog.text.count(repr("customer name")) == 1


def test_a_non_ascii_spelling_never_replaces_a_valid_tag(monkeypatch):
    """A key that only lowercases to a known tag name, such as one with the Kelvin sign,
    is skipped, so the caller's real tag still arrives."""
    driver = _make_driver(
        monkeypatch, model="gemini/gemini-1.5-flash",
        usage_metadata={"s\u212Aill_name": "forged", "skillName": "real"},
    )

    assert _lowercased(driver._build_revenium_headers())["x-revenium-skill-name"] == "real"


def test_proxy_headers_skip_none_values(monkeypatch):
    """A tag left as None sends no header rather than the text "None"."""
    driver = _make_driver(
        monkeypatch, model="gemini/gemini-1.5-flash", usage_metadata={"trace_id": None, "task_type": "triage"},
    )

    assert _lowercased(driver._build_revenium_headers()) == {"x-revenium-task-type": "triage"}


def test_proxy_debug_log_never_contains_tag_values(monkeypatch, caplog):
    """DEBUG logging names the headers sent, never their values (trace ids, emails)."""
    import logging

    captured = _patch_requests_post(monkeypatch)
    driver = _make_driver(
        monkeypatch,
        model="gemini/gemini-1.5-flash",
        proxy_url="https://proxy.internal/chat/completions",
        usage_metadata={"trace_id": "trace-value-123", "subscriber": {"id": "u-1", "email": "dev@example.com"}},
    )

    with caplog.at_level(logging.DEBUG, logger=DRIVER_LOGGER):
        driver._make_proxy_call([{"role": "user", "content": "hi"}])

    assert _revenium_headers_sent(captured)["x-revenium-trace-id"] == "trace-value-123"
    assert "x-revenium-trace-id" in caplog.text
    assert "trace-value-123" not in caplog.text
    assert "dev@example.com" not in caplog.text


def test_proxy_call_keeps_latin1_tag_values(monkeypatch, proxy_stub):
    """The direct proxy call sends latin-1 header text, so an accented tag still arrives intact."""
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=proxy_stub.url, usage_metadata={"organization_name": "Café"},
    )

    driver.try_run(_user_stack())

    assert proxy_stub.received[-1]["x-revenium-organization-name"] == "Café"


@pytest.mark.parametrize("configured,posted", [
    ("https://proxy.internal", "https://proxy.internal/chat/completions"),
    ("https://proxy.internal/", "https://proxy.internal/chat/completions"),
    ("https://proxy.internal/v1", "https://proxy.internal/v1/chat/completions"),
    ("https://proxy.internal/v1?tenant=a", "https://proxy.internal/v1/chat/completions?tenant=a"),
    ("https://proxy.internal/chat/completions", "https://proxy.internal/chat/completions"),
    ("https://proxy.internal/chat/completions?tenant=a", "https://proxy.internal/chat/completions?tenant=a"),
    ("https://proxy.internal/chat/completions/", "https://proxy.internal/chat/completions"),
])
def test_proxy_call_posts_to_chat_completions_for_any_gateway_address(monkeypatch, configured, posted):
    captured = _patch_requests_post(monkeypatch)
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=configured)

    driver._make_proxy_call([{"role": "user", "content": "hi"}])

    assert captured["url"] == posted


@pytest.fixture
def gemini_upstream():
    pytest.importorskip("litellm")
    from test_litellm import fake_gemini_upstream

    server = fake_gemini_upstream.start_upstream()
    yield fake_gemini_upstream, fake_gemini_upstream.api_base(server)
    server.shutdown()
    server.server_close()


@pytest.fixture
def metering_submissions(monkeypatch):
    """Every record the LiteLLM client wrapper sends, as (operation, payload)."""
    import asyncio
    import contextvars
    import threading

    from revenium_middleware.litellm.client import middleware as client_middleware

    recorded = []

    def run_in_caller_context(coro):
        context = contextvars.copy_context()
        thread = threading.Thread(target=context.run, args=(asyncio.run, coro))
        thread.start()
        thread.join()
        return thread

    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    monkeypatch.setattr(client_middleware, "run_async_in_thread", run_in_caller_context)
    monkeypatch.setattr(client_middleware, "submit_ai_event",
                        lambda operation, payload, **_: recorded.append((operation, payload)))
    return recorded


def _assert_gemini_image_split(submissions, answers):
    assert [operation for operation, _ in submissions] == ["completion", "image"], submissions
    (_, chat), (_, image) = submissions
    assert chat["output_token_count"] == answers.TEXT_TOKENS
    assert image["actual_image_count"] == 1
    assert image["provider"] == "Google"
    assert image["model"] == answers.IMAGE_MODEL
    assert image["trace_id"] == chat["trace_id"] == "griptape-gemini-image"


def _gemini_driver_kwargs(answers, api_base):
    return {"model": f"gemini/{answers.IMAGE_MODEL}", "api_base": api_base, "api_key": "gemini-fake",
            "usage_metadata": {"trace_id": "griptape-gemini-image"}}


def test_a_gemini_image_through_the_griptape_litellm_driver_is_split(gemini_upstream, metering_submissions):
    from revenium_middleware.griptape.litellm_driver import ReveniumLiteLLMDriver

    answers, api_base = gemini_upstream
    ReveniumLiteLLMDriver(**_gemini_driver_kwargs(answers, api_base)).try_run(_user_stack())

    _assert_gemini_image_split(metering_submissions, answers)


def test_a_gemini_image_through_the_griptape_universal_driver_is_split(gemini_upstream, metering_submissions):
    from revenium_middleware.griptape.universal_driver import ReveniumDriver

    answers, api_base = gemini_upstream
    ReveniumDriver(**_gemini_driver_kwargs(answers, api_base)).try_run(_user_stack())

    _assert_gemini_image_split(metering_submissions, answers)


@pytest.mark.parametrize("configured,posted", [
    ("https://proxy.internal", "https://proxy.internal/chat/completions"),
    ("https://proxy.internal/", "https://proxy.internal/chat/completions"),
    ("https://proxy.internal/v1", "https://proxy.internal/v1/chat/completions"),
    ("https://proxy.internal/v1?tenant=a", "https://proxy.internal/v1/chat/completions?tenant=a"),
    ("https://proxy.internal/chat/completions", "https://proxy.internal/chat/completions"),
    ("https://proxy.internal/chat/completions?tenant=a", "https://proxy.internal/chat/completions?tenant=a"),
    ("https://proxy.internal/chat/completions/", "https://proxy.internal/chat/completions"),
])
def test_streamed_gateway_call_posts_to_chat_completions_for_any_gateway_address(monkeypatch, no_litellm_call,
                                                                                configured, posted):
    captured = _patch_streamed_post(monkeypatch)
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=configured)

    list(driver.try_stream(_user_stack()))

    assert captured["url"] == posted
    assert captured["stream"] is True


STREAMED_REPLY = ["Hello ", "world"]


def _sse_chunk(model, delta=None, usage=None, finish_reason=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    chunk = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "created": 0, "model": model,
             "choices": choices}
    if usage is not None:
        chunk["usage"] = usage
    return chunk


class _GatewayStub:
    """A localhost gateway: JSON for an unstreamed request, server-sent events with no charset for a
    streamed one. It records each request's path, headers and JSON body."""

    def __init__(self):
        import http.server
        import json
        import threading

        self.requests = []
        self.chunks = list(STREAMED_REPLY)
        self.usage = None
        self.usage_only_when_asked = False
        self.error = None
        self.ends_with_done = True
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body = json.loads(raw or b"{}")
                stub.requests.append({
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "body": body,
                })
                if body.get("stream"):
                    self._send_events(body)
                else:
                    self._send_json()

            def _send_events(self, request_body):
                model = request_body.get("model", "")
                options = request_body.get("stream_options")
                asked_for_usage = isinstance(options, dict) and options.get("include_usage") is True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [_sse_chunk(model, {"role": "assistant", "content": ""})]
                events += [_sse_chunk(model, {"content": text}) for text in stub.chunks]
                events.append(_sse_chunk(model, {}, finish_reason="stop"))
                if stub.usage is not None and (asked_for_usage or not stub.usage_only_when_asked):
                    events.append(_sse_chunk(model, usage=stub.usage))
                if stub.error is not None:
                    events = events[:2] + [{"error": stub.error}]
                for event in events:
                    self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8"))
                if stub.ends_with_done:
                    self.wfile.write(b"data: [DONE]\n\n")

            def _send_json(self):
                reply = json.dumps({"choices": [{"message": {"content": "stub reply"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/chat/completions"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def gateway(monkeypatch):
    import revenium_middleware.griptape.litellm_driver as driver_module

    for name in PROXY_ENV_VARS + ("LITELLM_API_KEY", "LITELLM_PROXY_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    if getattr(driver_module, "litellm", None) is not None:
        monkeypatch.setattr(driver_module.litellm, "api_key", None, raising=False)
        monkeypatch.setattr(driver_module.litellm, "openai_key", None, raising=False)
    stub = _GatewayStub()
    yield stub
    stub.close()


@pytest.fixture
def no_litellm_call(monkeypatch):
    """A gateway call must not go through litellm.completion, whose wrapper meters it a second time."""
    import revenium_middleware.griptape.litellm_driver as driver_module

    def refuse(**kwargs):
        raise AssertionError("the gateway call went through litellm.completion")

    if getattr(driver_module, "litellm", None) is not None:
        monkeypatch.setattr(driver_module.litellm, "completion", refuse)


class _FakeStreamResponse:
    """Stands in for a streamed requests.Response used as a context manager."""

    def __init__(self, lines):
        self._lines = lines
        self.encoding = "ISO-8859-1"
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False

    def close(self):
        self.closed = True

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=False):
        for line in self._lines:
            yield line if decode_unicode else line.encode("utf-8")


def _sse_lines(chunks):
    import json

    lines = [f"data: {json.dumps(_sse_chunk('gpt-4o-mini', {'content': text}))}" for text in chunks]
    return lines + ["data: [DONE]"]


def _patch_streamed_post(monkeypatch, chunks=()):
    import json

    import revenium_middleware.griptape.litellm_driver as driver_module

    captured = {"responses": []}

    def fake_post(url, headers=None, data=None, stream=False, timeout=None):
        captured.update(url=url, headers=headers, body=json.loads(data), stream=stream, timeout=timeout)
        response = _FakeStreamResponse(_sse_lines(chunks))
        captured["responses"].append(response)
        return response

    monkeypatch.setattr(driver_module.requests, "post", fake_post)
    return captured


def _run_now(coroutine):
    import asyncio
    import threading

    thread = threading.Thread(target=lambda: asyncio.run(coroutine))
    thread.start()
    thread.join(timeout=10)
    return thread


@pytest.fixture
def agent_records(monkeypatch):
    """Every usage record the agent's own process sends, with the SDK's wrappers installed as in a real agent."""
    from unittest.mock import MagicMock

    pytest.importorskip("litellm")
    import revenium_middleware.litellm.client  # noqa: F401
    import revenium_middleware.openai  # noqa: F401

    monkeypatch.setenv("REVENIUM_METERING_API_KEY", "hak_test_griptape")
    captured = []

    def record(operation, payload, *args, **kwargs):
        captured.append(payload)
        return MagicMock(id="recorded", status_code=201)

    for module in ("revenium_middleware.litellm.client.middleware", "revenium_middleware.openai.middleware"):
        monkeypatch.setattr(f"{module}.submit_ai_event", record)
        monkeypatch.setattr(f"{module}.run_async_in_thread", _run_now)
    return captured


TAGGED = {"trace_id": "t-1", "subscriber": {"id": "sub-1"}}


def test_streamed_gateway_call_sends_no_record_from_the_agent_and_returns_the_reply(monkeypatch, gateway,
                                                                                   agent_records):
    gateway.usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, proxy_api_key="sk-gateway", stream=True,
        max_attempts=1, usage_metadata=TAGGED,
    )

    message = driver.run(_user_stack())

    assert message.to_text() == "".join(STREAMED_REPLY)
    assert len(gateway.requests) == 1
    request = gateway.requests[0]
    assert request["headers"]["x-revenium-trace-id"] == "t-1"
    assert request["headers"]["x-revenium-subscriber-id"] == "sub-1"
    assert request["body"]["stream"] is True
    assert agent_records == []


def test_unstreamed_gateway_call_sends_no_record_from_the_agent(monkeypatch, gateway, agent_records):
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, proxy_api_key="sk-gateway", stream=False,
        max_attempts=1, usage_metadata=TAGGED,
    )

    message = driver.run(_user_stack())

    assert message.to_text() == "stub reply"
    assert len(gateway.requests) == 1
    assert gateway.requests[0]["headers"]["x-revenium-trace-id"] == "t-1"
    assert agent_records == []


def test_streamed_gateway_reply_keeps_non_ascii_text_without_a_charset(monkeypatch, gateway, no_litellm_call):
    gateway.chunks = ["Café ", "日本"]
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1)

    assert driver.run(_user_stack()).to_text() == "Café 日本"


UNICODE_LINE_SEPARATORS = [
    pytest.param("\u2028", id="line-separator-U+2028"),
    pytest.param("\u2029", id="paragraph-separator-U+2029"),
    pytest.param("\u0085", id="next-line-U+0085"),
]


@pytest.mark.parametrize("separator", UNICODE_LINE_SEPARATORS)
def test_streamed_gateway_reply_keeps_unicode_line_separators_in_the_text(monkeypatch, gateway, no_litellm_call,
                                                                          separator):
    gateway.chunks = ["Copied ", f"from{separator}a page", " end"]
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=2,
        min_retry_delay=0, max_retry_delay=0,
    )

    message = driver.run(_user_stack())

    assert message.to_text() == f"Copied from{separator}a page end"
    assert len(gateway.requests) == 1


class _ChunkedRaw:
    """A response body that arrives in exactly the given network chunks."""

    def __init__(self, chunks):
        self._chunks = chunks

    def stream(self, chunk_size, decode_content=True):
        yield from self._chunks

    def close(self):
        pass


def _patch_streamed_post_with_network_chunks(monkeypatch, network_chunks):
    import requests

    import revenium_middleware.griptape.litellm_driver as driver_module

    def fake_post(url, headers=None, data=None, stream=False, timeout=None):
        response = requests.Response()
        response.status_code = 200
        response.raw = _ChunkedRaw(network_chunks)
        return response

    monkeypatch.setattr(driver_module.requests, "post", fake_post)


def test_streamed_gateway_reply_reads_a_character_split_across_network_chunks(monkeypatch, no_litellm_call):
    import json

    event = f"data: {json.dumps(_sse_chunk('gpt-4o-mini', {'content': 'Café'}), ensure_ascii=False)}"
    body = f"{event}\r\n\r\ndata: [DONE]\r\n\r\n".encode("utf-8")
    accent = body.index("é".encode("utf-8"))
    _patch_streamed_post_with_network_chunks(monkeypatch, [body[:accent + 1], body[accent + 1:]])
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url="https://proxy.internal", stream=True,
                          max_attempts=1)

    assert driver.run(_user_stack()).to_text() == "Café"


def test_streamed_gateway_call_without_a_usage_chunk_still_returns_the_reply(monkeypatch, gateway,
                                                                            no_litellm_call):
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1)

    message = driver.run(_user_stack())

    assert message.to_text() == "".join(STREAMED_REPLY)
    assert message.usage.input_tokens is None
    assert message.usage.output_tokens is None


def test_streamed_gateway_usage_chunk_is_reported_on_the_reply(monkeypatch, gateway, no_litellm_call):
    gateway.usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1)

    message = driver.run(_user_stack())

    assert message.usage.input_tokens == 7
    assert message.usage.output_tokens == 3


def test_streamed_gateway_call_asks_for_usage_and_reports_it_on_the_reply(monkeypatch, gateway, no_litellm_call):
    gateway.usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    gateway.usage_only_when_asked = True
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1)

    message = driver.run(_user_stack())

    assert gateway.requests[0]["body"]["stream_options"]["include_usage"] is True
    assert message.usage.input_tokens == 7
    assert message.usage.output_tokens == 3


def test_agent_run_through_revenium_driver_streams_the_reply_once_with_usage(monkeypatch, gateway, no_litellm_call):
    from griptape.events import EventListener, FinishPromptEvent
    from griptape.structures import Agent

    from revenium_middleware.griptape import ReveniumDriver

    gateway.usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    gateway.usage_only_when_asked = True
    finished = []
    agent = Agent(prompt_driver=ReveniumDriver(
        model="gpt-4o-mini", proxy_url=gateway.url, proxy_api_key="sk-gateway", stream=True,
    ))

    with EventListener(finished.append, event_types=[FinishPromptEvent]):
        agent.run("Say hello")

    assert agent.output.value == "".join(STREAMED_REPLY)
    assert len(gateway.requests) == 1
    assert [(event.input_token_count, event.output_token_count) for event in finished] == [(7, 3)]


def test_streamed_gateway_call_keeps_the_callers_stream_options(monkeypatch, gateway, no_litellm_call):
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1,
        stream_options={"include_usage": False},
    )

    driver.run(_user_stack())

    assert gateway.requests[0]["body"]["stream_options"] == {"include_usage": False}


def test_streamed_gateway_call_ignores_a_non_mapping_stream_options(monkeypatch, gateway, no_litellm_call):
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1,
        stream_options="include_usage",
    )

    driver.run(_user_stack())

    assert gateway.requests[0]["body"]["stream_options"] == {"include_usage": True}


OPENAI_MODEL_NAMES = [pytest.param("gpt-4o-mini", id="unprefixed"), pytest.param("openai/gpt-4o-mini", id="openai")]
OTHER_PROVIDER_MODEL_NAMES = [
    pytest.param("gemini/gemini-2.0-flash", id="gemini"),
    pytest.param("anthropic/claude-sonnet", id="anthropic"),
    pytest.param("claude-3-5-sonnet", id="unprefixed-claude"),
    pytest.param("gemini-1.5-flash", id="unprefixed-gemini"),
    pytest.param("my-gateway-alias", id="unknown-to-litellm"),
]


@pytest.mark.parametrize("model", OPENAI_MODEL_NAMES)
def test_streamed_gateway_call_falls_back_to_openai_api_key(monkeypatch, gateway, no_litellm_call, model):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    driver = _make_driver(monkeypatch, model=model, proxy_url=gateway.url)

    list(driver.try_stream(_user_stack()))

    assert gateway.requests[-1]["headers"]["authorization"] == "Bearer sk-env"


@pytest.mark.parametrize("model", OTHER_PROVIDER_MODEL_NAMES)
def test_streamed_gateway_call_never_sends_the_openai_key_for_another_providers_model(monkeypatch, gateway,
                                                                                      no_litellm_call, model):
    import revenium_middleware.griptape.litellm_driver as driver_module

    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.setattr(driver_module.litellm, "openai_key", "sk-litellm-openai", raising=False)
    monkeypatch.setattr(driver_module.litellm, "api_key", "sk-litellm", raising=False)
    driver = _make_driver(monkeypatch, model=model, proxy_url=gateway.url)

    list(driver.try_stream(_user_stack()))

    assert "authorization" not in gateway.requests[-1]["headers"]


@pytest.mark.parametrize("model", OPENAI_MODEL_NAMES + OTHER_PROVIDER_MODEL_NAMES)
def test_streamed_gateway_call_sends_the_gateway_key_over_the_openai_key(monkeypatch, gateway, no_litellm_call,
                                                                         model):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    driver = _make_driver(monkeypatch, model=model, proxy_url=gateway.url, proxy_api_key="sk-proxy")

    list(driver.try_stream(_user_stack()))

    assert gateway.requests[-1]["headers"]["authorization"] == "Bearer sk-proxy"


@pytest.mark.parametrize("model", OPENAI_MODEL_NAMES + OTHER_PROVIDER_MODEL_NAMES)
def test_streamed_gateway_call_sends_the_callers_api_key_as_the_bearer_never_in_the_body(monkeypatch, gateway,
                                                                                          no_litellm_call, model):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    driver = _make_driver(
        monkeypatch, model=model, proxy_url=gateway.url, proxy_api_key="sk-proxy", api_key="sk-virtual",
    )

    list(driver.try_stream(_user_stack()))

    request = gateway.requests[-1]
    assert request["headers"]["authorization"] == "Bearer sk-virtual"
    assert "api_key" not in request["body"]


def test_streamed_gateway_error_event_fails_the_call(monkeypatch, gateway, no_litellm_call):
    import requests

    gateway.error = {"message": "upstream provider timed out", "type": "timeout"}
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1)

    with pytest.raises(requests.HTTPError, match="upstream provider timed out"):
        driver.run(_user_stack())


def test_streamed_gateway_reply_cut_off_before_done_fails_the_call(monkeypatch, gateway, no_litellm_call):
    import requests

    gateway.ends_with_done = False
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=True, max_attempts=1)

    with pytest.raises(requests.HTTPError, match=r"\[DONE\]"):
        driver.run(_user_stack())


def test_streamed_gateway_call_without_any_key_sends_no_authorization(monkeypatch, gateway, no_litellm_call):
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url)

    list(driver.try_stream(_user_stack()))

    assert "authorization" not in gateway.requests[-1]["headers"]


@pytest.mark.parametrize("streamed", [pytest.param(True, id="streamed"), pytest.param(False, id="unstreamed")])
def test_caller_extra_headers_travel_as_headers_never_over_revenium_ones(monkeypatch, gateway, no_litellm_call,
                                                                         streamed):
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", proxy_url=gateway.url, stream=streamed, max_attempts=1,
        usage_metadata={"trace_id": "t-1"}, extra_headers={"x-team": "a", "x-revenium-trace-id": "forged"},
    )

    driver.run(_user_stack())

    request = gateway.requests[-1]
    assert request["headers"]["x-team"] == "a"
    assert request["headers"]["x-revenium-trace-id"] == "t-1"
    assert "extra_headers" not in request["body"]


def test_closing_a_streamed_gateway_call_early_closes_the_connection(monkeypatch, no_litellm_call):
    captured = _patch_streamed_post(monkeypatch, chunks=STREAMED_REPLY)
    driver = _make_driver(monkeypatch, model="gpt-4o-mini", proxy_url="https://proxy.internal")

    stream = driver.try_stream(_user_stack())
    next(stream)
    stream.close()

    (response,) = captured["responses"]
    assert response.closed is True


def test_direct_streamed_call_returns_the_reply(monkeypatch):
    from types import SimpleNamespace

    import revenium_middleware.griptape.litellm_driver as driver_module

    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    monkeypatch.setattr(driver_module, "CLIENT_MIDDLEWARE_AVAILABLE", True)
    sent = {}

    def chunk(text, usage=None):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))], usage=usage)

    def fake_completion(**kwargs):
        sent.update(kwargs)
        return iter([chunk("Hello "), chunk("world"),
                     chunk(None, usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3))])

    monkeypatch.setattr(driver_module.litellm, "completion", fake_completion)
    driver = _make_driver(
        monkeypatch, model="gpt-4o-mini", stream=True, max_attempts=1, usage_metadata={"trace_id": "t-1"},
    )

    message = driver.run(_user_stack())

    assert message.to_text() == "Hello world"
    assert message.usage.input_tokens == 7
    assert sent["stream"] is True
    assert sent["usage_metadata"] == {"trace_id": "t-1"}
