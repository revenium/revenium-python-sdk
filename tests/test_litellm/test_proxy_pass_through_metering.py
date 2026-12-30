"""A successful call through a LiteLLM pass-through route is recorded once, as the person its limits were checked for.

Claude Code pointed at ``<gateway>/anthropic`` uses such a route. Every test
sends real requests to an in-process LiteLLM proxy with a local stand-in for
the provider behind it.
"""

import asyncio
import os
import socket

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
yaml = pytest.importorskip("yaml")

import litellm  # noqa: E402
from anyio.from_thread import start_blocking_portal  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy._types import UserAPIKeyAuth  # noqa: E402
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth  # noqa: E402

from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402
from revenium_middleware.litellm.proxy import guardrail as gmod  # noqa: E402

from . import fake_anthropic_upstream, fake_gemini_upstream, fake_openai_upstream  # noqa: E402
from . import test_proxy_client_wrapper_metering as guardrail_proxy_tests  # noqa: E402

metered_rows = guardrail_proxy_tests.metered_rows

GUARDRAIL = "GUARDRAIL"
ANTHROPIC_HOST = "api.anthropic.com"
OPENAI_HOST = "api.openai.com"
PASS_THROUGH = "/anthropic/v1/messages"
ENDPOINT_LISTING_GUARDRAILS = "/claude-with-guardrails"
CHAT_ALIAS = "back-8316-chat"

USAGE = {"input_tokens": 123, "output_tokens": 45, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 7}
RECORDED_COUNTS = {"input_token_count": 123, "output_token_count": 45, "cache_read_token_count": 20,
                   "cache_creation_token_count": 7, "total_token_count": 195}

NAMES_SOMEONE_ELSE = {"x-revenium-subscriber-email": "dev@acme.com", "x-revenium-organization-name": "Other Org"}
KEY_WITH_OWNER = {"user_email": "owner@acme.com", "user_id": "owner-id", "key_alias": "owner-key",
                  "team_alias": "Key Team"}
KEY_NAMED_BY_ITS_METADATA = {"key_alias": "shared-key",
                             "metadata": {"email": "lead@acme.com", "revenium_user_id": "lead-id"}}
KEY_WITHOUT_OWNER = {"key_alias": "shared-key"}

PLAIN_AND_STREAMED = pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])


@pytest.fixture
def reach_locally(monkeypatch):
    """Give a local stand-in a provider's own host name, by which LiteLLM decides how to read a pass-through answer."""
    resolve = socket.getaddrinfo

    def address_under(host, server):
        previous = socket.getaddrinfo

        def resolve_host_locally(name, *args, **kwargs):
            asked_for = name.decode() if isinstance(name, bytes) else name
            return resolve("127.0.0.1", *args, **kwargs) if asked_for == host else previous(name, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", resolve_host_locally)
        return "http://{}:{}".format(host, server.server_address[1])

    return address_under


@pytest.fixture
def anthropic_api(reach_locally, monkeypatch):
    upstream = fake_anthropic_upstream.start_upstream(USAGE)
    monkeypatch.setenv("ANTHROPIC_API_BASE", reach_locally(ANTHROPIC_HOST, upstream))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-fake")
    yield upstream
    fake_anthropic_upstream.stop_upstreams([upstream])


@pytest.fixture
def start_gateway(anthropic_api, tmp_path, monkeypatch):
    """Start a gateway with the guardrail and, when asked, the deprecated callback; return its client.

    One event loop serves every request, because LiteLLM records a pass-through call after answering it.
    """
    config = {
        "model_list": [{"model_name": CHAT_ALIAS, "litellm_params": {
            "model": "anthropic/" + fake_anthropic_upstream.UPSTREAM_MODEL,
            "api_base": fake_anthropic_upstream.api_base(anthropic_api), "api_key": "sk-fake"}}],
        "general_settings": {"pass_through_endpoints": [{
            "path": ENDPOINT_LISTING_GUARDRAILS, "target": os.environ["ANTHROPIC_API_BASE"] + "/v1/messages",
            "headers": {"x-api-key": "sk-fake"}, "guardrails": {"revenium": None}}]},
        "guardrails": [{"guardrail_name": "revenium", "litellm_params": {
            "guardrail": "revenium_middleware.litellm.proxy.guardrail.ReveniumGuardrail",
            "mode": ["pre_call", "post_call"], "default_on": True}}],
    }
    for name in guardrail_proxy_tests._callback_lists():
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(proxy_server, "llm_router", proxy_server.llm_router)

    def start(key=KEY_WITH_OWNER, callback=False):
        if callback:
            config["litellm_settings"] = {
                "callbacks": ["revenium_middleware.litellm.proxy.middleware.proxy_handler_instance"]}
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump(config))
        monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(**key))
        asyncio.run(proxy_server.initialize(config=str(config_path)))
        # LiteLLM does this as a proxy starts. A chat call does it too, a pass-through call does not.
        for registered in litellm.callbacks:
            litellm.logging_callback_manager.add_litellm_async_success_callback(registered)
        client = TestClient(proxy_server.app)
        client.portal = portal
        return client

    with start_blocking_portal() as portal:
        yield start
    _metering_owner.reset_metering_owner()


@pytest.fixture
def checked_callers(monkeypatch):
    """The subscriber and organization each limit check judged, with limits on and none reached."""
    monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
    judged = []
    monkeypatch.setattr(gmod, "check_enforcement",
                        lambda usage_metadata, **_kwargs: judged.append(caller_named_by(usage_metadata)))
    return judged


def caller_named_by(record):
    return record.get("subscriber"), record.get("organization_name")


def call(gateway, path=PASS_THROUGH, stream=False, headers=None, **body):
    response = gateway.post(path, headers=headers or {}, json={
        "model": fake_anthropic_upstream.UPSTREAM_MODEL, "max_tokens": 16,
        "messages": guardrail_proxy_tests.MESSAGES, **({"stream": True} if stream else {}), **body})
    assert response.status_code == 200, response.text
    return response


@PLAIN_AND_STREAMED
@pytest.mark.parametrize("callback", [False, True], ids=["guardrail", "guardrail-and-callback"])
class TestEachCallHasOneRecordAndItIsTheGuardrails:
    def test_through_the_anthropic_pass_through(self, start_gateway, metered_rows, callback, stream):
        call(start_gateway(callback=callback), stream=stream)

        [row] = metered_rows(GUARDRAIL)
        assert row["middleware_source"] == GUARDRAIL
        assert {name: row[name] for name in RECORDED_COUNTS} == RECORDED_COUNTS
        assert row["model"] == fake_anthropic_upstream.UPSTREAM_MODEL
        assert row["provider"] == "ANTHROPIC"
        assert row["is_streamed"] is stream

    def test_through_an_endpoint_that_lists_guardrails(self, start_gateway, metered_rows, callback, stream):
        call(start_gateway(callback=callback), path=ENDPOINT_LISTING_GUARDRAILS, stream=stream)

        [row] = metered_rows(GUARDRAIL)
        assert row["middleware_source"] == GUARDRAIL
        assert (row["input_token_count"], row["output_token_count"]) == (123, 45)

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
    def test_through_the_gateways_own_routes(self, start_gateway, metered_rows, callback, stream, path):
        call(start_gateway(callback=callback), path=path, stream=stream, model=CHAT_ALIAS)

        [row] = metered_rows(GUARDRAIL)
        assert row["middleware_source"] == GUARDRAIL


@PLAIN_AND_STREAMED
def test_each_record_has_the_request_id_its_caller_received(start_gateway, metered_rows, stream):
    gateway = start_gateway()

    received = {call(gateway, stream=stream).headers["request-id"] for _ in range(2)}

    assert len(received) == 2 and all(request_id.startswith("req_") for request_id in received)
    assert {row["transaction_id"] for row in metered_rows(GUARDRAIL, expected_count=2)} == received


@PLAIN_AND_STREAMED
def test_with_the_shared_call_id_off_the_record_has_another_id(start_gateway, metered_rows, monkeypatch, stream):
    monkeypatch.setenv("REVENIUM_LITELLM_SHARED_CALL_ID", "false")

    response = call(start_gateway(), stream=stream)

    [row] = metered_rows(GUARDRAIL)
    assert row["transaction_id"] not in (None, "", response.headers["request-id"])


@PLAIN_AND_STREAMED
def test_an_openai_chat_call_has_one_record(start_gateway, metered_rows, reach_locally, monkeypatch, stream):
    upstream = fake_openai_upstream.start_upstream()
    monkeypatch.setenv("OPENAI_API_BASE", reach_locally(OPENAI_HOST, upstream))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    try:
        response = call(start_gateway(), path="/openai/v1/chat/completions", stream=stream, model="gpt-4o-mini",
                        **({"stream_options": {"include_usage": True}} if stream else {}))
        [row] = metered_rows(GUARDRAIL)
    finally:
        upstream.shutdown()

    assert (row["model"], row["provider"]) == ("gpt-4o-mini", "OPENAI")
    assert row["transaction_id"] in response.text
    assert (row["input_token_count"], row["output_token_count"]) == guardrail_proxy_tests.CHAT_TOKENS
    assert row["is_streamed"] is stream


@pytest.mark.parametrize("method, stream", [("generateContent", False), ("streamGenerateContent?alt=sse", True)],
                         ids=["plain", "streamed"])
def test_a_gemini_call_has_one_completion_record_without_its_image_tokens(
    start_gateway, metered_rows, mock_revenium_client, monkeypatch, method, stream
):
    upstream = fake_gemini_upstream.start_upstream()
    monkeypatch.setenv("GEMINI_API_BASE", fake_gemini_upstream.api_base(upstream))
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    try:
        call(start_gateway(), path="/gemini/v1beta/models/{}:{}".format(fake_gemini_upstream.IMAGE_MODEL, method),
             contents=[{"role": "user", "parts": [{"text": "hi"}]}])
        [row] = metered_rows(GUARDRAIL)
    finally:
        upstream.shutdown()

    [image] = mock_revenium_client.ai.create_image.call_args_list
    assert (row["model"], row["provider"]) == (fake_gemini_upstream.IMAGE_MODEL, "Google")
    assert row["output_token_count"] + fake_gemini_upstream.IMAGE_TOKENS == fake_gemini_upstream.CANDIDATES_TOKENS
    assert row["is_streamed"] is stream
    assert image.kwargs["model"] == fake_gemini_upstream.IMAGE_MODEL


def test_only_the_guardrail_that_owns_metering_records_the_call(start_gateway, metered_rows):
    gateway = start_gateway()
    second = gmod.ReveniumGuardrail(guardrail_name="second", event_hook=["pre_call", "post_call"], default_on=False)
    litellm.logging_callback_manager.add_litellm_async_success_callback(second)

    call(gateway)

    [row] = metered_rows(GUARDRAIL)
    assert row["middleware_source"] == GUARDRAIL


def test_an_answer_without_usage_has_no_record(start_gateway, metered_rows):
    response = start_gateway().get("/anthropic/v1/models")

    assert response.status_code == 200, response.text
    assert metered_rows(GUARDRAIL, expected_count=0) == []


@PLAIN_AND_STREAMED
@pytest.mark.parametrize("path", [PASS_THROUGH, ENDPOINT_LISTING_GUARDRAILS])
@pytest.mark.parametrize("key, person, organization", [
    pytest.param(KEY_WITH_OWNER, "owner@acme.com", "Key Team", id="owner"),
    pytest.param(KEY_NAMED_BY_ITS_METADATA, "lead@acme.com", None, id="key-metadata"),
    pytest.param(KEY_WITHOUT_OWNER, None, None, id="no-owner"),
])
@pytest.mark.parametrize("headers", [{}, NAMES_SOMEONE_ELSE], ids=["nobody-named", "header"])
def test_with_limits_on_the_record_names_the_keys_owner_and_team_as_the_limit_check_does(
    start_gateway, metered_rows, checked_callers, key, person, organization, headers, path, stream
):
    call(start_gateway(key=key), path=path, stream=stream, headers=headers)

    [row] = metered_rows(GUARDRAIL)
    [(judged_subscriber, judged_organization)] = checked_callers
    assert (judged_subscriber.get("email"), judged_organization) == (person, organization)
    assert caller_named_by(row) == (judged_subscriber, judged_organization)


@PLAIN_AND_STREAMED
@pytest.mark.parametrize("path", [PASS_THROUGH, ENDPOINT_LISTING_GUARDRAILS])
def test_with_limits_on_a_caller_named_in_the_body_is_on_the_record_when_the_limit_check_judged_it(
    start_gateway, metered_rows, checked_callers, path, stream
):
    call(start_gateway(), path=path, stream=stream, metadata={"headers": NAMES_SOMEONE_ELSE})

    [row] = metered_rows(GUARDRAIL)
    assert caller_named_by(row) == checked_callers[0]
    assert row["subscriber"]["email"] == "dev@acme.com"


def test_with_limits_on_a_failed_calls_record_names_whom_the_limit_check_judged(
    start_gateway, anthropic_api, metered_rows, checked_callers
):
    gateway = start_gateway()
    fake_anthropic_upstream.stop_upstreams([anthropic_api])

    response = gateway.post(PASS_THROUGH, headers=NAMES_SOMEONE_ELSE, json={
        "model": fake_anthropic_upstream.UPSTREAM_MODEL, "max_tokens": 16, "messages": guardrail_proxy_tests.MESSAGES})

    assert response.status_code >= 500
    [row] = metered_rows(GUARDRAIL)
    assert row["stop_reason"] == "ERROR"
    assert caller_named_by(row) == checked_callers[0]
    assert row["organization_name"] == "Key Team"


@pytest.mark.parametrize("path, stream, person, organization, agent", [
    pytest.param(PASS_THROUGH, False, "dev@acme.com", "Other Org", "reviewer", id="plain"),
    pytest.param(PASS_THROUGH, True, "dev@acme.com", "Other Org", "reviewer", id="streamed"),
    pytest.param(ENDPOINT_LISTING_GUARDRAILS, True, "dev@acme.com", "Other Org", "reviewer",
                 id="guardrails-listed-streamed"),
    pytest.param(ENDPOINT_LISTING_GUARDRAILS, False, "owner@acme.com", "Key Team", None, id="guardrails-listed-plain"),
])
def test_with_limits_off_the_record_follows_the_headers_where_litellm_shows_them(
    start_gateway, metered_rows, monkeypatch, path, stream, person, organization, agent
):
    monkeypatch.delenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", raising=False)
    call(start_gateway(), path=path, stream=stream, headers={**NAMES_SOMEONE_ELSE, "x-revenium-agent": "reviewer"})

    [row] = metered_rows(GUARDRAIL)
    assert (row["subscriber"]["email"], row["organization_name"], row["agent"]) == (person, organization, agent)
