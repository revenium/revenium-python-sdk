"""``REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER`` makes the key's owner the person checked and recorded.

Each request is built the way LiteLLM hands it over on both route shapes: the
key's own fields in ``litellm_metadata`` on ``/v1/messages``, where ``metadata``
is the request body, and in ``metadata`` on the chat routes.
"""

import asyncio
import datetime
import json
import warnings
from typing import Any, Dict, NamedTuple, Optional
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
yaml = pytest.importorskip("yaml")

import litellm  # noqa: E402
from anyio.from_thread import start_blocking_portal  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy._types import UserAPIKeyAuth  # noqa: E402
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth  # noqa: E402
from litellm.types.guardrails import Mode  # noqa: E402

from revenium_middleware._core import enforcement  # noqa: E402
from revenium_middleware._core.package_versions import installed_version, release_of  # noqa: E402
from revenium_middleware.litellm.client import middleware as client_middleware  # noqa: E402
from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402
from revenium_middleware.litellm.proxy import guardrail as gmod  # noqa: E402
from revenium_middleware.litellm.proxy import middleware as mw  # noqa: E402
from revenium_middleware.litellm.proxy.guardrail import ReveniumGuardrail  # noqa: E402

from . import test_proxy_client_wrapper_metering as guardrail_proxy_tests  # noqa: E402
from . import fake_anthropic_upstream  # noqa: E402
from .fake_openai_upstream import start_upstream  # noqa: E402
from .proxy_hook_harness import (  # noqa: E402
    GuardrailResponse,
    SubscriptableResponse,
    after_pre_call,
    drive_metering,
    guardrail_data,
    make_key_dict,
    run_hook,
    submitted_args,
)
from .test_proxy_guardrail_streaming import logging_kwargs_from  # noqa: E402

metered_rows = guardrail_proxy_tests.metered_rows

SETTING = "REVENIUM_LITELLM_PIN_SUBSCRIBER_TO_KEY_OWNER"
EMAIL_HEADER = "x-revenium-subscriber-email"
ID_HEADER = "x-revenium-subscriber-id"

OWNER = "owner@acme.com"
OWNER_ID = "owner-id"
KEY_ALIAS = "owner-key"
KEY_HASH = "hash-of-owner-key"
OTHER = "other@acme.com"
OTHER_ID = "other-id"
PLACEHOLDER_USER_ID = "default_user_id"

NOW = datetime.datetime.now(datetime.timezone.utc)
LATER = NOW + datetime.timedelta(milliseconds=200)


class Key(NamedTuple):
    """The calling key's fields as LiteLLM resolved them."""

    user_email: Optional[str] = OWNER
    user_id: Optional[str] = OWNER_ID
    alias: Optional[str] = KEY_ALIAS
    metadata: Dict[str, Any] = {}

    def auth_object(self):
        return make_key_dict(user_email=self.user_email, user_id=self.user_id, key_alias=self.alias,
                             metadata=self.metadata)

    def recorded_fields(self):
        return {
            "user_api_key_user_email": self.user_email,
            "user_api_key_user_id": self.user_id,
            "user_api_key_alias": self.alias,
            "user_api_key_hash": KEY_HASH,
            "user_api_key_metadata": self.metadata,
        }


OWNED_KEY = Key()
KEY_WITHOUT_OWNER = Key(user_email=None, user_id=None)
OWNER_WITHOUT_EMAIL = Key(user_email=None)
MASTER_KEY = Key(user_email=None, user_id=PLACEHOLDER_USER_ID, alias=None)


class Call(NamedTuple):
    """What the caller sends: request headers and body metadata."""

    headers: Dict[str, str] = {}
    body: Dict[str, Any] = {}


NAMES_OTHER = Call(headers={EMAIL_HEADER: OTHER})
CALLS_NAMING_OTHER = [
    pytest.param(NAMES_OTHER, id="email-header"),
    pytest.param(Call(headers={ID_HEADER: OTHER_ID}), id="id-header"),
    pytest.param(Call(headers={EMAIL_HEADER: OTHER, ID_HEADER: OTHER_ID}), id="both-headers"),
    pytest.param(Call(body={EMAIL_HEADER: OTHER}), id="email-body-copy"),
    pytest.param(Call(body={ID_HEADER: OTHER_ID}), id="id-body-copy"),
    pytest.param(Call(body={EMAIL_HEADER: OTHER, ID_HEADER: OTHER_ID}), id="both-body-copies"),
]
BODY_WITH_KEY_FIELDS = Call(body={
    "user_api_key_user_email": OTHER,
    "user_api_key_user_id": OTHER_ID,
    "user_api_key_metadata": {"revenium_user_id": OTHER_ID, "email": OTHER, "revenium_key_name": "other-key"},
    "user_api_key_alias": "other-key",
    "user_api_key_hash": "other-hash",
    "user_api_key_auth": {"user_email": OTHER, "user_id": OTHER_ID, "key_alias": "other-key"},
})

BOTH_ROUTES = pytest.mark.parametrize("route", [
    pytest.param("litellm_metadata", id="messages"),
    pytest.param("metadata", id="chat"),
])


def request_data(key, call, route):
    data = guardrail_data(headers=call.headers, metadata_key=route, metadata=call.body)
    data[route].update(key.recorded_fields())
    data["user"] = "end-user"
    return data


class Usage(dict):
    """Usage readable by key and by attribute, as both hooks read it."""

    def __init__(self):
        super().__init__(prompt_tokens=5, completion_tokens=10, total_tokens=15)
        self.__dict__.update(self)


async def check(key, call, route):
    return await ReveniumGuardrail(guardrail_name="revenium").async_pre_call_hook(
        user_api_key_dict=key.auth_object(), cache=MagicMock(), data=request_data(key, call, route),
        call_type="completion")


async def refused(key, call, route):
    with pytest.raises(HTTPException) as raised:
        await check(key, call, route)
    return raised.value.status_code == 429


async def guardrail_success(key, call, route):
    with patch.object(gmod, "submit_ai_event") as submit, \
            patch.object(gmod, "run_async_in_thread", side_effect=drive_metering):
        await ReveniumGuardrail(guardrail_name="revenium").async_post_call_success_hook(
            data=request_data(key, call, route), user_api_key_dict=key.auth_object(),
            response=GuardrailResponse(usage=Usage()))
    return submitted_args(submit)["subscriber"]


async def guardrail_failure(key, call, route):
    with patch.object(gmod, "submit_ai_event") as submit, \
            patch.object(gmod, "run_async_in_thread", side_effect=drive_metering):
        await ReveniumGuardrail(guardrail_name="revenium").async_post_call_failure_hook(
            request_data=after_pre_call(request_data(key, call, route)),
            original_exception=Exception("provider error"), user_api_key_dict=key.auth_object())
    return submitted_args(submit)["subscriber"]


async def guardrail_streamed(key, call, route):
    guardrail = ReveniumGuardrail(guardrail_name="revenium", event_hook=["pre_call", "post_call"], default_on=True)
    with patch.object(gmod, "submit_ai_event") as submit, \
            patch.object(gmod, "run_async_in_thread", side_effect=drive_metering):
        await guardrail.async_log_success_event(
            logging_kwargs_from(request_data(key, call, route)), GuardrailResponse(usage=Usage()), NOW, LATER)
    return submitted_args(submit)["subscriber"]


def new_callback():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return mw.MiddlewareHandler()


def callback_record(event, key, call, route, response):
    kwargs = {"model": "gpt-4o-mini", "litellm_params": request_data(key, call, route)}
    with patch.object(mw, "submit_ai_event") as submit, \
            patch.object(mw, "run_async_in_thread", side_effect=drive_metering):
        run_hook(getattr(new_callback(), event)(kwargs, response, NOW, LATER))
    return submitted_args(submit)["subscriber"]


async def callback_success(key, call, route):
    return callback_record("async_log_success_event", key, call, route, SubscriptableResponse("id-1", Usage()))


async def callback_failure(key, call, route):
    return callback_record("async_log_failure_event", key, call, route, Exception("provider error"))


async def callback_embedding(key, call, route):
    container = {**request_data(key, call, route), "proxy_server_request": {"headers": call.headers}}
    return mw.request_attribution(container)["subscriber"]


ALL_RECORDS = pytest.mark.parametrize("record", [
    pytest.param(guardrail_success, id="guardrail-success"),
    pytest.param(guardrail_failure, id="guardrail-failure"),
    pytest.param(guardrail_streamed, id="guardrail-streamed"),
    pytest.param(callback_success, id="callback-success"),
    pytest.param(callback_failure, id="callback-failure"),
    pytest.param(callback_embedding, id="callback-embedding"),
])


def identity(subscriber):
    return {field: subscriber[field] for field in ("id", "email") if field in subscriber}


@pytest.fixture(autouse=True)
def _default_settings_and_no_metering_owner(monkeypatch):
    for name in (SETTING, "REVENIUM_LITELLM_PIN_ORGANIZATION_TO_KEY_TEAM", "REVENIUM_CIRCUIT_BREAKER_ENABLED",
                 "REVENIUM_BYPASS"):
        monkeypatch.delenv(name, raising=False)
    _metering_owner.reset_metering_owner()
    yield
    _metering_owner.reset_metering_owner()


@pytest.fixture
def pinned(monkeypatch):
    monkeypatch.setenv(SETTING, "true")


@pytest.fixture
def limits(monkeypatch):
    """Seeds one cached limit; nothing is fetched or polled."""

    def seed(rule, department_blocks=None):
        monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")
        for name, value in {
            "_cached_rules": [{"ruleId": 1, "name": "Monthly", "metricType": "TOTAL_COST", "threshold": 50.0,
                               "currentValue": 60.0, "breached": True, "shadowMode": False, **rule}],
            "_cached_org_unit_blocks": department_blocks or {},
            "_cached_org_unit_block_balances": {},
            "_cached_org_unit_warnings": {},
            "_cache_timestamp": float("inf"),
            "_cache_initialized": True,
            "_load_cache_from_disk": lambda: None,
            "_ensure_poller_running": lambda: None,
            "_fetch_rules": lambda: None,
        }.items():
            monkeypatch.setattr(enforcement, name, value)

    return seed


@pytest.fixture
def over_a_personal_limit(limits):
    def seed(person):
        limits({"groupBy": "SUBSCRIBER", "groupBreakdown": [
            {"groupValue": value, "currentValue": 60.0 if value == person else 5.0, "breached": value == person}
            for value in (OWNER, OWNER_ID, OTHER, OTHER_ID)
        ]})

    return seed


@BOTH_ROUTES
@pytest.mark.asyncio
class TestTheCheckFollowsTheOwner:
    @pytest.mark.parametrize("call", CALLS_NAMING_OTHER)
    async def test_a_personal_limit(self, pinned, over_a_personal_limit, route, call):
        over_a_personal_limit(OWNER)
        assert await refused(OWNED_KEY, call, route)

    async def test_a_department_limit(self, pinned, limits, route):
        limits({"departmentId": 42}, department_blocks={OWNER: 1})
        assert await refused(OWNED_KEY, NAMES_OTHER, route)

    async def test_an_id_in_the_key_metadata_does_not_change_the_person(self, pinned, over_a_personal_limit, route):
        over_a_personal_limit(OWNER)
        key = OWNED_KEY._replace(metadata={"revenium_user_id": OTHER_ID, "email": OTHER})
        assert await refused(key, Call(), route)

    @pytest.mark.parametrize("call", CALLS_NAMING_OTHER)
    async def test_an_owner_without_an_email_is_checked_by_user_id(self, pinned, over_a_personal_limit, route, call):
        over_a_personal_limit(OWNER_ID)
        assert await refused(OWNER_WITHOUT_EMAIL, call, route)

    async def test_an_owner_without_an_email_has_no_department_limit(self, pinned, limits, route):
        limits({"departmentId": 42}, department_blocks={OWNER: 1, OTHER: 1})
        assert (await check(OWNER_WITHOUT_EMAIL, NAMES_OTHER, route))["model"] == "gpt-4o-mini"

    @pytest.mark.parametrize("key", [KEY_WITHOUT_OWNER, MASTER_KEY], ids=["no-owner", "master-key"])
    async def test_a_key_without_an_owner_is_checked_as_the_person_named(
        self, pinned, over_a_personal_limit, route, key
    ):
        over_a_personal_limit(OTHER)
        assert await refused(key, NAMES_OTHER, route)

    async def test_key_fields_in_the_body_do_not_change_the_person(self, pinned, over_a_personal_limit, route):
        over_a_personal_limit(OWNER)
        assert await refused(OWNED_KEY, BODY_WITH_KEY_FIELDS, route)


@BOTH_ROUTES
@pytest.mark.asyncio
class TestTheRecordNamesTheOwner:
    @ALL_RECORDS
    @pytest.mark.parametrize("call", CALLS_NAMING_OTHER)
    async def test_by_email_with_no_id(self, pinned, record, route, call):
        subscriber = await record(OWNED_KEY, call, route)
        assert identity(subscriber) == {"email": OWNER}
        assert subscriber["credential"]["name"] == KEY_ALIAS

    @ALL_RECORDS
    async def test_by_user_id_when_litellm_has_no_email(self, pinned, record, route):
        assert identity(await record(OWNER_WITHOUT_EMAIL, NAMES_OTHER, route)) == {"id": OWNER_ID}

    @ALL_RECORDS
    @pytest.mark.parametrize("user_id", [None, "another-user-id", PLACEHOLDER_USER_ID])
    async def test_by_email_whatever_the_user_id(self, pinned, record, route, user_id):
        key = OWNED_KEY._replace(user_id=user_id)
        assert identity(await record(key, NAMES_OTHER, route)) == {"email": OWNER}

    @ALL_RECORDS
    async def test_the_key_metadata_supplies_neither_person_nor_credential(self, pinned, record, route):
        key = OWNED_KEY._replace(alias=None, metadata={
            "revenium_user_id": OTHER_ID, "email": OTHER, "revenium_key_name": "other-key"})
        subscriber = await record(key, Call(), route)
        assert identity(subscriber) == {"email": OWNER}
        assert not subscriber.get("credential", {}).get("name")

    @ALL_RECORDS
    @pytest.mark.parametrize("key", [KEY_WITHOUT_OWNER, MASTER_KEY], ids=["no-owner", "master-key"])
    async def test_a_key_without_an_owner_records_the_person_named(self, pinned, record, route, key):
        assert identity(await record(key, NAMES_OTHER, route)) == {"email": OTHER}

    async def test_a_callback_failure_for_an_unnamed_key_keeps_the_key_hash(self, pinned, route):
        subscriber = await callback_failure(OWNED_KEY._replace(alias=None), NAMES_OTHER, route)
        assert subscriber == {"email": OWNER, "credential": {"name": None, "value": KEY_HASH}}


@ALL_RECORDS
@pytest.mark.asyncio
async def test_key_fields_in_a_messages_body_are_not_recorded(pinned, record):
    subscriber = await record(OWNED_KEY, BODY_WITH_KEY_FIELDS, "litellm_metadata")
    assert identity(subscriber) == {"email": OWNER}
    assert subscriber["credential"]["name"] == KEY_ALIAS
    assert subscriber["credential"]["value"] in (KEY_ALIAS, KEY_HASH)


def set_or_unset(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(SETTING, value)


@BOTH_ROUTES
@pytest.mark.parametrize("value", [None, "", "false", "enabled"], ids=["unset", "blank", "off", "unrecognised"])
@pytest.mark.asyncio
class TestWithoutThePin:
    async def test_the_person_named_is_checked(self, monkeypatch, over_a_personal_limit, route, value):
        set_or_unset(monkeypatch, value)
        over_a_personal_limit(OTHER)
        assert await refused(OWNED_KEY, NAMES_OTHER, route)

    @ALL_RECORDS
    async def test_the_person_named_is_recorded(self, monkeypatch, record, route, value):
        set_or_unset(monkeypatch, value)
        assert identity(await record(OWNED_KEY, NAMES_OTHER, route)) == {"email": OTHER}


def embedding(**fields):
    litellm.embedding(model="openai/text-embedding-3-small", input="hi", mock_response=[0.1], **fields)


def streamed_text_completion(**fields):
    for _ in litellm.text_completion(model="hosted_vllm/m", prompt="hi", stream=True, api_base="http://localhost",
                                     mock_response="hello", **fields):
        pass


@pytest.mark.parametrize("make_call", [embedding, streamed_text_completion], ids=["embedding", "streamed-text"])
@pytest.mark.parametrize("usage_metadata", [
    {"subscriber": {"id": OTHER_ID, "email": OTHER, "credential": {"name": "other-key", "value": "other-key"}}},
    {"subscriber_id": OTHER_ID, "subscriber_email": OTHER, "subscriber_credential": "other-key"},
    {"subscriberId": OTHER_ID, "subscriberEmail": OTHER, "subscriberCredential": "other-key"},
], ids=["nested", "flat", "flat-camel-case"])
class TestTheClientWrapperRecord:
    """The rows the client wrapper writes for a gateway, whose request body can carry ``usage_metadata``."""

    GATEWAY = {"proxy_server_request": {"headers": {}, "body": {}}}

    @staticmethod
    def _recorded_subscriber(metered_rows):
        rows = metered_rows("PYTHON")
        assert len(rows) == 1
        return rows[0].get("subscriber")

    @pytest.mark.parametrize("callback_configured", [True, False], ids=["callback", "no-callback"])
    def test_a_gateway_call_names_the_owner(
        self, pinned, monkeypatch, metered_rows, make_call, usage_metadata, callback_configured
    ):
        monkeypatch.setattr(_metering_owner, "callback_is_configured", lambda: callback_configured)
        monkeypatch.setattr(client_middleware, "proxy_meters_request", lambda kwargs: False)

        make_call(usage_metadata=dict(usage_metadata), metadata=OWNED_KEY.recorded_fields(), **self.GATEWAY)

        assert self._recorded_subscriber(metered_rows) == {
            "email": OWNER, "credential": {"name": KEY_ALIAS, "value": KEY_ALIAS}}

    @pytest.mark.parametrize("setting, gateway", [("true", {}), ("false", GATEWAY)], ids=["direct", "setting-off"])
    def test_other_calls_keep_their_usage_metadata(
        self, monkeypatch, metered_rows, make_call, usage_metadata, setting, gateway
    ):
        monkeypatch.setenv(SETTING, setting)

        make_call(usage_metadata=dict(usage_metadata), metadata=OWNED_KEY.recorded_fields(), **gateway)

        as_sent = client_middleware.extract_subscriber_from_metadata(usage_metadata)
        assert self._recorded_subscriber(metered_rows) == (as_sent or None)


SECOND_GUARDRAIL = "revenium-on-request"
CLIENT_WRAPPER = guardrail_proxy_tests.CLIENT_WRAPPER_SOURCE
GUARDRAIL = guardrail_proxy_tests.GUARDRAIL_SOURCE
CHAT = {"model": guardrail_proxy_tests.CHAT_ALIAS, "messages": guardrail_proxy_tests.MESSAGES}
STREAMED_CHAT = {**CHAT, "stream": True}
TEXT_ANSWERED_PLAINLY = {"model": guardrail_proxy_tests.PLAIN_ANSWER_ALIAS, "prompt": "hi"}
OWNER_WITH_CREDENTIAL = {"email": OWNER, "credential": {"name": KEY_ALIAS, "value": KEY_ALIAS}}


def _leave_after_the_first_chunk(client, path, json):
    with client.stream("POST", path, json=json) as response:
        next(response.iter_lines())
    return response


def _two_guardrails_config(upstream):
    config = guardrail_proxy_tests._readme_config(upstream, {})
    [every_request] = config["guardrails"]
    on_request = {"guardrail_name": SECOND_GUARDRAIL,
                  "litellm_params": {**every_request["litellm_params"], "mode": "post_call", "default_on": False}}
    return {**config, "guardrails": [every_request, on_request]}


@pytest.fixture(scope="module")
def two_guardrails_proxy(tmp_path_factory):
    """A proxy whose key opted out of the guardrail that owns metering, beside one that runs when named."""
    upstream = start_upstream()
    config_path = tmp_path_factory.mktemp("two_guardrails") / "config.yaml"
    config_path.write_text(yaml.safe_dump(_two_guardrails_config(upstream)))
    callback_lists = {name: list(value) for name, value in guardrail_proxy_tests._callback_lists().items()}
    previous_router = proxy_server.llm_router
    asyncio.run(proxy_server.initialize(config=str(config_path)))
    metering_owner = _metering_owner._owner
    proxy_server.app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_email=OWNER, user_id=OWNER_ID, key_alias=KEY_ALIAS,
        metadata={"opted_out_global_guardrails": ["revenium"]})
    try:
        yield TestClient(proxy_server.app), metering_owner
    finally:
        del proxy_server.app.dependency_overrides[user_api_key_auth]
        for name, value in guardrail_proxy_tests._callback_lists().items():
            value[:] = callback_lists.get(name, [])
        proxy_server.llm_router = previous_router
        _metering_owner.reset_metering_owner()
        upstream.shutdown()


@pytest.mark.parametrize("usage_metadata", [
    None,
    {"subscriber": {"id": OTHER_ID, "email": OTHER, "credential": {"name": "other-key", "value": "other-key"}}},
    {"subscriber_id": OTHER_ID, "subscriber_email": OTHER, "subscriber_credential": "other-key"},
    {"credential_alias": "other-key"},
], ids=["none", "nested", "flat", "credential-alias"])
class TestACallASecondGuardrailRecords:
    @pytest.fixture
    def recorded(self, two_guardrails_proxy, metered_rows, usage_metadata):
        client, metering_owner = two_guardrails_proxy
        _metering_owner.register_metering_guardrail(metering_owner)

        def call(path, body, *sources, status=200, send=TestClient.post):
            extra = {} if usage_metadata is None else {"usage_metadata": usage_metadata}
            response = send(client, path, json={**body, **extra, "guardrails": [SECOND_GUARDRAIL]})
            assert response.status_code == status, response.text
            for source in sources:
                rows = metered_rows(source)
            assert sorted(row["middleware_source"] for row in rows) == sorted(sources)
            return {row["middleware_source"]: row for row in rows}

        return call

    def test_an_embedding_names_the_owner_on_that_guardrails_row_only(self, pinned, recorded):
        embedding_body = {"model": guardrail_proxy_tests.EMBEDDING_ALIAS, "input": ["hi"]}
        rows = recorded("/v1/embeddings", embedding_body, GUARDRAIL, CLIENT_WRAPPER)

        assert rows[GUARDRAIL]["transaction_id"] != rows[CLIENT_WRAPPER]["transaction_id"]
        assert rows[GUARDRAIL]["subscriber"] == OWNER_WITH_CREDENTIAL
        assert rows[CLIENT_WRAPPER].get("subscriber") is None
        assert "credential_alias" not in rows[CLIENT_WRAPPER]

    @pytest.mark.parametrize("path, body", [
        pytest.param("/v1/chat/completions", CHAT, id="chat"),
        pytest.param("/v1/chat/completions", STREAMED_CHAT, id="chat-streamed"),
        pytest.param("/v1/completions", TEXT_ANSWERED_PLAINLY, id="text"),
        pytest.param("/v1/completions", {**TEXT_ANSWERED_PLAINLY, "stream": 1}, id="text-stream-one"),
        pytest.param("/v1/completions", {**TEXT_ANSWERED_PLAINLY, "stream": "true"}, id="text-stream-string-true"),
    ])
    def test_a_completion_names_the_owner_on_both_rows_of_its_one_transaction(self, pinned, recorded, path, body):
        rows = recorded(path, body, GUARDRAIL, CLIENT_WRAPPER)

        assert rows[GUARDRAIL]["transaction_id"] == rows[CLIENT_WRAPPER]["transaction_id"]
        assert rows[GUARDRAIL]["subscriber"] == OWNER_WITH_CREDENTIAL
        assert rows[CLIENT_WRAPPER]["subscriber"] == OWNER_WITH_CREDENTIAL

    def test_a_chat_stream_the_caller_leaves_early_has_one_row_and_it_names_the_owner(self, pinned, recorded):
        rows = recorded("/v1/chat/completions", STREAMED_CHAT, CLIENT_WRAPPER, send=_leave_after_the_first_chunk)

        assert rows[CLIENT_WRAPPER]["subscriber"] == OWNER_WITH_CREDENTIAL

    @pytest.mark.parametrize("path, body", [
        pytest.param("/v1/completions", {"model": guardrail_proxy_tests.CHAT_ALIAS, "prompt": "hi", "stream": True},
                     id="text-streamed"),
        pytest.param("/v1/responses",
                     {"model": guardrail_proxy_tests.RESPONSES_BRIDGE_ALIAS, "input": "hi", "stream": True},
                     id="responses-streamed"),
    ])
    def test_a_stream_that_guardrail_leaves_has_one_row_and_it_names_the_owner(self, pinned, recorded, path, body):
        rows = recorded(path, body, CLIENT_WRAPPER)

        assert rows[CLIENT_WRAPPER]["subscriber"] == OWNER_WITH_CREDENTIAL

    def test_a_refused_call_has_one_row_and_it_names_the_owner(self, pinned, recorded):
        body = {**CHAT, "model": guardrail_proxy_tests.REFUSED_TEXT_ALIAS}
        rows = recorded("/v1/chat/completions", body, CLIENT_WRAPPER, status=400)

        assert rows[CLIENT_WRAPPER]["stop_reason"] == "ERROR"
        assert rows[CLIENT_WRAPPER]["subscriber"] == OWNER_WITH_CREDENTIAL

    def test_without_the_pin_the_client_wrapper_row_is_as_the_call_sent_it(self, recorded, usage_metadata):
        embedding_body = {"model": guardrail_proxy_tests.EMBEDDING_ALIAS, "input": ["hi"]}
        rows = recorded("/v1/embeddings", embedding_body, GUARDRAIL, CLIENT_WRAPPER)

        as_sent = client_middleware.extract_subscriber_from_metadata(usage_metadata or {})
        assert rows[CLIENT_WRAPPER].get("subscriber") == (as_sent or None)
        assert rows[CLIENT_WRAPPER].get("credential_alias") == (usage_metadata or {}).get("credential_alias")


CALLBACK = "PROXY"
NAMES_OTHER_IN_LITELLM_METADATA = {"user_api_key_user_email": OTHER, "user_api_key_user_id": OTHER_ID}


@pytest.fixture
def callback_proxy(tmp_path, monkeypatch):
    """A proxy whose only Revenium entry is the deprecated callback.

    One event loop serves every request, because LiteLLM records a pass-through call after answering it.
    """
    upstream = start_upstream()
    config = guardrail_proxy_tests._readme_config(upstream, {
        "litellm_settings": {"callbacks": ["revenium_middleware.litellm.proxy.middleware.proxy_handler_instance"]}})
    del config["guardrails"]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    for name in guardrail_proxy_tests._callback_lists():
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(proxy_server, "llm_router", proxy_server.llm_router)
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(
        user_email=OWNER, user_id=OWNER_ID, key_alias=KEY_ALIAS))
    asyncio.run(proxy_server.initialize(config=str(config_path)))
    # LiteLLM does this as a proxy starts. A chat call does it too, a pass-through call does not.
    for callback in litellm.callbacks:
        litellm.logging_callback_manager.add_litellm_async_success_callback(callback)
    client = TestClient(proxy_server.app)
    try:
        with start_blocking_portal() as client.portal:
            yield client
    finally:
        upstream.shutdown()


@pytest.mark.parametrize("litellm_metadata", [
    pytest.param(NAMES_OTHER_IN_LITELLM_METADATA, id="object"),
    pytest.param(json.dumps(NAMES_OTHER_IN_LITELLM_METADATA), id="json-string"),
])
class TestACallNamingAnotherOwnerInLiteLLMMetadata:
    @pytest.mark.parametrize("path, body, source", [
        pytest.param("/v1/chat/completions", CHAT, CALLBACK, id="chat"),
        pytest.param("/v1/embeddings", {"model": guardrail_proxy_tests.EMBEDDING_ALIAS, "input": ["hi"]},
                     CLIENT_WRAPPER, id="embedding"),
    ])
    def test_has_one_row_and_it_names_the_owner_of_its_key(
        self, pinned, callback_proxy, metered_rows, path, body, source, litellm_metadata
    ):
        response = callback_proxy.post(path, json={**body, "litellm_metadata": litellm_metadata})
        assert response.status_code == 200, response.text

        [row] = metered_rows(source)
        assert row["middleware_source"] == source
        assert row["subscriber"] == OWNER_WITH_CREDENTIAL


@pytest.mark.skipif(
    release_of(installed_version("litellm")) < (1, 97, 0),
    reason="LiteLLM before 1.97.0 records the key fields a pass-through call sends")
def test_a_pass_through_call_naming_another_owner_in_litellm_metadata_names_the_owner_of_its_key(
    pinned, callback_proxy, metered_rows, monkeypatch
):
    upstream = fake_anthropic_upstream.start_upstream({"input_tokens": 7, "output_tokens": 3})
    monkeypatch.setenv("ANTHROPIC_API_BASE", fake_anthropic_upstream.api_base(upstream))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-fake")
    try:
        response = callback_proxy.post("/anthropic/v1/messages", json={
            "model": fake_anthropic_upstream.UPSTREAM_MODEL, "max_tokens": 16,
            "messages": guardrail_proxy_tests.MESSAGES, "litellm_metadata": NAMES_OTHER_IN_LITELLM_METADATA})
        assert response.status_code == 200, response.text
        [row] = metered_rows(CALLBACK)
    finally:
        fake_anthropic_upstream.stop_upstreams([upstream])

    assert row["middleware_source"] == CALLBACK
    assert row["subscriber"] == OWNER_WITH_CREDENTIAL


def test_a_gateway_transcription_carries_no_usage_metadata(pinned):
    kwargs = {"proxy_server_request": {}, "metadata": OWNED_KEY.recorded_fields(),
              "usage_metadata": {"subscriber": {"email": OTHER}}}

    assert client_middleware._transcription_metadata(kwargs) is None
    assert "usage_metadata" not in kwargs


def new_guardrail(event_hook=None):
    return ReveniumGuardrail(guardrail_name="revenium", event_hook=event_hook)


def setting_messages(caplog):
    return [(record.levelname, record.getMessage()) for record in caplog.records
            if record.name == "revenium_middleware.extension" and SETTING in record.getMessage()]


def setting_warnings(caplog):
    return [message for level, message in setting_messages(caplog) if level == "WARNING"]


@BOTH_ROUTES
@pytest.mark.asyncio
class TestAnOwnerWithoutAnEmailIsWarnedAbout:
    @pytest.fixture(autouse=True)
    def _limits_and_no_key_warned_about(self, limits, monkeypatch):
        limits({"departmentId": 42})
        monkeypatch.setattr(gmod, "_keys_warned_without_owner_email", set())

    @staticmethod
    async def _said_checking(caplog, route, *keys):
        for key in keys:
            await check(key, Call(), route)
        return setting_warnings(caplog)

    @pytest.mark.parametrize("key, names", [
        pytest.param(OWNER_WITHOUT_EMAIL, (KEY_ALIAS, OWNER_ID), id="alias"),
        pytest.param(OWNER_WITHOUT_EMAIL._replace(alias=None), (OWNER_ID,), id="no-alias"),
    ])
    async def test_once_for_two_calls_on_a_key(self, pinned, caplog, route, key, names):
        [message] = await self._said_checking(caplog, route, key, key)
        assert "department limits do not apply" in message
        assert "Give that LiteLLM user an email" in message
        assert all(name in message for name in names)

    @pytest.mark.parametrize("alias", ["other-key", None], ids=["alias", "no-alias"])
    async def test_again_for_a_second_owner(self, pinned, caplog, route, alias):
        first = OWNER_WITHOUT_EMAIL._replace(alias=alias and KEY_ALIAS)
        second = OWNER_WITHOUT_EMAIL._replace(user_id=OTHER_ID, alias=alias)
        [_, message] = await self._said_checking(caplog, route, first, second)
        assert OTHER_ID in message

    async def test_until_the_limit_of_keys_is_reached(self, pinned, monkeypatch, caplog, route):
        monkeypatch.setattr(gmod, "_MAX_KEYS_WARNED_WITHOUT_OWNER_EMAIL", 2)
        keys = [OWNER_WITHOUT_EMAIL._replace(alias="key-{}".format(number)) for number in range(4)]
        first, second, last = await self._said_checking(caplog, route, *keys)
        assert "key-0" in first
        assert "key-1" in second
        assert "Further ones will not be named" in last
        assert len(gmod._keys_warned_without_owner_email) == 2

    async def test_when_a_keys_alias_is_the_owner_id_of_another_key(self, pinned, caplog, route):
        without_alias = OWNER_WITHOUT_EMAIL._replace(alias=None)
        named_after_that_owner = OWNER_WITHOUT_EMAIL._replace(user_id=OTHER_ID, alias=OWNER_ID)
        [_, message] = await self._said_checking(caplog, route, without_alias, named_after_that_owner)
        assert OTHER_ID in message

    async def test_and_a_warning_that_cannot_be_given_leaves_the_limit_check_as_it_is(
        self, pinned, monkeypatch, caplog, over_a_personal_limit, route
    ):
        def fail(*_):
            raise RuntimeError("no warning today")

        monkeypatch.setattr(gmod, "_warn_when_no_department_limit_applies", fail)
        over_a_personal_limit(OWNER_ID)
        assert await refused(OWNER_WITHOUT_EMAIL, Call(), route)
        over_a_personal_limit(OTHER_ID)
        assert (await check(OWNER_WITHOUT_EMAIL, Call(), route))["model"] == "gpt-4o-mini"
        assert "no warning today" in caplog.text
        assert "budget check failed" not in caplog.text

    async def test_without_the_key_or_its_hash(self, pinned, caplog, route):
        key_text = "sk-back-3918-fake"
        named_after_its_key = OWNER_WITHOUT_EMAIL._replace(alias=key_text)
        [message] = await self._said_checking(caplog, route, named_after_its_key)
        assert key_text not in message
        assert KEY_HASH not in message

    @pytest.mark.parametrize("key", [OWNED_KEY, KEY_WITHOUT_OWNER, MASTER_KEY],
                             ids=["owner-with-an-email", "no-owner", "master-key"])
    async def test_not_for_a_key_whose_owner_has_an_email_or_that_has_no_owner(self, pinned, caplog, route, key):
        assert await self._said_checking(caplog, route, key) == []

    @pytest.mark.parametrize("name, value", [
        (SETTING, "false"), ("REVENIUM_CIRCUIT_BREAKER_ENABLED", "false"), ("REVENIUM_BYPASS", "true"),
    ], ids=["setting-off", "limits-off", "bypassed"])
    async def test_not_when_the_setting_is_off_or_no_limit_is_checked(
        self, pinned, monkeypatch, caplog, route, name, value
    ):
        monkeypatch.setenv(name, value)
        assert await self._said_checking(caplog, route, OWNER_WITHOUT_EMAIL) == []

    @pytest.mark.parametrize("record", [callback_success, callback_failure, callback_embedding])
    async def test_not_by_the_callback(self, pinned, caplog, route, record):
        await record(OWNER_WITHOUT_EMAIL, Call(), route)
        assert setting_warnings(caplog) == []


class TestStartupMessages:
    @staticmethod
    def _messages(caplog, start):
        with caplog.at_level("INFO", logger="revenium_middleware.extension"):
            start()
        return setting_messages(caplog)

    @pytest.fixture
    def limits_on(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", "true")

    @pytest.mark.parametrize("start", [new_guardrail, new_callback], ids=["guardrail", "callback"])
    @pytest.mark.parametrize("value, level, text", [
        ("true", "INFO", "no owner"),
        ("enabled", "WARNING", "NOT pinned"),
    ])
    def test_on_and_unrecognised_are_said_by_both(
        self, monkeypatch, caplog, limits_on, start, value, level, text
    ):
        monkeypatch.setenv(SETTING, value)
        [(said_at, message)] = self._messages(caplog, start)
        assert said_at == level
        assert text in message

    @pytest.mark.parametrize("value", [None, "  "], ids=["unset", "blank"])
    @pytest.mark.parametrize("event_hook", [
        None, ["pre_call", "post_call"], Mode(default="post_call", tags={"team-a": "pre_call"}),
    ], ids=["every-hook", "pre-call", "per-tag"])
    def test_limits_without_a_decision_are_warned_about(self, monkeypatch, caplog, limits_on, value, event_hook):
        set_or_unset(monkeypatch, value)
        [(level, message)] = self._messages(caplog, lambda: new_guardrail(event_hook))
        assert level == "WARNING"
        assert "not set" in message

    @pytest.mark.parametrize("environment, event_hook", [
        ({SETTING: "false"}, None),
        ({"REVENIUM_CIRCUIT_BREAKER_ENABLED": "false"}, None),
        ({"REVENIUM_BYPASS": "true"}, None),
        ({}, "post_call"),
    ], ids=["explicitly-off", "limits-off", "bypassed", "post-call-only"])
    def test_nothing_is_said_when_decided_or_when_nothing_is_checked(
        self, monkeypatch, caplog, limits_on, environment, event_hook
    ):
        for name, value in environment.items():
            monkeypatch.setenv(name, value)
        assert self._messages(caplog, lambda: new_guardrail(event_hook)) == []

    def test_the_callback_checks_no_limit_so_it_does_not_warn(self, caplog, limits_on):
        assert self._messages(caplog, new_callback) == []
