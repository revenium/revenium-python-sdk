"""The flat subscriber keywords of the media create methods reach Revenium inside ``subscriber``.

``create_audio``, ``create_image`` and ``create_video`` (sync and async) accept
``subscriber_email`` and ``subscriber_id``. The metering API declares only the
nested ``subscriber`` object on ``/v2/ai/audio``, ``/v2/ai/images`` and
``/v2/ai/video``, so the request JSON must carry them as ``subscriber.email``
and ``subscriber.id`` and never as top-level ``subscriberEmail`` or
``subscriberId`` (BACK-6831). Each test reads the JSON a real metering client
puts on the wire, with only the HTTP transport mocked.
"""
import asyncio
import copy
import json

import httpx
import pytest

from revenium_middleware._metering import AsyncReveniumMetering, ReveniumMetering

_TIMESTAMP = "2026-01-01T00:00:00Z"

_SHARED_REQUIRED = {
    "model": "test-model",
    "provider": "test-provider",
    "request_duration": 120,
    "request_time": _TIMESTAMP,
    "response_time": _TIMESTAMP,
}

REQUIRED_BY_ENDPOINT = {
    "audio": {**_SHARED_REQUIRED, "transaction_id": "txn-audio", "duration_seconds": 3.5},
    "image": {
        **_SHARED_REQUIRED,
        "transaction_id": "txn-image",
        "requested_image_count": 1,
        "actual_image_count": 1,
    },
    "video": {**_SHARED_REQUIRED, "transaction_id": "txn-video", "duration_seconds": 8.0},
}

MEDIA_ENDPOINTS = sorted(REQUIRED_BY_ENDPOINT)
CLIENT_MODES = ["sync", "async"]

FLAT_SUBSCRIBER = {"subscriber_email": "user@example.com", "subscriber_id": "sub-42"}


def _sent_json(mode, endpoint, **kwargs):
    """Return the JSON body of the one request a real client sends for this call."""
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"id": "evt-1"})

    transport = httpx.MockTransport(handler)
    call_kwargs = {**REQUIRED_BY_ENDPOINT[endpoint], **kwargs}
    method_name = "create_%s" % endpoint
    if mode == "sync":
        client = ReveniumMetering(api_key="test-key", http_client=httpx.Client(transport=transport), max_retries=0)
        getattr(client.ai, method_name)(**call_kwargs)
    else:
        client = AsyncReveniumMetering(
            api_key="test-key", http_client=httpx.AsyncClient(transport=transport), max_retries=0
        )
        asyncio.run(getattr(client.ai, method_name)(**call_kwargs))
    assert len(requests) == 1, "expected exactly one metering request"
    return json.loads(requests[0].content)


@pytest.mark.parametrize("mode", CLIENT_MODES)
@pytest.mark.parametrize("endpoint", MEDIA_ENDPOINTS)
class TestFlatSubscriberIsSentNested:
    def test_flat_email_and_id_are_sent_inside_subscriber(self, endpoint, mode):
        body = _sent_json(mode, endpoint, **FLAT_SUBSCRIBER)

        assert body["subscriber"] == {"email": "user@example.com", "id": "sub-42"}
        assert "subscriberEmail" not in body
        assert "subscriberId" not in body

    def test_flat_email_alone_is_sent_as_the_subscriber_email(self, endpoint, mode):
        body = _sent_json(mode, endpoint, subscriber_email="user@example.com")

        assert body["subscriber"] == {"email": "user@example.com"}
        assert "subscriberEmail" not in body

    def test_flat_id_alone_is_sent_as_the_subscriber_id(self, endpoint, mode):
        body = _sent_json(mode, endpoint, subscriber_id="sub-42")

        assert body["subscriber"] == {"id": "sub-42"}
        assert "subscriberId" not in body

    def test_flat_integer_id_is_sent_as_the_subscriber_id(self, endpoint, mode):
        body = _sent_json(mode, endpoint, subscriber_id=12345)

        assert body["subscriber"] == {"id": 12345}
        assert "subscriberId" not in body

    def test_nested_subscriber_wins_over_the_flat_keywords(self, endpoint, mode):
        body = _sent_json(
            mode,
            endpoint,
            subscriber={"id": "nested-1", "email": "nested@example.com"},
            **FLAT_SUBSCRIBER,
        )

        assert body["subscriber"] == {"id": "nested-1", "email": "nested@example.com"}
        assert "subscriberEmail" not in body
        assert "subscriberId" not in body

    def test_flat_keyword_fills_only_what_the_nested_subscriber_lacks(self, endpoint, mode):
        body = _sent_json(
            mode,
            endpoint,
            subscriber={"id": "nested-1", "credential": {"name": "key-a", "value": "sk-1"}},
            **FLAT_SUBSCRIBER,
        )

        assert body["subscriber"] == {
            "id": "nested-1",
            "email": "user@example.com",
            "credential": {"name": "key-a", "value": "sk-1"},
        }

    def test_blank_nested_value_is_filled_by_the_flat_keyword(self, endpoint, mode):
        body = _sent_json(mode, endpoint, subscriber={"email": "  "}, subscriber_email="user@example.com")

        assert body["subscriber"] == {"email": "user@example.com"}

    def test_blank_flat_keywords_send_no_subscriber(self, endpoint, mode):
        body = _sent_json(mode, endpoint, subscriber_email="", subscriber_id="   ")

        assert "subscriber" not in body
        assert "subscriberEmail" not in body
        assert "subscriberId" not in body

    def test_no_subscriber_input_sends_no_subscriber(self, endpoint, mode):
        body = _sent_json(mode, endpoint)

        assert "subscriber" not in body
        assert "subscriberEmail" not in body
        assert "subscriberId" not in body

    def test_flat_identity_keeps_the_credential_alias_off_the_subscriber(self, endpoint, mode):
        body = _sent_json(mode, endpoint, subscriber_id="sub-42", credential_alias="prod-key-alias")

        assert body["subscriber"] == {"id": "sub-42"}
        assert "credentialAlias" not in body

    def test_credential_alias_still_names_a_subscriber_without_identity(self, endpoint, mode):
        body = _sent_json(mode, endpoint, subscriber_email="", credential_alias="prod-key-alias")

        assert body["subscriber"] == {"credential": {"name": "prod-key-alias"}}

    def test_callers_subscriber_dict_is_not_modified(self, endpoint, mode):
        subscriber = {"id": "nested-1", "credential": {"name": "key-a"}}
        before = copy.deepcopy(subscriber)

        _sent_json(mode, endpoint, subscriber=subscriber, **FLAT_SUBSCRIBER)

        assert subscriber == before
