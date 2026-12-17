"""Removing Revenium metadata from the options of a client's request, the one method every Perplexity request goes through."""
import asyncio
import logging
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from openai._compat import model_copy
from openai._models import FinalRequestOptions

from revenium_middleware._core.perplexity_usage_metadata import (
    base_url_names_perplexity,
    request_without_usage_metadata,
    without_usage_metadata,
)
from revenium_middleware.perplexity.patching import request_strip_wrapper

METADATA = {"subscriber": {"email": "jane.doe@example.com"}}
CAST_TO = object()


def _options(extra_json):
    return FinalRequestOptions(method="post", url="/anything", json_data={"model": "sonar"}, extra_json=extra_json)


class _Uncopyable(SimpleNamespace):
    def __copy__(self):
        raise TypeError("cannot be copied")


def _failing_copy(_model):
    raise RuntimeError("copy failed")


def _sent_options(wrapper, options):
    sent = []
    wrapper(lambda cast_to, opts, **kwargs: sent.append(opts), SimpleNamespace(), (CAST_TO, options), {})
    return sent[0]


class TestWithoutUsageMetadata:
    @pytest.mark.parametrize("extra_json", [None, {}, {"search_mode": "web"}], ids=["none", "empty", "other_keys"])
    def test_options_without_metadata_are_passed_on_as_the_same_object(self, extra_json):
        options = _options(extra_json)

        assert without_usage_metadata(options, model_copy) is options

    @pytest.mark.parametrize("mapping", [dict, MappingProxyType], ids=["dict", "mapping_proxy"])
    def test_metadata_is_removed_into_a_new_dict_and_the_callers_mapping_is_left_intact(self, mapping):
        callers = mapping({"usage_metadata": METADATA, "search_mode": "web"})
        options = _options(callers)

        stripped = without_usage_metadata(options, model_copy)

        assert stripped is not options
        assert stripped.extra_json == {"search_mode": "web"}
        assert type(stripped.extra_json) is dict
        assert dict(callers) == {"usage_metadata": METADATA, "search_mode": "web"}
        assert options.extra_json == {"usage_metadata": METADATA, "search_mode": "web"}
        assert stripped.json_data == {"model": "sonar"}

    @pytest.mark.parametrize("copy_helper", [_failing_copy, None], ids=["helper_raises", "no_helper"])
    def test_a_shallow_copy_is_used_when_the_providers_copy_helper_fails_or_is_missing(self, copy_helper):
        options = _options({"usage_metadata": METADATA})

        stripped = without_usage_metadata(options, copy_helper)

        assert stripped.extra_json == {}
        assert options.extra_json == {"usage_metadata": METADATA}


class TestRequestWithoutUsageMetadata:
    def test_options_passed_by_keyword_are_replaced_by_keyword(self):
        options = _options({"usage_metadata": METADATA})

        args, kwargs = request_without_usage_metadata((CAST_TO,), {"options": options, "stream": True}, model_copy)

        assert args == (CAST_TO,)
        assert kwargs["options"].extra_json == {}
        assert kwargs["stream"] is True

    def test_options_passed_by_position_are_replaced_in_place(self):
        options = _options({"usage_metadata": METADATA})

        args, kwargs = request_without_usage_metadata((CAST_TO, options), {"stream": False}, model_copy)

        assert args[0] is CAST_TO
        assert args[1].extra_json == {}
        assert kwargs == {"stream": False}

    def test_options_that_cannot_be_copied_go_out_unchanged_with_a_debug_record(self, caplog):
        options = _Uncopyable(extra_json={"usage_metadata": METADATA})

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            args, kwargs = request_without_usage_metadata((CAST_TO, options), {}, _failing_copy)

        assert args[1] is options
        assert options.extra_json == {"usage_metadata": METADATA}
        assert "could not be removed" in caplog.text


class TestRequestStripWrapper:
    def test_a_request_with_metadata_reaches_the_client_without_it(self):
        wrapper = request_strip_wrapper(model_copy, lambda client: True)

        sent = _sent_options(wrapper, _options({"usage_metadata": METADATA, "search_mode": "web"}))

        assert sent.extra_json == {"search_mode": "web"}

    def test_a_request_without_metadata_reaches_the_client_as_the_same_options_object(self):
        wrapper = request_strip_wrapper(model_copy, lambda client: True)
        options = _options({"search_mode": "web"})

        assert _sent_options(wrapper, options) is options

    def test_a_client_that_does_not_send_to_perplexity_keeps_its_metadata(self):
        wrapper = request_strip_wrapper(model_copy, lambda client: False)
        options = _options({"usage_metadata": METADATA})

        assert _sent_options(wrapper, options) is options

    def test_both_copies_failing_still_sends_the_request_and_raises_nothing(self, caplog):
        wrapper = request_strip_wrapper(_failing_copy, lambda client: True)
        options = _Uncopyable(extra_json={"usage_metadata": METADATA})

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            sent = _sent_options(wrapper, options)

        assert sent is options
        assert "could not be removed" in caplog.text

    def test_a_client_whose_address_check_raises_still_sends_the_request_and_raises_nothing(self, caplog):
        def address_check_fails(client):
            raise RuntimeError("address check failed")

        wrapper = request_strip_wrapper(model_copy, address_check_fails)
        options = _options({"usage_metadata": METADATA})

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            sent = _sent_options(wrapper, options)

        assert sent is options
        assert "address check failed" in caplog.text

    def test_the_clients_own_error_reaches_the_caller(self):
        wrapper = request_strip_wrapper(model_copy, lambda client: True)

        def provider_error(cast_to, options):
            raise ValueError("from the provider")

        with pytest.raises(ValueError, match="from the provider"):
            wrapper(provider_error, SimpleNamespace(), (CAST_TO, _options({"usage_metadata": METADATA})), {})


class _ClientWhoseAddressCannotBeRead:
    @property
    def base_url(self):
        raise RuntimeError("base_url failed")


class TestOpenAIIntegrationRequestStrip:
    def test_an_openai_client_whose_base_url_raises_still_sends_the_request(self, caplog):
        from revenium_middleware.openai.middleware import perplexity_request_strip_wrapper
        options = _options({"usage_metadata": METADATA})
        sent = []

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            perplexity_request_strip_wrapper(
                lambda cast_to, opts: sent.append(opts), _ClientWhoseAddressCannotBeRead(), (CAST_TO, options), {})

        assert sent == [options]
        assert "base_url failed" in caplog.text

    def test_a_native_client_request_reaches_perplexity_without_metadata(self):
        from perplexity._models import FinalRequestOptions as NativeRequestOptions
        from revenium_middleware.openai.middleware import native_perplexity_request_strip_wrapper
        callers = {"usage_metadata": METADATA, "search_mode": "web"}
        options = NativeRequestOptions(method="post", url="/search", json_data={"query": "hi"}, extra_json=callers)

        sent = _sent_options(native_perplexity_request_strip_wrapper, options)

        assert sent.extra_json == {"search_mode": "web"}
        assert sent.json_data == {"query": "hi"}
        assert callers == {"usage_metadata": METADATA, "search_mode": "web"}

    def test_a_native_client_request_that_cannot_be_copied_goes_out_unchanged_with_only_a_debug_record(
            self, caplog):
        from revenium_middleware.openai.middleware import native_perplexity_request_strip_wrapper
        options = _Uncopyable(extra_json={"usage_metadata": METADATA})

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            sent = _sent_options(native_perplexity_request_strip_wrapper, options)

        assert sent is options
        assert "could not be removed" in caplog.text
        assert [record.levelno for record in caplog.records if record.levelno > logging.DEBUG] == []


@pytest.mark.parametrize("base_url, bound", [
    ("https://api.perplexity.ai", True),
    (httpx.URL("https://api.perplexity.ai/"), True),
    ("https://llm-proxy.example.com/v1", False),
    ("https://api.openai.com/v1", False),
    (None, False),
], ids=["perplexity", "httpx_url", "proxy", "openai", "none"])
def test_a_base_url_is_perplexity_bound_when_it_names_perplexity(base_url, bound):
    assert base_url_names_perplexity(base_url) is bound


PERPLEXITY_WRAPPERS = (
    "create_wrapper",
    "async_create_wrapper",
    "parse_wrapper",
    "async_parse_wrapper",
    "embeddings_strip_wrapper",
)


class TestPerplexityEmbeddingsStrip:
    """The Perplexity integration's embeddings wrap removes Revenium metadata by the strip rule, a base URL naming
    Perplexity anywhere, not by the rule deciding which integration meters a call. The two differ only while the
    OpenAI integration's chat wrap is installed, and then its embeddings wrap is too, which the public path skips
    this wrap for (``_unless_openai_integration_wraps``), so the case is built here directly."""

    def test_an_embeddings_call_through_a_gateway_naming_perplexity_goes_out_without_revenium_metadata(
            self, monkeypatch):
        from revenium_middleware._core import perplexity_usage_metadata
        from revenium_middleware._core.patch_keys import OPENAI_CHAT_CREATE_PATCH
        from revenium_middleware.perplexity import middleware
        monkeypatch.setattr(perplexity_usage_metadata, "is_patched", lambda key: key == OPENAI_CHAT_CREATE_PATCH)
        instance = SimpleNamespace(_client=SimpleNamespace(base_url="https://llm-gateway.example.com/perplexity/v1"))
        sent = []

        middleware.embeddings_strip_wrapper(lambda *args, **kwargs: sent.append(kwargs), instance, (),
                                            {"model": "sonar-embed", "input": "hi", "usage_metadata": METADATA})

        assert perplexity_usage_metadata.client_the_perplexity_integration_meters(instance) is None
        assert sent == [{"model": "sonar-embed", "input": "hi"}]


def _instance_whose_address_cannot_be_read():
    return SimpleNamespace(_client=_ClientWhoseAddressCannotBeRead())


class TestPerplexityCheckNeverRaises:
    @pytest.mark.parametrize("wrapper_name", PERPLEXITY_WRAPPERS)
    def test_a_perplexity_integration_call_whose_address_check_raises_is_passed_on_untouched(
            self, wrapper_name, caplog):
        from revenium_middleware.perplexity import middleware
        sentinel = object()
        calls = []

        def wrapped(*args, **kwargs):
            calls.append((args, kwargs))
            return sentinel

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            result = getattr(middleware, wrapper_name)(
                wrapped, _instance_whose_address_cannot_be_read(), (), {"model": "sonar", "messages": []})

        assert result is sentinel
        assert calls == [((), {"model": "sonar", "messages": []})]
        assert "base_url failed" in caplog.text

    def test_an_openai_integration_call_whose_perplexity_check_raises_still_reaches_the_provider(
            self, caplog):
        from unittest.mock import patch
        from revenium_middleware.openai import middleware as mw
        sentinel = object()
        calls = []

        def wrapped(*args, **kwargs):
            calls.append((args, kwargs))
            return sentinel

        instance = _instance_whose_address_cannot_be_read()
        with patch.object(mw, "is_selective_metering_enabled", return_value=True), \
                patch.object(mw, "is_circuit_breaker_enabled", return_value=False), \
                caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            result = mw.create_wrapper(
                wrapped, instance, (), {"model": "gpt-4o", "messages": [], "usage_metadata": METADATA})
            still_cannot_tell = mw._is_perplexity_bound(instance)

        assert result is sentinel
        assert calls == [((), {"model": "gpt-4o", "messages": []})]
        assert "base_url failed" in caplog.text
        assert still_cannot_tell is False

    def test_the_perplexity_check_returns_no_client_when_the_address_cannot_be_read(self, caplog):
        from revenium_middleware._core.perplexity_usage_metadata import perplexity_bound_client

        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            client = perplexity_bound_client(_instance_whose_address_cannot_be_read())

        assert client is None
        assert "base_url failed" in caplog.text

    @pytest.mark.parametrize("wrapper_name", PERPLEXITY_WRAPPERS)
    def test_a_provider_error_still_reaches_the_caller_when_the_address_check_raises(self, wrapper_name):
        from revenium_middleware.perplexity import middleware

        def wrapped(*args, **kwargs):
            raise ValueError("provider said no")

        with pytest.raises(ValueError, match="provider said no"):
            getattr(middleware, wrapper_name)(
                wrapped, _instance_whose_address_cannot_be_read(), (), {"model": "sonar", "messages": []})


def _openai_answer():
    from openai.types.chat import ChatCompletion
    return ChatCompletion.model_validate({
        "id": "chatcmpl-unreadable-address", "object": "chat.completion", "created": 1, "model": "gpt-4o",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    })


def _warnings_in(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno > logging.DEBUG]


@pytest.fixture
def sent_openai_records(monkeypatch):
    from revenium_middleware.openai import middleware as mw
    sent = []
    monkeypatch.setattr(mw, "submit_ai_event", lambda operation, payload, **kwargs: sent.append(payload))
    monkeypatch.setattr(mw, "run_async_in_thread", lambda coroutine: asyncio.run(coroutine))
    monkeypatch.setattr(mw, "current_client", lambda: object())
    return sent


@pytest.fixture
def cap_checks(monkeypatch):
    from revenium_middleware.openai import middleware as mw
    checks = []
    monkeypatch.setattr(mw, "is_circuit_breaker_enabled", lambda: True)
    monkeypatch.setattr(mw, "check_enforcement",
                        lambda usage_metadata, model=None, provider=None, **kwargs: checks.append(provider))
    return checks


class TestAClientWhoseAddressCannotBeRead:
    def test_a_capped_selectively_unmetered_openai_call_is_checked_as_openai_and_reaches_the_provider(
            self, cap_checks, caplog):
        from revenium_middleware.openai import middleware as mw
        sentinel = object()
        calls = []

        def wrapped(*args, **kwargs):
            calls.append(kwargs)
            return sentinel

        with patch.object(mw, "is_selective_metering_enabled", return_value=True), \
                caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            result = mw.create_wrapper(
                wrapped, _instance_whose_address_cannot_be_read(), (),
                {"model": "gpt-4o", "messages": [], "usage_metadata": METADATA})

        assert result is sentinel
        assert calls == [{"model": "gpt-4o", "messages": []}]
        assert cap_checks == ["OPENAI"]
        assert "base_url failed" in caplog.text
        assert _warnings_in(caplog) == []

    @pytest.mark.parametrize("caps_on", [False, True], ids=["caps_off", "caps_on"])
    def test_a_metered_openai_call_reaches_the_provider_and_is_recorded_as_openai(
            self, caps_on, sent_openai_records, monkeypatch, caplog):
        from revenium_middleware.openai import middleware as mw
        checks = []
        monkeypatch.setattr(mw, "is_circuit_breaker_enabled", lambda: caps_on)
        monkeypatch.setattr(mw, "check_enforcement",
                            lambda usage_metadata, model=None, provider=None, **kwargs: checks.append(provider))
        answer = _openai_answer()
        calls = []

        def wrapped(*args, **kwargs):
            calls.append(kwargs)
            return answer

        with patch.object(mw, "is_selective_metering_enabled", return_value=False), \
                caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            result = mw.create_wrapper(
                wrapped, _instance_whose_address_cannot_be_read(), (),
                {"model": "gpt-4o", "messages": [], "usage_metadata": METADATA})

        assert result is answer
        assert calls == [{"model": "gpt-4o", "messages": []}]
        assert checks == ["OPENAI" if caps_on else None]
        assert [(record["provider"], record["model_source"]) for record in sent_openai_records] == [
            ("OPENAI", "OPENAI")]
        assert sent_openai_records[0]["subscriber"]["email"] == METADATA["subscriber"]["email"]
        assert "base_url failed" in caplog.text
        assert _warnings_in(caplog) == []

    def test_a_streamed_openai_call_is_read_to_the_end_and_recorded_as_openai(self, sent_openai_records, caplog):
        from revenium_middleware.openai import middleware as mw
        chunks = [
            SimpleNamespace(id="chatcmpl-stream", model="gpt-4o", system_fingerprint=None,
                            choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"), finish_reason="stop")]),
            SimpleNamespace(id="chatcmpl-stream", model="gpt-4o", system_fingerprint=None, choices=[],
                            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4)),
        ]

        with patch.object(mw, "is_selective_metering_enabled", return_value=False), \
                caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            stream = mw.create_wrapper(
                lambda *args, **kwargs: iter(chunks), _instance_whose_address_cannot_be_read(), (),
                {"model": "gpt-4o", "messages": [], "stream": True, "usage_metadata": METADATA})
            seen = list(stream)

        assert seen == chunks[:1]
        assert [(record["provider"], record["input_token_count"]) for record in sent_openai_records] == [
            ("OPENAI", 3)]
        assert _warnings_in(caplog) == []

    @pytest.mark.parametrize("wrapper_name", PERPLEXITY_WRAPPERS)
    def test_the_perplexity_integration_alone_passes_the_call_on_as_it_does_for_any_other_address(
            self, wrapper_name, caplog):
        from revenium_middleware.perplexity import middleware
        sentinel = object()
        calls = []

        def wrapped(*args, **kwargs):
            calls.append(kwargs)
            return sentinel

        request = {"model": "sonar", "messages": [], "usage_metadata": METADATA}
        with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
            result = getattr(middleware, wrapper_name)(
                wrapped, _instance_whose_address_cannot_be_read(), (), dict(request))

        assert result is sentinel
        assert calls == [request]
        assert "base_url failed" in caplog.text
        assert _warnings_in(caplog) == []


def test_openai_provider_detection_reads_an_unreadable_address_as_naming_no_provider(caplog):
    from revenium_middleware.openai import provider

    with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
        detected = provider.detect_provider(client=_ClientWhoseAddressCannotBeRead())

    assert detected is provider.detect_provider()
    assert "base_url failed" in caplog.text


def test_perplexity_provider_detection_does_not_read_the_client_address():
    from revenium_middleware.perplexity import provider

    assert provider.detect_provider(client=_ClientWhoseAddressCannotBeRead()) is provider.Provider.PERPLEXITY
