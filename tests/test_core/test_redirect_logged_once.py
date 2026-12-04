"""A usage record lost to a redirect is logged once, as the warning that names the redirect and the fix.

Each provider call runs through the real wrapper and the real background
metering pool; only the Revenium client is stubbed, to answer the record with a
redirect. Any other metering failure still logs as it did.
"""
import asyncio
import logging

import httpx
import pytest

from revenium_middleware import flush_metering
from revenium_middleware._core import delivery_circuit
from revenium_middleware._core.metering_status import get_metering_status, reset_metering_status
from revenium_middleware._core.metering_submission import submit_ai_event
from revenium_middleware._core.usage_iterations import submit_iteration_records
from revenium_middleware._metering._exceptions import APIStatusError
from test_core.test_metering_redirects import COMPLETION_ARGS, REDIRECTS

METERING_KEY = "hak_test_dummy_key_for_ci_testing_only"
QUERY = "token=q"
METERING_URL = f"https://api.test.revenium.ai/meter/v2/ai/completions?{QUERY}"
OTHER_URL = f"https://elsewhere.revenium.test/meter/v2/ai/completions?{QUERY}"
PROMPT = "PROMPT-TEXT-ZEBRA-42"
MESSAGES = [{"role": "user", "content": PROMPT}]


def metering_failure(status, headers=None):
    request = httpx.Request("POST", METERING_URL)
    response = httpx.Response(status, headers=headers or {}, request=request)
    return APIStatusError(f"Error code: {status}", response=response, body=None)


def redirect(status):
    return metering_failure(status, {"location": OTHER_URL})


@pytest.fixture
def metering_answers(mock_revenium_client):
    """Set the Revenium client to answer every usage record with the given error."""
    delivery_circuit.reset()
    reset_metering_status()

    def answer(error):
        mock_revenium_client.ai.create_completion.side_effect = error

    yield answer
    flush_metering()
    reset_metering_status()
    delivery_circuit.reset()


def logged_at_warning_or_above(caplog):
    return [record for record in caplog.records
            if record.levelno >= logging.WARNING and record.name.startswith("revenium_middleware")]


def levels_logged(caplog):
    return [record.levelname for record in logged_at_warning_or_above(caplog)]


def assert_only_the_redirect_warning(caplog):
    logged = logged_at_warning_or_above(caplog)
    assert levels_logged(caplog) == ["WARNING"], [record.getMessage()[:80] for record in logged]
    record = logged[0]
    message = record.getMessage()
    assert "redirect" in message
    assert record.exc_info is None
    for leak in ("REVENIUM FAILURE", "Traceback", METERING_KEY, QUERY, PROMPT):
        assert leak not in message


def meter_through_the_pool(call, caplog):
    with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
        call()
        flush_metering()


def openai_sync():
    from test_openai.test_openai_sdk_entry_points import FakeOpenAI
    import revenium_middleware.openai  # noqa: F401

    FakeOpenAI().sync_client().chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)


def openai_async():
    from test_openai.test_openai_sdk_entry_points import FakeOpenAI
    import revenium_middleware.openai  # noqa: F401

    async def go():
        await FakeOpenAI().async_client().chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    asyncio.run(go())


def anthropic_request():
    return dict(model="claude-sonnet-4-5", max_tokens=16, messages=MESSAGES)


def anthropic_sync():
    from test_anthropic.test_raw_response import StubAnthropic

    StubAnthropic().sync_client().messages.create(**anthropic_request())


def anthropic_async():
    from test_anthropic.test_raw_response import StubAnthropic

    async def go():
        await StubAnthropic().async_client().messages.create(**anthropic_request())
    asyncio.run(go())


def litellm_call(is_async):
    litellm = pytest.importorskip("litellm")
    import revenium_middleware.litellm  # noqa: F401
    from test_litellm import fake_openai_upstream

    server = fake_openai_upstream.start_upstream()
    kwargs = dict(model="openai/gpt-4o-mini", messages=MESSAGES,
                  api_base=fake_openai_upstream.api_base(server), api_key="sk-fake")
    try:
        if is_async:
            asyncio.run(litellm.acompletion(**kwargs))
        else:
            litellm.completion(**kwargs)
    finally:
        server.shutdown()
        server.server_close()


def litellm_sync():
    litellm_call(is_async=False)


def litellm_async():
    litellm_call(is_async=True)


WRAPPED_CALLS = [
    pytest.param(openai_sync, id="openai-sync"),
    pytest.param(openai_async, id="openai-async"),
    pytest.param(anthropic_sync, id="anthropic-sync"),
    pytest.param(anthropic_async, id="anthropic-async"),
    pytest.param(litellm_sync, id="litellm-sync"),
    pytest.param(litellm_async, id="litellm-async"),
]


@pytest.mark.parametrize("status", REDIRECTS)
@pytest.mark.parametrize("call", WRAPPED_CALLS)
def test_a_redirected_record_from_a_wrapped_call_logs_one_warning(metering_answers, caplog, call, status):
    metering_answers(redirect(status))

    meter_through_the_pool(call, caplog)

    assert_only_the_redirect_warning(caplog)


@pytest.fixture
def gemini_client():
    genai = pytest.importorskip("google.genai")
    types = pytest.importorskip("google.genai.types")
    from http.server import ThreadingHTTPServer
    import threading

    from test_google.test_automatic_function_calling import STUB, _Handler

    STUB.reset()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield genai.Client(api_key="stub", http_options=types.HttpOptions(
        base_url=f"http://127.0.0.1:{server.server_address[1]}",
        retry_options=types.HttpRetryOptions(attempts=1)))
    server.shutdown()
    server.server_close()


def gemini_sync(client):
    client.models.generate_content(model="gemini-2.5-flash", contents=PROMPT)


def gemini_async(client):
    asyncio.run(client.aio.models.generate_content(model="gemini-2.5-flash", contents=PROMPT))


@pytest.mark.parametrize("status", REDIRECTS)
@pytest.mark.parametrize("call", [pytest.param(gemini_sync, id="sync"), pytest.param(gemini_async, id="async")])
def test_a_redirected_gemini_record_logs_one_warning_and_counts_one_error(
        metering_answers, gemini_client, caplog, call, status):
    metering_answers(redirect(status))

    meter_through_the_pool(lambda: call(gemini_client), caplog)

    assert (levels_logged(caplog), get_metering_status().error_count) == (["WARNING"], 1)
    assert_only_the_redirect_warning(caplog)


def test_a_redirect_raised_as_a_raw_http_error_logs_one_warning(metering_answers, caplog):
    request = httpx.Request("POST", METERING_URL)
    response = httpx.Response(307, headers={"location": OTHER_URL}, request=request)
    metering_answers(httpx.HTTPStatusError("Error code: 307", request=request, response=response))

    meter_through_the_pool(openai_sync, caplog)

    assert_only_the_redirect_warning(caplog)


ONE_BILLED_PASS = {"iterations": [
    {"type": "message", "input_tokens": 10, "output_tokens": 5},
    {"type": "advisor_message", "model": "claude-opus-5", "input_tokens": 3, "output_tokens": 2},
]}


@pytest.mark.parametrize("status", REDIRECTS)
def test_each_redirected_pass_record_logs_one_warning(metering_answers, caplog, status):
    metering_answers(redirect(status))

    with caplog.at_level(logging.DEBUG, logger="revenium_middleware"):
        submit_iteration_records(submit_ai_event, dict(COMPLETION_ARGS), ONE_BILLED_PASS, None, "key-1")

    assert_only_the_redirect_warning(caplog)


def test_a_non_redirect_metering_failure_still_logs_as_before(metering_answers, caplog):
    metering_answers(metering_failure(400))

    meter_through_the_pool(openai_sync, caplog)

    failures = [record for record in logged_at_warning_or_above(caplog)
                if record.levelno == logging.ERROR and "REVENIUM FAILURE" in record.getMessage()]
    assert len(failures) == 3, [record.getMessage() for record in failures]
