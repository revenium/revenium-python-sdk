"""A guardrail whose pre-call never stamps the request keeps the client wrapper's error row.

Its failure hook records only a request the Revenium pre-call stamped, so for a
guardrail without ``pre_call`` in its mode, or with ``scan_raw_request``, the
client wrapper's row is the only record a failed streamed text completion gets.

A module of its own: the proxy LiteLLM builds is process-wide, and the
module-scoped README proxy of ``test_proxy_client_wrapper_metering`` would
otherwise stay loaded beside this one and stamp the request.
"""

import asyncio

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")
yaml = pytest.importorskip("yaml")

from fastapi.testclient import TestClient  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

from revenium_middleware.litellm.proxy import _metering_owner  # noqa: E402

from . import test_proxy_client_wrapper_metering as guardrail_proxy_tests  # noqa: E402
from .fake_openai_upstream import start_upstream  # noqa: E402
from .test_proxy_client_wrapper_metering import (  # noqa: E402
    CLIENT_WRAPPER_SOURCE, REFUSED_TEXT_ALIAS, SUBSCRIBER_HEADERS, _callback_lists, _outcomes, _readme_config,
)

metered_rows = guardrail_proxy_tests.metered_rows


GUARDRAILS_THAT_NEVER_STAMP = {
    "post-call-only": {"mode": ["post_call"]},
    "scan-raw-request": {"mode": ["pre_call", "post_call"], "scan_raw_request": True},
}


def _config_with_guardrail(upstream, guardrail_params):
    config = _readme_config(upstream, {})
    config["guardrails"] = [{**guardrail, "litellm_params": {**guardrail["litellm_params"], **guardrail_params}}
                            for guardrail in config["guardrails"]]
    return config


@pytest.fixture(scope="class", params=sorted(GUARDRAILS_THAT_NEVER_STAMP))
def unstamped_proxy(request, tmp_path_factory):
    """A guardrail proxy whose failure hook records nothing, because its pre-call never stamps the request."""
    upstream = start_upstream()
    config_path = tmp_path_factory.mktemp("unstamped") / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config_with_guardrail(upstream, GUARDRAILS_THAT_NEVER_STAMP[request.param])))
    callback_lists = {name: list(value) for name, value in _callback_lists().items()}
    previous_router = proxy_server.llm_router
    asyncio.run(proxy_server.initialize(config=str(config_path)))
    try:
        yield TestClient(proxy_server.app)
    finally:
        for name, value in _callback_lists().items():
            value[:] = callback_lists.get(name, [])
        proxy_server.llm_router = previous_router
        _metering_owner.reset_metering_owner()
        upstream.shutdown()


class TestAGuardrailWithoutTheStampKeepsTheClientErrorRow:
    def test_a_refused_streamed_text_completion_is_one_client_wrapper_error_row(self, unstamped_proxy, metered_rows):
        response = unstamped_proxy.post(
            "/v1/completions", json={"model": REFUSED_TEXT_ALIAS, "prompt": "hi", "stream": True},
            headers=SUBSCRIBER_HEADERS)

        rows = metered_rows(CLIENT_WRAPPER_SOURCE)
        assert (response.status_code, _outcomes(rows)) == (400, [(CLIENT_WRAPPER_SOURCE, True, "ERROR")])
