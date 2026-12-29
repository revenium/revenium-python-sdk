"""The LiteLLM gateway keeps answering 429 after a rules reply that holds no list of rules."""

import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from fastapi import HTTPException  # noqa: E402

from no_list_replies import NO_LIST_REPLIES, OVER_LIMIT  # noqa: E402

from .proxy_hook_harness import guardrail_data  # noqa: E402
from .test_proxy_guardrail_enforcement import _run, guardrail  # noqa: E402,F401


@pytest.mark.asyncio
@pytest.mark.parametrize("body", NO_LIST_REPLIES.values(), ids=NO_LIST_REPLIES.keys())
async def test_a_gateway_call_over_the_limit_stays_refused(
    refresh_rules, guardrail, body  # noqa: F811
):
    refresh_rules({"rules": [OVER_LIMIT]}, body)

    with pytest.raises(HTTPException) as refusal:
        await _run(guardrail, guardrail_data())
    assert refusal.value.status_code == 429
