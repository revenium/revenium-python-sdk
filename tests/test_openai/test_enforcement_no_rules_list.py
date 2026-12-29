"""An OpenAI call stays refused after a rules reply that holds no list of rules."""

import pytest

from no_list_replies import NO_LIST_REPLIES, OVER_LIMIT
from revenium_middleware._core.exceptions import BudgetExceededError

from .test_openai_sdk_entry_points import CHAT_REQUEST, FakeOpenAI


@pytest.mark.parametrize("body", NO_LIST_REPLIES.values(), ids=NO_LIST_REPLIES.keys())
def test_an_openai_call_over_the_limit_stays_refused(refresh_rules, body):
    refresh_rules({"rules": [OVER_LIMIT]}, body)
    provider = FakeOpenAI()

    with pytest.raises(BudgetExceededError):
        provider.sync_client().chat.completions.create(**CHAT_REQUEST)
    assert provider.requests == []
