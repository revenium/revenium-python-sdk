"""A Griptape agent stays refused after a rules reply that holds no list of rules."""

import pytest

pytest.importorskip("griptape")

from griptape.artifacts import ErrorArtifact  # noqa: E402
from griptape.structures import Agent  # noqa: E402

from no_list_replies import NO_LIST_REPLIES, OVER_LIMIT  # noqa: E402
from revenium_middleware import BudgetExceededError  # noqa: E402


@pytest.mark.parametrize("body", NO_LIST_REPLIES.values(), ids=NO_LIST_REPLIES.keys())
def test_an_agent_over_the_limit_stays_refused(
    refresh_rules, stub_provider, prompt_driver, body
):
    refresh_rules({"rules": [OVER_LIMIT]}, body)
    agent = Agent(prompt_driver=prompt_driver(stub_provider))

    agent.run("hi")

    assert isinstance(agent.output, ErrorArtifact)
    assert isinstance(agent.output.exception, BudgetExceededError)
    assert stub_provider.hits == 0
