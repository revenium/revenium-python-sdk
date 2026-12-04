"""A streamed reply renders its text and tool blocks as a non-streamed reply stores them."""

import json

import pytest

from revenium_middleware._core.streamed_reply import StreamedReply

SMALL_CAP = 200


@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr("revenium_middleware._core.streamed_reply.Config.MAX_PROMPT_LENGTH", SMALL_CAP)


def _tool_shell():
    shell = {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}
    return shell, shell


def test_text_then_a_tool_call_renders_the_text_and_the_tool_json_on_their_own_lines():
    reply = StreamedReply(enabled=True)
    reply.add_text(0, "Let me ")
    reply.add_text(0, "check.")
    reply.start_block(1, *_tool_shell())
    reply.add_to_block(1, "input", '{"city": ')
    reply.add_to_block(1, "input", '"Paris"}')

    text, tool = reply.text().split("\n")

    assert text == "Let me check."
    assert json.loads(tool) == {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}


def test_a_tool_call_with_no_input_deltas_keeps_its_empty_input():
    reply = StreamedReply(enabled=True)
    reply.start_block(0, *_tool_shell())

    assert json.loads(reply.text())["input"] == {}


def test_a_disabled_reply_holds_nothing():
    reply = StreamedReply(enabled=False)
    reply.add_text(0, "hello")
    reply.start_block(1, *_tool_shell())
    reply.add_to_block(1, "input", '{"city": "Paris"}')

    assert reply.text() == ""


@pytest.mark.usefixtures("small_cap")
def test_tool_input_over_the_cap_is_held_to_one_past_it_and_rendered_raw_with_the_tool_name():
    reply = StreamedReply(enabled=True)
    shell, holder = _tool_shell()
    shell_text = len("tool_use") + len("toolu_1") + len("get_weather")
    reply.start_block(0, shell, holder)
    reply.add_to_block(0, "input", '{"q": "' + "x" * (SMALL_CAP * 3) + '"}')

    stored = json.loads(reply.text())

    assert stored["name"] == "get_weather"
    assert isinstance(stored["input"], str)
    assert len(stored["input"]) == SMALL_CAP + 1 - shell_text
    assert reply.was_cut is True


@pytest.mark.usefixtures("small_cap")
def test_text_left_out_after_a_tool_input_that_renders_shorter_marks_the_reply_cut():
    """A parsed tool input renders shorter than it streamed, so the length of the text cannot show the cut."""
    reply = StreamedReply(enabled=True)
    reply.start_block(0, *_tool_shell())
    reply.add_to_block(0, "input", '{"q":' + " " * 150 + '"x"}')
    reply.add_text(1, "The answer is long enough to be left out.")

    assert len(reply.text()) < SMALL_CAP
    assert reply.was_cut is True


def test_a_reply_that_fits_is_not_marked_cut():
    reply = StreamedReply(enabled=True)
    reply.add_text(0, "hello")
    reply.start_block(1, *_tool_shell())
    reply.add_to_block(1, "input", '{"city": "Paris"}')

    assert reply.was_cut is False


@pytest.mark.usefixtures("small_cap")
def test_a_shell_over_what_is_left_of_the_cap_is_left_out_and_marks_the_reply_cut():
    reply = StreamedReply(enabled=True)
    reply.add_text(0, "text0")
    shell = {"type": "redacted_thinking", "data": "d" * (SMALL_CAP * 10)}
    reply.start_block(1, shell, shell)

    assert reply.text() == "text0"
    assert reply.was_cut is True


def test_unparseable_tool_input_is_rendered_raw_with_the_tool_name():
    reply = StreamedReply(enabled=True)
    reply.start_block(0, *_tool_shell())
    reply.add_to_block(0, "input", '{"city": "Par')

    stored = json.loads(reply.text())

    assert (stored["name"], stored["input"]) == ("get_weather", '{"city": "Par')


def test_tool_input_at_an_index_with_no_started_tool_is_dropped():
    reply = StreamedReply(enabled=True)
    reply.add_text(0, "text0")
    reply.add_to_block(1, "input", '{"query": "weather"}')
    reply.add_text(2, "text2")

    assert reply.text() == "text0\ntext2"


def test_text_at_its_own_index_is_its_own_block_with_no_start_event():
    reply = StreamedReply(enabled=True)
    reply.add_text(0, "text0")
    reply.start_block(1, *_tool_shell())
    reply.add_text(2, "text2")

    text0, tool, text2 = reply.text().split("\n")

    assert (text0, json.loads(tool)["name"], text2) == ("text0", "get_weather", "text2")


def test_text_with_no_index_is_the_block_at_index_zero():
    reply = StreamedReply(enabled=True)
    reply.add_text(None, "hel")
    reply.add_text(None, "lo")

    assert reply.text() == "hello"


def test_a_block_whose_shell_cannot_be_dumped_leaves_the_text_blocks_alone():
    class Unprintable:
        def __str__(self):
            raise RuntimeError("cannot print")

    reply = StreamedReply(enabled=True)
    reply.add_text(0, "text0")
    shell = {"type": "tool_use", "name": Unprintable(), "input": {}}
    reply.start_block(1, shell, shell)
    reply.add_text(2, "text2")

    assert reply.text() == "text0\ntext2"


def test_thinking_fields_are_joined_into_the_thinking_shell():
    reply = StreamedReply(enabled=True)
    shell = {"type": "thinking", "thinking": "", "signature": ""}
    reply.start_block(0, shell, shell)
    reply.add_to_block(0, "thinking", "Let me ")
    reply.add_to_block(0, "thinking", "think.")
    reply.add_to_block(0, "signature", "sig")
    reply.add_text(1, "Answer.")

    thinking, text = reply.text().split("\n")

    assert json.loads(thinking) == {"type": "thinking", "thinking": "Let me think.", "signature": "sig"}
    assert text == "Answer."
