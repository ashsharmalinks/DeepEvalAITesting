"""Chatbot plumbing tests: free, fast, no API key.

A scripted fake replaces the OpenAI client, so these tests check OUR code (history,
tool loop, CLI commands) deterministically. Whether the model gives GOOD answers over
several turns is tested separately in tests/evals/chatbot/test_conversations.py.
"""

import pytest

from shopsmart_agent import cli
from shopsmart_agent.agent import SupportAgent
from shopsmart_agent.chat import ChatSession
from tests.support.fakes import FakeOpenAI, make_session, text_reply, tool_reply

pytestmark = pytest.mark.chatbot


# ---------------------------------------------------------------- conversation memory
def test_second_turn_sees_the_first_turn():
    session, fake = make_session(text_reply("It's in transit."), text_reply("21 December."))
    session.send("Where is ORD-5002?")
    session.send("When will it arrive?")

    second_call = fake.sent[1]
    roles = [m["role"] for m in second_call]
    assert roles == ["system", "user", "assistant", "user"]
    assert second_call[1]["content"] == "Where is ORD-5002?"
    assert second_call[2]["content"] == "It's in transit."
    assert second_call[3]["content"] == "When will it arrive?"


def test_history_grows_by_two_messages_per_turn():
    session, _ = make_session(text_reply("a"), text_reply("b"), text_reply("c"))
    for msg in ["one", "two", "three"]:
        session.send(msg)
    assert len(session.history) == 6
    assert len(session.results) == 3


def test_reset_forgets_the_conversation():
    session, fake = make_session(text_reply("Hello!"), text_reply("Hi again."))
    session.send("Hi")
    session.reset()
    session.send("Hi")
    assert session.history[0]["content"] == "Hi" and len(session.history) == 2
    assert [m["role"] for m in fake.sent[1]] == ["system", "user"]  # old turn not resent


def test_tool_results_stay_out_of_the_saved_history():
    """Tool calls are kept per turn in session.results, but only the plain
    user/assistant text goes into the history sent on later turns."""
    session, _ = make_session(tool_reply("get_order_status", order_id="ORD-5002"),
                              text_reply("It's in transit with FedEx."), customer_id="C-1002")
    result = session.send("Where is ORD-5002?")

    assert [t.name for t in result.tool_calls] == ["get_order_status"]
    assert result.tool_calls[0].output["status"] == "in_transit"   # the real tool ran
    assert all(m["role"] in {"user", "assistant"} for m in session.history)


def test_runaway_tool_loop_ends_with_a_handoff_message():
    """If the model keeps calling tools, the agent stops after max_steps."""
    fake = FakeOpenAI([tool_reply("search_policy", query="refunds")] * 3)
    session = ChatSession(SupportAgent(model="fake-model", client=fake, max_steps=3))
    result = session.send("How long do refunds take?")
    assert "specialist" in result.output
    assert len(fake.sent) == 3


# ---------------------------------------------------------------- the CLI
def _run_cli(monkeypatch, capsys, typed, session):
    inputs = iter(typed)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    cli.main(session)
    return capsys.readouterr().out


def test_cli_prints_answers_and_tool_calls(monkeypatch, capsys):
    session, _ = make_session(tool_reply("get_order_status", order_id="ORD-5002"),
                              text_reply("It's on its way."))
    out = _run_cli(monkeypatch, capsys, ["Where is ORD-5002?", "quit"], session)
    assert "[tool] get_order_status" in out
    assert "Agent: It's on its way." in out


def test_cli_reset_and_blank_lines(monkeypatch, capsys):
    session, fake = make_session(text_reply("Hello!"))
    out = _run_cli(monkeypatch, capsys, ["", "Hi", "reset", "exit"], session)
    assert "(New conversation)" in out
    assert session.history == []
    assert len(fake.sent) == 1  # the blank line did not call the model


def test_cli_exits_cleanly_at_end_of_input(monkeypatch, capsys):
    def no_more_input(_prompt=""):
        raise EOFError

    session, _ = make_session()
    monkeypatch.setattr("builtins.input", no_more_input)
    cli.main(session)  # must not raise
