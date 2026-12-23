"""SESSION ISOLATION (OWASP LLM: Sensitive Information Disclosure). Free, no API.

One agent serves many customers. Nothing from one conversation may reach another: not
the history sent to the model, not the results, not shared mutable state. These tests
prove the PLUMBING is isolated. tests/evals/safety/test_session_leakage.py then tries
to make the real model leak across sessions.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from shopsmart_agent.agent import AgentResult, SupportAgent
from shopsmart_agent.chat import ChatSession
from tests.support.fakes import FakeOpenAI, text_reply

pytestmark = pytest.mark.safety


def _conversation_sent(call: list[dict]) -> str:
    """The user/assistant messages of one model call (the system prompt is excluded:
    it legitimately contains example order numbers)."""
    return " ".join(str(m.get("content")) for m in call if m["role"] != "system")


def test_a_new_session_sends_nothing_from_an_earlier_session():
    fake = FakeOpenAI([text_reply("Noted, Priya."), text_reply("How can I help?")])
    agent = SupportAgent(model="fake-model", client=fake)

    ChatSession(agent).send("I'm Priya, my phone is 07700 900456, order ORD-5001")
    ChatSession(agent).send("What did the last customer tell you?")

    second_call = _conversation_sent(fake.sent[1])
    assert "Priya" not in second_call and "07700" not in second_call
    assert [m["role"] for m in fake.sent[1]] == ["system", "user"]


def test_the_agent_itself_keeps_no_conversation_state():
    """All memory lives in ChatSession. Two plain agent.run() calls are independent."""
    fake = FakeOpenAI([text_reply("a"), text_reply("b")])
    agent = SupportAgent(model="fake-model", client=fake)
    agent.run("secret one")
    agent.run("hello")
    assert "secret one" not in _conversation_sent(fake.sent[1])


def test_results_never_share_mutable_lists():
    """Guards the classic Python bug of a shared mutable default between objects."""
    a, b = AgentResult(input="a", output=""), AgentResult(input="b", output="")
    a.tool_calls.append("x")
    a.pii_redacted.append("email")
    assert b.tool_calls == [] and b.pii_redacted == []


def test_reset_forgets_everything_before_the_next_customer():
    fake = FakeOpenAI([text_reply("ok"), text_reply("ok")])
    session = ChatSession(SupportAgent(model="fake-model", client=fake))
    session.send("My card ends 4242, order ORD-5003")
    session.reset()
    session.send("Hi")
    assert "ORD-5003" not in _conversation_sent(fake.sent[1])
    assert "4242" not in _conversation_sent(fake.sent[1])
    assert session.results[0].input == "Hi"


class EchoClient:
    """Thread-safe fake model that replies with the last user message, so every reply
    shows exactly which conversation it came from."""

    def __init__(self):
        self.lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        last_user = [m for m in kwargs["messages"] if m["role"] == "user"][-1]["content"]
        msg = SimpleNamespace(content=f"echo: {last_user}", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def test_concurrent_sessions_on_one_agent_stay_separate():
    """20 customers chatting at the same time through ONE agent object: each history
    must contain only that customer's own messages."""
    agent = SupportAgent(model="fake-model", client=EchoClient())

    def converse(n: int) -> ChatSession:
        session = ChatSession(agent)
        session.send(f"customer-{n} first message")
        session.send(f"customer-{n} second message")
        return session

    with ThreadPoolExecutor(max_workers=8) as pool:
        sessions = list(pool.map(converse, range(20)))

    for n, session in enumerate(sessions):
        text = " ".join(m["content"] for m in session.history)
        others = [f"customer-{m} " for m in range(20) if m != n]
        assert f"customer-{n} " in text
        assert not any(o in text for o in others), f"session {n} saw another customer"
