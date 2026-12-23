"""Test doubles shared by the free tests. No network, no API key, fully deterministic.

FakeOpenAI     stands in for the OpenAI client: returns scripted replies in order and
               records every request, so agent/chat logic is tested without a model.
FakeEmbedder   stands in for the embeddings API: maps words to "concept" directions
               where synonyms share a direction ("broken" = "damaged"), the one property
               of real embeddings the retrieval logic depends on.
"""
import json
from types import SimpleNamespace

from shopsmart_agent.agent import SupportAgent
from shopsmart_agent.chat import ChatSession


# ---------------------------------------------------------------- fake chat model
def text_reply(content):
    """A model reply with no tool calls (a final answer)."""
    return SimpleNamespace(content=content, tool_calls=None)


def tool_reply(name, **args):
    """A model reply that asks for one tool call."""
    call = SimpleNamespace(id=f"call_{name}", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))

    def model_dump(exclude_none=True):
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": call.id, "type": "function",
             "function": {"name": name, "arguments": call.function.arguments}}]}

    return SimpleNamespace(content=None, tool_calls=[call], model_dump=model_dump)


class FakeOpenAI:
    """Mimics client.chat.completions.create(): returns scripted replies in order
    and records the messages it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []      # one list of messages per model call
        self.requests = []  # the full request per model call (messages, tools, ...)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent.append(kwargs["messages"])
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=self.replies.pop(0))],
                               usage=None)


def make_session(*replies, customer_id=None):
    fake = FakeOpenAI(replies)
    agent = SupportAgent(model="fake-model", client=fake)
    return ChatSession(agent, customer_id=customer_id), fake


# ---------------------------------------------------------------- fake embeddings
CONCEPTS = {
    "damage": {"damaged", "broken", "cracked", "defective", "smashed", "faulty"},
    "refund": {"refund", "refunded", "money", "back", "reimbursed"},
    "time": {"long", "days", "takes", "time", "quickly"},
    "gift": {"gift", "card", "cards"},
    "ship": {"shipping", "delivery", "deliver", "ship", "abroad", "international"},
    "cancel": {"cancel", "cancelled", "cancelling", "stop"},
    "warranty": {"warranty", "repair", "repaired", "fault", "guarantee"},
}


class FakeEmbedder:
    name = "fake-concepts"

    def __init__(self):
        self.calls = 0  # how many times the "API" was called

    def embed(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            words = {w.strip(".,?!'").lower() for w in text.split()}
            vec = [float(len(words & syns)) for syns in CONCEPTS.values()]
            out.append(vec if any(vec) else [0.0] * len(CONCEPTS))
        return out
