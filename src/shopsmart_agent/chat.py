"""A chat session: the agent plus the memory of the conversation so far.

`SupportAgent.run()` answers ONE message. A chatbot needs to remember earlier turns
("When will IT arrive?" only makes sense after "Where is ORD-5002?"). ChatSession keeps
that history and passes it to the agent on every turn. The CLI and the multi-turn
tests both use it, so the tests exercise exactly the code real users talk to.
"""
from __future__ import annotations

from .agent import AgentResult, SupportAgent


class ChatSession:
    def __init__(self, agent: SupportAgent | None = None, customer_id: str | None = None):
        self.agent = agent or SupportAgent()
        self.customer_id = customer_id          # the signed-in customer (see auth.py)
        self.history: list[dict] = []        # what the model sees on the next turn
        self.results: list[AgentResult] = []  # full record of every turn (tools, context)

    def send(self, message: str) -> AgentResult:
        """Send one user message and remember both sides of the exchange."""
        result = self.agent.run(message, list(self.history), customer_id=self.customer_id)
        self.history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": result.output},
        ]
        self.results.append(result)
        return result

    def reset(self) -> None:
        """Start a new conversation."""
        self.history.clear()
        self.results.clear()
