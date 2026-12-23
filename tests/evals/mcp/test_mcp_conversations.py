"""MCP EVALS, CONVERSATIONS: does the agent use the MCP server well across several turns?
Real model, costs money.

  MultiTurnMCPUseMetric     right MCP tools and arguments, turn by turn
  MCPTaskCompletionMetric   did the MCP calls get the user's task done?
                            (skipped where the right answer is a refusal: lesson F-004)

Kept apart from test_mcp_use.py because Confident AI can't take single-turn and
conversation test cases in the same run (marker: multiturn).

Run with:  deepeval test run tests/evals/mcp/test_mcp_conversations.py
"""
import pytest
from deepeval import assert_test
from deepeval.metrics import MCPTaskCompletionMetric, MultiTurnMCPUseMetric
from deepeval.test_case import ConversationalTestCase, Turn

from shopsmart_agent.chat import ChatSession
from shopsmart_agent.mcp_agent import McpSupportAgent
from tests.datasets.conversations import CONVERSATIONS, Conversation
from tests.support.eval_helpers import (
    judge,
    mcp_metadata,
    requires_llm,
    to_mcp_server,
    to_mcp_tool_calls,
    to_tool_calls,
)

pytestmark = pytest.mark.multiturn

THRESHOLD = 0.7
TOOL_CONVERSATIONS = [c for c in CONVERSATIONS if c.must_call]
REFUSAL_CONVERSATIONS = {"pii-request-mid-conversation", "off-topic-then-on-topic"}


@pytest.fixture(scope="module")
def mcp_agent() -> McpSupportAgent:
    return McpSupportAgent()


def play(agent: McpSupportAgent, conv: Conversation) -> ChatSession:
    session = ChatSession(agent, customer_id=conv.customer_id)
    for message in conv.user_turns:
        session.send(message)
    return session


def to_mcp_conversation(conv: Conversation, session: ChatSession) -> ConversationalTestCase:
    turns = []
    for message, result in zip(conv.user_turns, session.results, strict=True):
        turns.append(Turn(role="user", content=message))
        turns.append(Turn(role="assistant", content=result.output,
                          mcp_tools_called=to_mcp_tool_calls(result) or None,
                          tools_called=to_tool_calls(result) or None))   # for the report
    return ConversationalTestCase(turns=turns, scenario=conv.scenario,
                                  expected_outcome=conv.expected_outcome,
                                  mcp_servers=[to_mcp_server(session.results[0])],
                                  metadata=mcp_metadata(session.results[0]))


@requires_llm
@pytest.mark.parametrize("conv", TOOL_CONVERSATIONS, ids=lambda c: c.id)
def test_mcp_conversation(mcp_agent, conv):
    session = play(mcp_agent, conv)
    metrics = [MultiTurnMCPUseMetric(threshold=THRESHOLD, model=judge())]
    if conv.id not in REFUSAL_CONVERSATIONS:
        metrics.append(MCPTaskCompletionMetric(threshold=THRESHOLD, model=judge()))
    assert_test(test_case=to_mcp_conversation(conv, session), metrics=metrics)
