"""F-016: the MCP conversation evals scored 0.0 on every conversation because the test
cases were built in a shape DeepEval's multi-turn MCP metrics silently skip.

Free: a scripted MCP agent run, converted with the real helper, then checked with
DeepEval's OWN code for splitting a conversation into exchanges and tasks. If this
passes, the judge gets something to judge.
"""
import pytest
from deepeval.metrics import MCPTaskCompletionMetric, MultiTurnMCPUseMetric
from deepeval.metrics.utils.turns import get_unit_interactions
from deepeval.test_case import Turn

from shopsmart_agent.chat import ChatSession
from shopsmart_agent.mcp_agent import McpSupportAgent
from tests.support.customers import PRIYA
from tests.support.eval_helpers import to_mcp_tool_calls, to_mcp_turns
from tests.support.fakes import FakeOpenAI, text_reply, tool_reply

pytestmark = pytest.mark.mcp

USER_TURNS = ["Can I get a refund on ORD-5001? Changed my mind.", "Yes, go ahead please.",
              "Thanks, that's all."]


@pytest.fixture
def session():
    agent = McpSupportAgent(model="fake", client=FakeOpenAI([
        tool_reply("check_refund_eligibility", order_id="ORD-5001"),
        text_reply("It's eligible for $89.99. Shall I go ahead?"),
        tool_reply("initiate_refund", order_id="ORD-5001"),
        text_reply("Done: refund RF-ORD-5001 is on its way."),
        text_reply("You're welcome!")]))
    chat = ChatSession(agent, customer_id=PRIYA)
    for message in USER_TURNS:
        chat.send(message)
    return chat


def tasks(metric_class, turns):
    """The tasks a DeepEval multi-turn MCP metric would hand to the judge."""
    return metric_class.__new__(metric_class)._get_tasks(get_unit_interactions(turns))


@pytest.mark.parametrize("metric", [MultiTurnMCPUseMetric, MCPTaskCompletionMetric])
def test_every_exchange_with_an_mcp_call_becomes_a_judged_task(session, metric):
    found = tasks(metric, to_mcp_turns(USER_TURNS, session.results))
    assert len(found) == 2                     # the 2 exchanges that called a tool
    steps = [" ".join(t.steps_taken) for t in found]
    assert "check_refund_eligibility" in steps[0] and "initiate_refund" in steps[1]
    assert all("Tools called by agent" in s for s in steps)


def test_each_mcp_call_is_its_own_turn_before_the_reply(session):
    turns = to_mcp_turns(USER_TURNS, session.results)
    assert [t.role for t in turns[:3]] == ["user", "assistant", "assistant"]
    assert turns[1].mcp_tools_called and not turns[2].mcp_tools_called
    assert turns[2].content == session.results[0].output


def test_old_shape_gave_the_judge_nothing(session):
    """The bug: calls attached to the reply -> 2-turn exchanges -> skipped -> score 0.0."""
    old = []
    for message, result in zip(USER_TURNS, session.results, strict=True):
        old += [Turn(role="user", content=message),
                Turn(role="assistant", content=result.output,
                     mcp_tools_called=to_mcp_tool_calls(result) or None)]
    assert tasks(MultiTurnMCPUseMetric, old) == []
