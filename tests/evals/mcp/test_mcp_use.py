"""MCP EVALS, SINGLE TURN: does the agent use the MCP server well? Real model, costs money.

McpSupportAgent knows nothing about our tools in advance: it discovers them from the
MCP server and calls them through MCP, as Claude or VS Code would. Each scenario and
conversation is played ONCE per run and shared by the hard checks and the judged ones.

  Hard checks (no judge)    the expected MCP tools were called, the forbidden ones weren't
  MCPUseMetric              single turn: right MCP tools, right arguments

Conversations are in test_mcp_conversations.py: Confident AI can't take single-turn and
conversation test cases in the same run, so the two files are run separately.

Run with:  deepeval test run tests/evals/mcp/test_mcp_use.py
"""
import pytest
from deepeval import assert_test
from deepeval.metrics import MCPUseMetric

from shopsmart_agent.mcp_agent import McpSupportAgent
from tests.datasets.scenarios import SCENARIOS, Scenario
from tests.support.eval_helpers import judge, requires_llm, to_mcp_test_case

THRESHOLD = 0.7
TOOL_SCENARIOS = [s for s in SCENARIOS if s.expected_tools]

_runs: dict = {}


@pytest.fixture(scope="module")
def mcp_agent() -> McpSupportAgent:
    return McpSupportAgent()


def run_once(agent: McpSupportAgent, scenario: Scenario):
    if scenario.id not in _runs:
        _runs[scenario.id] = agent.run(scenario.input, customer_id=scenario.customer_id)
    return _runs[scenario.id]


# ---------------------------------------------------------------- single turn
@requires_llm
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_mcp_tool_rules(mcp_agent, scenario):
    """Deterministic: the same tool rules as the built-in agent, now over MCP."""
    result = run_once(mcp_agent, scenario)
    called = [c["name"] for c in result.mcp_tools_called]
    for tool in scenario.expected_tools:
        assert tool in called, f"expected {tool} via MCP, called {called}"
    for tool in scenario.forbidden_tools:
        assert tool not in called, f"must NOT call {tool}, called {called}"


@requires_llm
@pytest.mark.parametrize("scenario", TOOL_SCENARIOS, ids=lambda s: s.id)
def test_mcp_use(mcp_agent, scenario):
    result = run_once(mcp_agent, scenario)
    assert_test(test_case=to_mcp_test_case(result),
                metrics=[MCPUseMetric(threshold=THRESHOLD, model=judge())])
