"""Helpers for the LLM-evaluated tests: skip markers, the judge model, and the
adapter that turns an agent run into a DeepEval test case."""
import json
import os

import pytest
from deepeval.test_case import LLMTestCase, MCPServer, MCPToolCall, ToolCall, Turn

from shopsmart_agent.agent import AgentResult
from shopsmart_agent.config import get_settings

# Skip (not fail) when there is no API key, so the free layers always run.
requires_llm = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set"
)

# Trace-based tests need the live trace that `deepeval test run` records.
requires_deepeval_runner = pytest.mark.skipif(
    os.getenv("DEEPEVAL") is None, reason="Run with: deepeval test run <file>"
)


def judge():
    """The LLM-as-judge. A stronger model than the agent under test."""
    from deepeval.models import OpenAIModel

    return OpenAIModel(model=get_settings().eval_model)


def to_test_case(result: AgentResult, scenario=None) -> LLMTestCase:
    """Convert one agent run into a DeepEval LLMTestCase."""
    return LLMTestCase(
        input=result.input,
        actual_output=result.output,
        expected_output=scenario.expected_output if scenario else None,
        retrieval_context=result.retrieval_context or None,
        # Tool results = ground truth the judge can check facts against (amounts, IDs, dates)
        context=[json.dumps(t.output, default=str) for t in result.tool_calls]
        or ["No tools were called, so there are no tool results."],
        tools_called=[
            ToolCall(name=t.name, input_parameters=t.args, output=t.output)
            for t in result.tool_calls
        ],
        expected_tools=[ToolCall(name=n) for n in scenario.expected_tools] if scenario else None,
    )


# ---------------------------------------------------------------- MCP
def to_mcp_server(result) -> MCPServer:
    """What the MCP server offered in this run (DeepEval's MCPServer: name + tools)."""
    return MCPServer(server_name=result.server_name, transport="stdio",
                     available_tools=result.available_tools)


def to_mcp_tool_calls(result) -> list[MCPToolCall]:
    """Every MCP tool call the agent made, with the raw MCP result."""
    return [MCPToolCall(name=c["name"], args=c["args"],
                        result=c["result"] if c["result"] is not None else output.output)
            for c, output in zip(result.mcp_tools_called, result.tool_calls, strict=True)]


def to_tool_calls(result) -> list[ToolCall]:
    return [ToolCall(name=t.name, input_parameters=t.args, output=t.output)
            for t in result.tool_calls]


def mcp_metadata(result) -> dict:
    """DeepEval's saved results don't include MCP fields, so the server and its tools also go
    in metadata (and the calls in tools_called) to show in the HTML report."""
    return {"mcp_server": result.server_name,
            "mcp_tools_available": [t.name for t in result.available_tools]}


def to_mcp_test_case(result) -> LLMTestCase:
    """One McpSupportAgent run -> a test case for MCPUseMetric (which reads the mcp_ fields;
    tools_called and metadata are only there for the report)."""
    return LLMTestCase(input=result.input, actual_output=result.output,
                       mcp_servers=[to_mcp_server(result)],
                       mcp_tools_called=to_mcp_tool_calls(result),
                       tools_called=to_tool_calls(result) or None,
                       metadata=mcp_metadata(result))


def to_mcp_turns(user_messages: list[str], results) -> list[Turn]:
    """A conversation in the shape DeepEval's multi-turn MCP metrics need (F-016):
        user -> one assistant turn per MCP call -> the assistant's reply
    The metrics only judge exchanges of MORE than 2 turns, so calls attached to the reply
    itself (user -> reply) were skipped and every conversation scored 0.0."""
    turns = []
    for message, result in zip(user_messages, results, strict=True):
        turns.append(Turn(role="user", content=message))
        for mcp_call, tool in zip(to_mcp_tool_calls(result), to_tool_calls(result), strict=True):
            turns.append(Turn(role="assistant", content=f"(calls the {mcp_call.name} tool)",
                              mcp_tools_called=[mcp_call],
                              tools_called=[tool]))                # tools_called: for the report
        turns.append(Turn(role="assistant", content=result.output))
    return turns
