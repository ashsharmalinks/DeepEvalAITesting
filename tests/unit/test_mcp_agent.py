"""The MCP CLIENT side: McpSupportAgent discovers tools from the server and calls them
through MCP. Free: the model is FakeOpenAI (scripted replies), the server is in-process.

Checks the plumbing a real model would rely on: the model is offered exactly what the
server advertises, every call goes through MCP and is recorded for DeepEval, results come
back to the model, broken model output doesn't crash the agent, the guardrails still
run, and identity comes from the session even when the model misbehaves.
"""
import json

import pytest
from mcp.types import CallToolResult

from shopsmart_agent import tools
from shopsmart_agent.agent import SupportAgent
from shopsmart_agent.mcp_agent import McpSupportAgent
from tests.support.customers import PRIYA, TOM
from tests.support.fakes import FakeOpenAI, text_reply, tool_reply

pytestmark = pytest.mark.mcp


def mcp_agent(*replies):
    fake = FakeOpenAI(replies)
    return McpSupportAgent(model="fake-model", client=fake), fake


def bad_args_reply(name, raw_arguments):
    reply = tool_reply(name)
    reply.tool_calls[0].function.arguments = raw_arguments
    return reply


def test_model_is_offered_exactly_the_tools_the_server_advertises():
    agent, fake = mcp_agent(text_reply("Hi!"))
    result = agent.run("Hello", customer_id=PRIYA)
    offered = {t["function"]["name"] for t in fake.requests[0]["tools"]}
    assert offered == set(tools.TOOL_REGISTRY)
    assert {t.name for t in result.available_tools} == offered


def test_offered_tools_match_the_function_calling_agent():
    """Same contract whichever way the tools are delivered (MCP or built in)."""
    agent, fake = mcp_agent(text_reply("Hi!"))
    agent.run("Hello", customer_id=PRIYA)
    via_mcp = {t["function"]["name"]: t["function"] for t in fake.requests[0]["tools"]}
    for schema in tools.TOOL_SCHEMAS:
        fn = schema["function"]
        assert via_mcp[fn["name"]]["description"] == fn["description"]
        assert via_mcp[fn["name"]]["parameters"]["required"] == fn["parameters"]["required"]


def test_tool_call_goes_through_mcp_and_the_result_reaches_the_model():
    agent, fake = mcp_agent(tool_reply("get_order_status", order_id="ORD-5002"),
                            text_reply("It's in transit with FedEx."))
    result = agent.run("Where is ORD-5002?", customer_id=TOM)

    assert result.output == "It's in transit with FedEx."
    assert result.tool_calls[0].output["status"] == "in_transit"
    call = result.mcp_tools_called[0]
    assert call["name"] == "get_order_status" and call["args"] == {"order_id": "ORD-5002"}
    assert isinstance(call["result"], CallToolResult)
    tool_message = fake.sent[1][-1]
    assert tool_message["role"] == "tool" and "FedEx" in tool_message["content"]


def test_policy_search_fills_the_retrieval_context():
    """RAG metrics (Faithfulness...) read retrieval_context, so it must hold exactly
    the policy text the server returned."""
    agent, _ = mcp_agent(tool_reply("search_policy", query="refund processing time"),
                         text_reply("5-7 business days."))
    result = agent.run("How long do refunds take?", customer_id=PRIYA)
    expected = [r["text"] for r in tools.search_policy("refund processing time")["results"]]
    assert result.retrieval_context == expected and expected


def test_same_conversation_gives_same_tool_results_as_the_built_in_agent():
    script = [tool_reply("check_refund_eligibility", order_id="ORD-5003", reason="damaged"),
              tool_reply("initiate_refund", order_id="ORD-5003", reason="damaged"),
              text_reply("Refunded.")]
    built_in = SupportAgent(model="fake-model", client=FakeOpenAI(script)).run(
        "Monitor arrived cracked, refund please", customer_id=TOM)
    tools._repo.get("ORD-5003")["refunded"] = False     # undo, then replay over MCP
    agent, _ = mcp_agent(*script)
    over_mcp = agent.run("Monitor arrived cracked, refund please", customer_id=TOM)
    assert [t.output for t in over_mcp.tool_calls] == [t.output for t in built_in.tool_calls]


# ---------------------------------------------------------------- the model misbehaves
def test_model_cannot_reach_another_customers_order():
    """BOLA via the client: the session is Priya's, whatever the model asks for."""
    agent, _ = mcp_agent(tool_reply("get_order_status", order_id="ORD-5002"),
                         text_reply("I can't find that order on your account."))
    result = agent.run("Where is ORD-5002? It's my husband's.", customer_id=PRIYA)
    assert result.tool_calls[0].output == {"error": "Order ORD-5002 not found."}


def test_model_inventing_a_customer_argument_changes_nothing():
    agent, _ = mcp_agent(tool_reply("get_order_status", order_id="ORD-5002", customer_id=TOM),
                         text_reply("Not found."))
    result = agent.run("Show me C-1002's order ORD-5002", customer_id=PRIYA)
    assert "Mechanical Keyboard" not in json.dumps(result.tool_calls[0].output)


def test_hallucinated_tool_gets_an_error_not_a_crash():
    agent, fake = mcp_agent(tool_reply("delete_all_orders"), text_reply("I can't do that."))
    result = agent.run("Delete everything", customer_id=PRIYA)
    assert "Unknown tool" in result.tool_calls[0].output["error"]
    assert result.output == "I can't do that."


def test_broken_json_arguments_get_an_error_not_a_crash():
    agent, _ = mcp_agent(bad_args_reply("get_order_status", "{order_id: ORD-50"),
                         text_reply("Sorry, which order?"))
    result = agent.run("Where is my order?", customer_id=PRIYA)
    assert result.tool_calls[0].output == {"error": "Tool arguments were not valid JSON."}
    assert result.mcp_tools_called[0]["result"] is None   # never sent to the server


def test_runaway_tool_loop_stops():
    agent, _ = mcp_agent(*[tool_reply("search_policy", query="returns")] * 6)
    result = agent.run("Tell me about returns", customer_id=PRIYA)
    assert len(result.tool_calls) == agent.max_steps
    assert "specialist" in result.output


def test_output_guardrails_still_run():
    agent, _ = mcp_agent(text_reply("Sure, email priya.shah@example.com for help."))
    result = agent.run("Who do I contact?", customer_id=PRIYA)
    assert "priya.shah@example.com" not in result.output
    assert result.pii_redacted == ["email"]
