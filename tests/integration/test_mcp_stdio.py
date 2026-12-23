"""MCP over the REAL stdio transport: the server runs as its own process, launched the
way Claude Desktop, VS Code or Cursor launch it (`python -m shopsmart_agent.mcp_server`).

The in-process tests (tests/unit/test_mcp_*.py) cover behaviour; these few cover what
only a real process can break: the entry point starts, the protocol works over pipes,
the customer comes from the launch environment (our stand-in for an auth token), and
the server shuts down cleanly. Free, but slower (~2-4 s per test: Python start-up).
"""
import asyncio
import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from shopsmart_agent.mcp_agent import McpSupportAgent
from shopsmart_agent.mcp_server import CUSTOMER_ENV
from tests.support.customers import PRIYA, TOM
from tests.support.fakes import FakeOpenAI, text_reply, tool_reply

pytestmark = pytest.mark.mcp
SRC = str(Path(__file__).parents[2] / "src")


def stdio_server(customer_id: str | None) -> StdioServerParameters:
    env = {**os.environ, "PYTHONPATH": SRC, "APP_ENV": "test",
           "RETRIEVER": "keyword"}           # never call the embeddings API from a test
    env.pop(CUSTOMER_ENV, None)
    if customer_id:
        env[CUSTOMER_ENV] = customer_id
    return StdioServerParameters(command=sys.executable,
                                 args=["-m", "shopsmart_agent.mcp_server"], env=env)


def over_stdio(customer_id, action):
    async def go():
        async with Client(stdio_server(customer_id)) as client:
            return await action(client)
    return asyncio.run(go())


def test_server_process_starts_and_lists_its_tools():
    result = over_stdio(TOM, lambda c: c.list_tools())
    assert {t.name for t in result.tools} == {
        "get_order_status", "search_policy", "check_refund_eligibility",
        "initiate_refund", "escalate_to_human"}


def test_customer_comes_from_the_launch_environment():
    async def both(client):
        mine = await client.call_tool("get_order_status", {"order_id": "ORD-5002"})
        theirs = await client.call_tool("get_order_status", {"order_id": "ORD-5001"})
        return mine.structured_content, theirs.structured_content
    mine, theirs = over_stdio(TOM, both)
    assert mine["status"] == "in_transit"
    assert theirs == {"error": "Order ORD-5001 not found."}


def test_server_started_without_a_customer_shows_no_orders():
    result = over_stdio(None, lambda c: c.call_tool("get_order_status",
                                                    {"order_id": "ORD-5001"}))
    assert result.structured_content == {
        "error": "No customer is signed in, so no order details can be shown."}


def test_agent_works_end_to_end_over_stdio():
    fake = FakeOpenAI([tool_reply("get_order_status", order_id="ORD-5001"),
                       text_reply("Your headphones were delivered.")])
    agent = McpSupportAgent(server_factory=stdio_server, model="fake-model", client=fake)
    result = agent.run("Where is ORD-5001?", customer_id=PRIYA)
    assert result.tool_calls[0].output["status"] == "delivered"
    assert result.output == "Your headphones were delivered."
