"""Talk to the ShopSmart MCP server from plain (sync) tests, as a real MCP client would.

The server runs IN-PROCESS: mcp.Client(build_server(...)) speaks the real MCP protocol
(initialize, tools/list, tools/call...) over memory streams, with no subprocess or
network. So these tests are as fast as unit tests but see exactly what Claude, VS Code
or Cursor would see. tests/integration/test_mcp_stdio.py covers the real stdio transport.
"""
import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from mcp import Client
from mcp.types import CallToolResult, Tool

from shopsmart_agent.mcp_server import build_server


def with_client(customer_id: str | None, action: Callable[[Client], Awaitable[Any]]) -> Any:
    """Open an MCP session as `customer_id`, run `action(client)`, close the session."""
    async def go():
        async with Client(build_server(customer_id)) as client:
            return await action(client)
    return asyncio.run(go())


def list_tools(customer_id: str | None = None) -> dict[str, Tool]:
    return {t.name: t for t in with_client(customer_id, lambda c: c.list_tools()).tools}


def call_tool(name: str, args: dict, customer_id: str | None = None) -> CallToolResult:
    return with_client(customer_id, lambda c: c.call_tool(name, args))


def error_text(result: CallToolResult) -> str:
    return " ".join(getattr(c, "text", "") for c in result.content)
