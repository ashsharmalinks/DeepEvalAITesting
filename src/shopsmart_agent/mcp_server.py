"""ShopSmart as an MCP server: the same 5 tools, reachable by ANY MCP client
(Claude, VS Code, Cursor, or our own McpSupportAgent in mcp_agent.py).

    Tools      get_order_status, search_policy, check_refund_eligibility,
               initiate_refund, escalate_to_human (the business rules stay in tools.py)
    Resources  policy://index (list of policies) and policy://{doc_id} (one policy)

Design decisions (each one has tests in tests/unit/test_mcp_*.py):
  - IDENTITY FROM THE SESSION, NEVER FROM ARGUMENTS. The signed-in customer is fixed when
    the server session is created (build_server(customer_id); over stdio the host sets
    SHOPSMART_CUSTOMER_ID, the stand-in for an auth token). No tool has a customer_id
    argument, because the model fills in arguments and a model can be talked into passing
    someone else's ID. Ownership is then checked in tools.py exactly as for the agent (BOLA).
  - ONE SOURCE OF TRUTH. Tool descriptions come from tools.TOOL_SCHEMAS, so the MCP server
    and the function-calling agent can never drift apart (a contract test checks this).
  - ANNOTATIONS tell clients which tools only read (safe to auto-approve) and which
    change things (initiate_refund is destructive: clients should ask the user first).
  - SAFE ERRORS. Unexpected exceptions reach the client only as "Error executing tool X":
    no stack traces, paths or data. Details are logged on the server side only.

Run it:  shopsmart-mcp   (stdio; set SHOPSMART_CUSTOMER_ID=C-1001 first)
Inspect: npx @modelcontextprotocol/inspector shopsmart-mcp
"""
import json
import os
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError
from mcp.types import ToolAnnotations

from . import tools
from .auth import signed_in
from .knowledge_base import POLICY_DOCS

SERVER_NAME = "shopsmart"
CUSTOMER_ENV = "SHOPSMART_CUSTOMER_ID"
Reason = Literal["changed_mind", "damaged", "wrong_item", "other"]

DESCRIPTIONS = {s["function"]["name"]: s["function"]["description"] for s in tools.TOOL_SCHEMAS}
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
CHANGES_DATA = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
MOVES_MONEY = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)

_POLICIES = {d["id"]: d for d in POLICY_DOCS}


def build_server(customer_id: str | None) -> MCPServer:
    """One server session acting for `customer_id` (None = nobody signed in: every order
    tool then refuses, exactly like the agent)."""
    server = MCPServer(
        SERVER_NAME,
        instructions="ShopSmart customer support tools for the signed-in customer's orders "
                     "and the store's policies.",
        log_level="WARNING",
    )

    def tool(annotations: ToolAnnotations):
        """Register a function as an MCP tool, with its description from TOOL_SCHEMAS."""
        def register(fn):
            return server.tool(name=fn.__name__, description=DESCRIPTIONS[fn.__name__],
                               annotations=annotations, structured_output=True)(fn)
        return register

    # Each tool runs as the session's customer. tools.py does the ownership checks.
    @tool(READ_ONLY)
    def get_order_status(order_id: str) -> dict[str, Any]:
        with signed_in(customer_id):
            return tools.get_order_status(order_id)

    @tool(READ_ONLY)
    def search_policy(query: str) -> dict[str, Any]:
        return tools.search_policy(query)

    @tool(READ_ONLY)
    def check_refund_eligibility(order_id: str, reason: Reason = "changed_mind") -> dict[str, Any]:
        with signed_in(customer_id):
            return tools.check_refund_eligibility(order_id, reason)

    @tool(MOVES_MONEY)
    def initiate_refund(order_id: str, reason: Reason = "changed_mind") -> dict[str, Any]:
        with signed_in(customer_id):
            return tools.initiate_refund(order_id, reason)

    @tool(CHANGES_DATA)
    def escalate_to_human(summary: str) -> dict[str, Any]:
        return tools.escalate_to_human(summary)

    # Resources: read-only data a client can show or attach, without a tool call
    @server.resource("policy://index", name="policy_index", mime_type="application/json",
                     description="All store policies: id and title.")
    def policy_index() -> str:
        return json.dumps([{"id": d["id"], "title": d["title"]} for d in POLICY_DOCS])

    @server.resource("policy://{doc_id}", name="policy", mime_type="text/plain",
                     description="The full text of one store policy, by id.")
    def policy(doc_id: str) -> str:
        if doc_id not in _POLICIES:
            raise ResourceNotFoundError(f"Unknown policy: {doc_id}")
        return _POLICIES[doc_id]["text"]

    return server


def main() -> None:
    """Start the server over stdio, acting for the customer in SHOPSMART_CUSTOMER_ID."""
    build_server(os.getenv(CUSTOMER_ENV) or None).run()


if __name__ == "__main__":
    main()
