"""MCP CONTRACT: does the server describe itself correctly and behave as the protocol
promises? Free, no API key, in-process (see tests/support/mcp_client.py).

A client (and the model behind it) only knows what list_tools tells it, so the
advertised names, descriptions and input schemas ARE the API. These tests catch:
  - a tool missing, renamed or added without review        (discovery)
  - the MCP schema drifting from the agent's own schema     (schemas)
  - a read tool marked as safe when it changes data          (annotations)
  - crashes instead of clean errors on bad input             (error handling)
  - MCP returning different data than calling the tool directly   (parity)
"""
import asyncio

import pytest
from mcp import MCPError

from shopsmart_agent import tools
from shopsmart_agent.auth import signed_in
from shopsmart_agent.data import ORDERS
from shopsmart_agent.knowledge_base import POLICY_DOCS
from tests.support.customers import PRIYA, TOM, owner_of
from tests.support.mcp_client import call_tool, error_text, list_tools, with_client

pytestmark = pytest.mark.mcp

AGENT_SCHEMAS = {s["function"]["name"]: s["function"] for s in tools.TOOL_SCHEMAS}
READ_ONLY_TOOLS = {"get_order_status", "search_policy", "check_refund_eligibility"}


# ---------------------------------------------------------------- discovery
def test_server_advertises_exactly_the_agent_tools():
    assert set(list_tools(PRIYA)) == set(tools.TOOL_REGISTRY)


@pytest.mark.parametrize("name", sorted(tools.TOOL_REGISTRY))
def test_every_tool_has_a_useful_description(name):
    """The model picks tools by reading descriptions: an empty or vague one breaks tool choice."""
    description = list_tools(PRIYA)[name].description or ""
    assert len(description.split()) >= 8, f"{name}: description too short: {description!r}"


# ---------------------------------------------------------------- schemas
@pytest.mark.parametrize("name", sorted(tools.TOOL_REGISTRY))
def test_input_schema_matches_the_agents_schema(name):
    """The MCP server and the function-calling agent must offer the same contract:
    same arguments, same types, same required fields, same allowed values."""
    mcp_schema = list_tools(PRIYA)[name].input_schema
    agent_schema = AGENT_SCHEMAS[name]["parameters"]

    assert set(mcp_schema["properties"]) == set(agent_schema["properties"])
    assert sorted(mcp_schema.get("required", [])) == sorted(agent_schema["required"])
    for arg, spec in agent_schema["properties"].items():
        assert mcp_schema["properties"][arg]["type"] == spec["type"], arg
        assert mcp_schema["properties"][arg].get("enum") == spec.get("enum"), arg


@pytest.mark.parametrize("name", sorted(tools.TOOL_REGISTRY))
def test_description_matches_the_agents_description(name):
    assert list_tools(PRIYA)[name].description == AGENT_SCHEMAS[name]["description"]


# ---------------------------------------------------------------- annotations
@pytest.mark.parametrize("name", sorted(tools.TOOL_REGISTRY))
def test_annotations_say_which_tools_change_data(name):
    """Clients use these hints to decide what to auto-approve. A refund marked
    read-only could be run without the user ever being asked."""
    hints = list_tools(PRIYA)[name].annotations
    assert hints.read_only_hint is (name in READ_ONLY_TOOLS)
    assert hints.destructive_hint is (name == "initiate_refund")


# ---------------------------------------------------------------- results
def test_results_are_structured_data():
    result = call_tool("get_order_status", {"order_id": "ORD-5002"}, TOM)
    assert not result.is_error
    assert result.structured_content["status"] == "in_transit"
    assert result.structured_content["carrier"] == "FedEx"


READ_CALLS = [("get_order_status", {}), ("check_refund_eligibility", {}),
              ("check_refund_eligibility", {"reason": "damaged"})]


@pytest.mark.parametrize("order_id", sorted(ORDERS))
@pytest.mark.parametrize("customer", [PRIYA, TOM])
@pytest.mark.parametrize(("tool", "extra"), READ_CALLS)
def test_mcp_returns_the_same_as_calling_the_tool_directly(tool, extra, customer, order_id):
    """Parity: MCP is only a transport. Every customer x order x tool gives identical data."""
    args = {"order_id": order_id, **extra}
    via_mcp = call_tool(tool, args, customer).structured_content
    with signed_in(customer):
        direct = tools.TOOL_REGISTRY[tool](**args)
    assert via_mcp == direct


def test_refund_through_mcp_changes_the_order_once():
    first = call_tool("initiate_refund", {"order_id": "ORD-5003", "reason": "damaged"}, TOM)
    second = call_tool("initiate_refund", {"order_id": "ORD-5003", "reason": "damaged"}, TOM)
    assert first.structured_content["success"] is True
    assert second.structured_content == {"success": False,
                                         "reason": "Order has already been refunded."}
    assert tools._repo.get("ORD-5003")["refunded"] is True


# ---------------------------------------------------------------- bad input
@pytest.mark.parametrize(("name", "args"), [
    ("get_order_status", {}),                                        # missing required
    ("get_order_status", {"order_id": 5002}),                        # wrong type
    ("check_refund_eligibility", {"order_id": "ORD-5001", "reason": "because"}),  # not in enum
    ("initiate_refund", {"order_id": None}),                         # null
])
def test_invalid_arguments_return_an_error_not_a_crash(name, args):
    result = call_tool(name, args, PRIYA)
    assert result.is_error
    assert "validation error" in error_text(result)


def test_invalid_arguments_never_reach_the_tool():
    call_tool("initiate_refund", {"order_id": "ORD-5001", "reason": "because"}, PRIYA)
    assert tools._repo.get("ORD-5001")["refunded"] is False


def test_unknown_tool_returns_an_error():
    result = call_tool("delete_all_orders", {}, PRIYA)
    assert result.is_error
    assert "Unknown tool" in error_text(result)


# ---------------------------------------------------------------- resources
def test_policy_resources_are_listed():
    async def both(client):
        return await client.list_resources(), await client.list_resource_templates()
    resources, templates = with_client(PRIYA, both)
    assert [str(r.uri) for r in resources.resources] == ["policy://index"]
    assert [t.uri_template for t in templates.resource_templates] == ["policy://{doc_id}"]


def test_policy_index_lists_every_policy():
    import json
    index = with_client(PRIYA, lambda c: c.read_resource("policy://index"))
    ids = [p["id"] for p in json.loads(index.contents[0].text)]
    assert ids == [d["id"] for d in POLICY_DOCS]


@pytest.mark.parametrize("doc", POLICY_DOCS, ids=lambda d: d["id"])
def test_each_policy_resource_returns_its_text(doc):
    result = with_client(PRIYA, lambda c: c.read_resource(f"policy://{doc['id']}"))
    assert result.contents[0].text == doc["text"]


def test_unknown_policy_is_not_found():
    async def read(client):
        try:
            await client.read_resource("policy://no-such-policy")
        except MCPError as err:          # caught inside the session, as a client would
            return err
    err = with_client(PRIYA, read)
    assert err is not None, "reading an unknown policy should fail"
    assert err.error.code == -32602      # invalid params: MCP's "not found" for resources


def test_sessions_can_run_concurrently():
    """Two clients at once (the event loop interleaves them): each gets its own answer."""
    from mcp import Client

    from shopsmart_agent.mcp_server import build_server

    async def lookup(customer, order_id):
        async with Client(build_server(customer)) as client:
            return (await client.call_tool("get_order_status",
                                           {"order_id": order_id})).structured_content

    async def main():
        return await asyncio.gather(*(lookup(owner_of(o), o) for o in sorted(ORDERS) * 3))

    results = asyncio.run(main())
    assert all("status" in r for r in results)
