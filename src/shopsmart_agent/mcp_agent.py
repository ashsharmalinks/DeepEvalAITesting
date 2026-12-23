"""The support agent as an MCP CLIENT: it knows nothing about our tools in advance.

Each run it connects to an MCP server, asks it which tools exist (list_tools), hands
those tool definitions to the model, and executes the model's tool calls with call_tool.
Same model, system prompt and output guardrails as SupportAgent; only the tool plumbing
differs. This is how Claude, VS Code or Cursor would use our server.

Identity: the customer is chosen when the server session is opened
(server_factory(customer_id)), not passed to any tool, so the model cannot change it.

    agent = McpSupportAgent()
    result = agent.run("Where is ORD-5002?", customer_id="C-1002")
    result.mcp_tools_called     # what DeepEval's MCP metrics judge
"""
import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mcp import Client
from mcp.types import CallToolResult, Tool

from .agent import SYSTEM_PROMPT, AgentResult, SupportAgent, ToolTrace, apply_output_guardrails
from .mcp_server import SERVER_NAME, build_server


@dataclass
class McpAgentResult(AgentResult):
    server_name: str = SERVER_NAME
    available_tools: list[Tool] = field(default_factory=list)   # what list_tools returned
    mcp_tools_called: list[dict] = field(default_factory=list)  # {name, args, result}


def to_openai_tool(tool: Tool) -> dict:
    """An MCP tool definition -> OpenAI function-calling format (the model only sees this)."""
    return {"type": "function", "function": {
        "name": tool.name, "description": tool.description or "",
        "parameters": tool.input_schema}}


def tool_output(call: CallToolResult) -> dict:
    """The part of an MCP tool result the model reads next."""
    text = " ".join(getattr(c, "text", "") for c in call.content).strip()
    if call.is_error:
        return {"error": text or "The tool failed."}
    if isinstance(call.structured_content, dict):
        return call.structured_content
    try:
        return json.loads(text)
    except ValueError:
        return {"result": text}


class McpSupportAgent(SupportAgent):
    def __init__(self, server_factory: Callable[[str | None], Any] = build_server, **kwargs):
        """`server_factory(customer_id)` returns anything mcp.Client accepts: an in-process
        MCPServer (default, fast) or StdioServerParameters (a real subprocess)."""
        super().__init__(**kwargs)
        self.server_factory = server_factory

    def run(self, user_message: str, history: list[dict] | None = None,
            customer_id: str | None = None) -> McpAgentResult:
        return asyncio.run(self._arun(user_message, history, customer_id))

    async def _arun(self, user_message: str, history: list[dict] | None,
                    customer_id: str | None) -> McpAgentResult:
        start = time.perf_counter()
        result = McpAgentResult(input=user_message, output="")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []),
                    {"role": "user", "content": user_message}]

        async with Client(self.server_factory(customer_id)) as client:
            result.available_tools = (await client.list_tools()).tools        # discovery
            schemas = [to_openai_tool(t) for t in result.available_tools]

            for _ in range(self.max_steps):
                msg = self._call_model(messages, tools=schemas).choices[0].message
                if not msg.tool_calls:
                    result.output = (msg.content or "").strip()
                    break
                messages.append(msg.model_dump(exclude_none=True))
                for tc in msg.tool_calls:
                    output = await self._call_tool(client, tc.function.name,
                                                   tc.function.arguments, result)
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": json.dumps(output, default=str)})
            else:
                result.output = ("Sorry, I couldn't complete that request. "
                                 "Let me connect you with a specialist.")

        apply_output_guardrails(result)
        result.latency_s = time.perf_counter() - start
        return result

    @staticmethod
    async def _call_tool(client: Client, name: str, raw_args: str | None,
                         result: McpAgentResult) -> dict:
        """Execute one tool call through MCP and record it."""
        try:
            args = json.loads(raw_args or "{}")
        except ValueError:
            args, output, call = {}, {"error": "Tool arguments were not valid JSON."}, None
        else:
            call = await client.call_tool(name, args)
            output = tool_output(call)
        result.tool_calls.append(ToolTrace(name, args, output))
        result.mcp_tools_called.append({"name": name, "args": args, "result": call})
        if name == "search_policy":
            result.retrieval_context += [r["text"] for r in output.get("results", [])]
        return output
