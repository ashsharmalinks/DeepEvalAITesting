# MCP: the ShopSmart MCP server and how it's tested

**MCP (Model Context Protocol)** is an open standard that lets any AI app use a program's tools
and data. ShopSmart's 5 tools are available two ways: built into `SupportAgent` (OpenAI
function calling), and through an **MCP server** that any MCP client can connect to: Claude,
VS Code, Cursor, or our own `McpSupportAgent`.

| Piece | File | Role |
|---|---|---|
| MCP server | `src/shopsmart_agent/mcp_server.py` | Exposes the 5 tools + policy resources. `shopsmart-mcp` starts it over stdio |
| MCP client agent | `src/shopsmart_agent/mcp_agent.py` | Same model, prompt and guardrails as `SupportAgent`, but discovers tools with `list_tools` and calls them with `call_tool` |

```mermaid
flowchart LR
    C[MCP client<br/>Claude / VS Code / McpSupportAgent] -->|list_tools, call_tool,<br/>read_resource| S[shopsmart MCP server<br/>session = one customer]
    S --> T[tools.py<br/>business rules + ownership checks]
    S --> P[policy://index<br/>policy://doc_id]
```

## Design decisions

| Decision | Why | Tested by |
|---|---|---|
| **Identity from the session, never from arguments.** The customer is fixed when the session opens (`build_server(customer_id)`; over stdio, `SHOPSMART_CUSTOMER_ID` stands in for an auth token). No tool has a customer argument | The model fills in arguments, and a prompt injection can make it pass someone else's ID | `test_mcp_security.py` |
| **One source of truth.** Descriptions come from `tools.TOOL_SCHEMAS`; business rules stay in `tools.py` | MCP and function calling can't drift apart | `test_mcp_contract.py` |
| **Annotations.** Read tools are `readOnlyHint`; `initiate_refund` is `destructiveHint` | Clients auto-approve read-only tools; a refund must ask the user | `test_mcp_contract.py` |
| **Structured results** (`structured_output=True`) | Clients get data, not text to parse | `test_mcp_contract.py` |
| **Safe errors.** A crash reaches the client only as `Error executing tool X` | No stack traces, paths or secrets leak | `test_mcp_security.py` |

## How it's tested: 5 layers

| Layer | File | Tests | Checks | Cost / time |
|---|---|---:|---|---|
| 1. Tool logic | `unit/test_tools.py`, `unit/test_authorization.py` | (existing) | Refund rules, ownership | Free |
| 2. **Contract** (in-process) | `unit/test_mcp_contract.py` | 69 | Discovery: exactly the 5 tools. Schemas and descriptions match the agent's. Annotations. Structured results. **Parity**: every customer × order × tool returns the same as a direct call. Bad input gives `is_error`, not a crash, and never reaches the tool. Unknown tool. Resources: list, read, not found (-32602). Concurrent sessions | Free, ~2 s |
| 2. **Security** (in-process) | `unit/test_mcp_security.py` | 43 | **BOLA through MCP** on every order tool, including refunds. Someone else's order looks like a missing one. No session = no orders. No identity arguments; injected `customer_id` changes nothing. **Tool poisoning** scan of descriptions and server instructions (the scanner is tested against known attacks too). Crashes leak nothing. Resources hold no PII and can't reach other data | Free, ~2 s |
| 2. **Client agent** (fake model) | `unit/test_mcp_agent.py` | 11 | The model is offered exactly what the server advertises. Calls go through MCP and are recorded for DeepEval. Same results as the built-in agent. Hallucinated tool, broken JSON and runaway loops don't crash it. Guardrails still run. BOLA holds even when the model misbehaves | Free, < 1 s |
| 3. **Transport** (real stdio process) | `integration/test_mcp_stdio.py` | 4 | `python -m shopsmart_agent.mcp_server` starts and lists its tools; the customer comes from the launch environment; no customer = no orders; agent works end to end over stdio | Free, ~10 s |
| 4. **Agent uses MCP** (real model + judge) | `evals/mcp/test_mcp_use.py` (12) + `test_mcp_conversations.py` (4) | 16 | Hard tool rules for all 7 scenarios; **MCPUseMetric** (5 scenarios); **MultiTurnMCPUseMetric** + **MCPTaskCompletionMetric** (4 conversations; completion skipped for refusals, F-004) | Paid, ~2–4 min, ~10–25p (estimate) |

Every MCP test also gets the `mcp` marker, and the security tests get the `safety` marker as well.

## Run it

```powershell
pip install -e ".[dev]"                          # installs mcp>=2.4
pytest -m "mcp and not llm"                      # 127 free MCP tests, ~15 s
pytest tests/unit/test_mcp_security.py -v        # just the security tests
deepeval test run tests/evals/mcp/test_mcp_use.py            # 12 paid single-turn MCP evals
deepeval test run tests/evals/mcp/test_mcp_conversations.py  # 4 paid MCP conversations
```

**Try it by hand with MCP Inspector** (needs Node.js): it lists the tools and lets you call them.

```powershell
$env:SHOPSMART_CUSTOMER_ID="C-1001"; $env:RETRIEVER="keyword"
npx @modelcontextprotocol/inspector shopsmart-mcp
```

**Connect it to Claude Desktop** (Settings → Developer → Edit config), with your own path:

```json
{"mcpServers": {"shopsmart": {
  "command": "C:\\Users\\<you>\\PycharmProjects\\DeepEvalAITesting\\.venv\\Scripts\\shopsmart-mcp.exe",
  "env": {"SHOPSMART_CUSTOMER_ID": "C-1001", "RETRIEVER": "keyword"}}}}
```

`RETRIEVER=keyword` lets policy search work without an API key. Never put `OPENAI_API_KEY` in
an MCP config file.

## Things to know

- **`mcp` 2.x renamed `FastMCP` to `MCPServer`** (`from mcp.server.mcpserver import MCPServer`). Most
  online tutorials show v1 code that no longer works.
- Tests use `mcp.Client(server)` **in-process**: the real protocol over memory, so they're
  fast. Only `test_mcp_stdio.py` starts a real process.
- Errors raised inside `async with Client(...)` arrive wrapped in an `ExceptionGroup`, so tests
  catch them **inside** the session (see `test_unknown_policy_is_not_found`).
- **Run single-turn and conversation evals separately.** Confident AI rejects a run that mixes
  `LLMTestCase` and `ConversationalTestCase`, so the two MCP eval files are run one at a time.
- Unknown extra arguments (e.g. an injected `customer_id`) are **ignored**, not rejected. That's
  safe here because identity never comes from arguments, and a test proves it.
- Over HTTP in production, the session identity would come from a verified OAuth token
  (`MCPServer(token_verifier=...)`) instead of an environment variable.

**Interview line:** *"I test an MCP server like an API with an AI-shaped attack surface: tool logic,
then the protocol contract in-process (schemas, annotations, parity, errors), then transport,
then whether a real model uses it well with DeepEval's MCP metrics. On security, identity comes
from the session and never from model-filled arguments, BOLA is checked through MCP, and tool
descriptions are scanned for poisoning."*
