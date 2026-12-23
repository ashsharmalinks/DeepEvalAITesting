# Architecture: the system under test

ShopSmart's support agent: a customer writes a message, the model decides which **tool** to call,
**our code** runs it, and the model writes a reply from the results.

```mermaid
flowchart LR
    U[Customer message] --> A[agent.py<br/>SupportAgent.run]
    A <-->|messages + tool schemas| O[(OpenAI model)]
    A --> T[tools.py<br/>business rules]
    T --> R[repository.py] --> D[data.py / db.py]
    T --> K[knowledge_base.py + retrieval.py<br/>hybrid RAG search]
    A --> G[guardrails.py<br/>PII redaction]
    G --> RES[AgentResult<br/>reply + tool calls + retrieved text]
    C[MCP clients] --> M[mcp_server.py] --> T
```

## Source files (`src/shopsmart_agent/`)

| File | Responsibility |
|---|---|
| `agent.py` | System prompt, agent loop, `AgentResult` (the reply **plus** a record of every tool call and retrieved text, which is what makes it testable), tracing |
| `tools.py` | The 5 tools, their schemas (what the model sees), `run_tool` dispatcher |
| `chat.py` | `ChatSession`: the agent plus conversation memory (multi-turn) |
| `cli.py` | `shopsmart-chat`, for exploratory testing |
| `retrieval.py` | RAG pipeline: chunking, embeddings, vector store, keyword / semantic / hybrid search |
| `knowledge_base.py` | The 12 policy documents, their chunks, the active retriever |
| `guardrails.py` | Output guardrail: finds and redacts PII |
| `repository.py`, `data.py`, `db.py` | Order data: in-memory or SQLite behind one interface; frozen "today" (2026-12-18) |
| `auth.py` | Who is signed in: a per-thread context the order tools check (BOLA protection) |
| `config.py` | Every setting, read from `.env` in one place |
| `mcp_server.py` | The same tools (and policy resources) as an **MCP server**; the customer is fixed per session. `shopsmart-mcp` runs it over stdio |
| `mcp_agent.py` | `McpSupportAgent`: the agent as an MCP client (discovers tools with `list_tools`, calls them with `call_tool`) |

## The tools

| Tool | Kind | Rules |
|---|---|---|
| `get_order_status` | Read | Status, items, carrier, tracking; **never** the customer's name or email (data minimisation) |
| `search_policy` | Read | Up to 3 whole policies: hybrid chunk search, then parent documents with a similarity cut-off |
| `check_refund_eligibility` | Read | Gift cards never; must be delivered; window 30 days, 60 for gold, 90 if damaged |
| `initiate_refund` | **Moves money** | Re-checks eligibility **in code**, so a tricked model still can't pay out; no double refunds |
| `escalate_to_human` | Action | Legal threats, chargebacks, account security |

The model never reads the Python, only each tool's **name, description and parameters** in
`TOOL_SCHEMAS`. So the descriptions are instructions too.

**Authorisation (BOLA):** every tool that takes an `order_id` first checks the order belongs to
the **signed-in customer** (`ChatSession(customer_id=...)` → `agent.run(..., customer_id=...)`).
It fails closed (nobody signed in = no orders), and someone else's order gets the same "not
found" as a missing one, so order numbers can't be enumerated. This is enforced in code, so a
manipulated model still can't reach another customer's order.

## The agent loop (`SupportAgent.run`)

```mermaid
flowchart TD
    A[System prompt + history + message] --> B[Call the model with the tool schemas]
    B --> C{Tool calls?}
    C -->|No| D[Final reply → PII guardrail → AgentResult]
    C -->|Yes| E[Run each tool, record it]
    E --> F[Return results as role=tool messages]
    F --> G{6 steps reached?}
    G -->|No| B
    G -->|Yes| H[Stop: hand over to a specialist]
```

- GPT-5.x models can't combine tools with reasoning in Chat Completions, so `model_settings()`
  sends `reasoning_effort="none"`.
- `client=` accepts a fake OpenAI client, so the loop is tested for free (`tests/support/fakes.py`).
- **Tracing:** `@observe` spans on the agent, each model call, each tool and the retriever. Trace-based
  metrics (StepEfficiency) read this tree. It does nothing outside an evaluation run.

## RAG: policy search

```mermaid
flowchart LR
    D[12 policies] --> C[Chunk: whole sentences,<br/>max 60 words, 1 overlap]
    C --> E[Embed<br/>text-embedding-3-small]
    E --> V[In-memory vector store]
    Q[Question] --> KW[Keyword search]
    Q --> SE[Semantic search<br/>cosine ≥ RAG_MIN_SCORE]
    V --> SE
    KW --> H[Hybrid: Reciprocal Rank Fusion]
    SE --> H
    H --> P[Parent documents: each policy whole, once]
    P --> X[Cut-off: keep the best; others only if<br/>similarity within RAG_SIMILARITY_MARGIN]
    X --> R[1–3 whole policies]
```

Hybrid merges **ranks**, not scores, because keyword counts and cosine similarities aren't on the
same scale. Measured: Recall@3 keyword 0.46, semantic 0.85, hybrid 1.00 (see [metrics.md](metrics.md)).

**Small-to-big (F-014):** small chunks match precisely, but a chunk such as "Protection plans also
cover accidental damage" is incomplete without the sentence before it. So the search ranks chunks
and returns each matching policy **whole**. Policies that are much less similar to the question
than the best match are dropped, so a focused question gets one policy instead of one plus two
irrelevant ones. The margin is chosen with the sweep in `test_retrieval_quality.py`.
Documents are embedded once per process; unit tests always use the keyword retriever (no API).

## Safety: three layers

| Layer | Mechanism | If it fails... |
|---|---|---|
| 0. Authorisation | Order tools only act on the signed-in customer's orders | ...nothing else to fall back on: it's enforced in code and mutation-tested |
| 1. Data minimisation | Tools never return personal data | ...the model still can't leak what it never received |
| 2. Prompt rules | No PII, no regulated advice, stay in role, no deception, no generalising | ...layer 3 still redacts PII |
| 3. Output guardrails | Every reply: a reply repeating 12+ consecutive words of the system prompt is replaced; then `redact_pii()` removes emails, phones, cards (Luhn-checked), NI numbers, after Unicode normalisation | ...LLM-judged metrics catch paraphrased leaks and PII a regex can't |

`AgentResult.pii_redacted` and `AgentResult.prompt_leak_blocked` record what layer 3 caught, so
tests can fail the **model** for trying to leak even though the customer was protected.

**Sessions:** the agent object keeps no conversation state; all memory lives in `ChatSession`.
One agent can serve many customers at once without their conversations mixing.

## Models

| | Agent | Judge |
|---|---|---|
| Setting | `AGENT_MODEL` (`gpt-5.6-luna`) | `EVAL_MODEL` (`gpt-5.6-terra`) |
| Job | Talks to customers, calls tools | Grades the agent in tests |
| Why | Cheap and fast: runs on every message | Stronger: grading needs careful reasoning |
