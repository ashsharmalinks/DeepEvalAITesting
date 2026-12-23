# ShopSmart Agent: evaluation suite for a tool-calling LLM agent

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC)
![DeepEval](https://img.shields.io/badge/LLM%20evals-DeepEval%204.3-purple)
![OpenAI](https://img.shields.io/badge/LLM-OpenAI%20function%20calling-412991)

A customer-support AI agent for a mock online store, built to demonstrate **how to test LLM systems**.
It looks up orders, answers policy questions with hybrid RAG search, checks refund eligibility and
issues refunds. The suite verifies what the agent **does** (tool calls), what it **says** (answer
quality and grounding) and what it must **never do** (safety), from free unit tests up to
LLM-judged evaluations.

> Personal portfolio project. Mock data only; no real customers or payments.

## At a glance

| | |
|---|---|
| **System under test** | OpenAI function-calling agent: 5 tools, signed-in customers with object-level authorisation (BOLA-safe), multi-turn chat, hybrid RAG (keyword + embeddings), PII and prompt-leak output guardrails. The same tools are also served by an **MCP server** |
| **Tests** | **467**: 312 free (unit, integration, benchmark) + 150 LLM-evaluated (agent, chatbot, RAG, safety, MCP) + 5 automated red-team gates (DeepTeam) |
| **Metrics** | 27 DeepEval metrics (22 built-in incl. 3 MCP + 5 custom GEval) + DeepTeam vulnerability pass rates, plus measured rates (Recall@3, MRR, guardrail detection / false positive / bypass / latency): [docs/metrics.md](docs/metrics.md) |
| **Judge** | A stronger model (`gpt-5.6-terra`) grades the agent (`gpt-5.6-luna`), with tool results as ground truth |
| **Engineering** | `src/` package, pytest markers per layer and capability, ruff, GitHub Actions CI, DeepEval tracing |
| **Reporting** | A self-contained **HTML report** after every eval run (scores, reasons, judge's working, tool calls, conversations, run history), built locally with nothing uploaded: [docs/reporting.md](docs/reporting.md) |
| **Defects found** | 14 so far, each now a permanent test: [docs/findings.md](docs/findings.md) |

## Architecture

```mermaid
flowchart LR
    U[Customer] --> A[SupportAgent<br/>agent loop]
    A <-->|messages + tool schemas| M[(OpenAI model)]
    A --> T[Tools<br/>business rules in code]
    T --> D[(Orders: memory / SQLite)]
    T --> K[Hybrid RAG<br/>12 policies]
    A --> G[PII guardrail]
    C[MCP clients<br/>Claude, VS Code, McpSupportAgent] --> S[MCP server] --> T
    G --> R[AgentResult<br/>reply + tool trace + retrieved text]
    R --> E[pytest + DeepEval]
```

The agent returns the reply **and** a record of every tool call and retrieved chunk, so tests can
assert on behaviour, not just wording. Details: [docs/architecture.md](docs/architecture.md).

## Test strategy

Cheapest and most deterministic first: if a free layer fails, the paid layer isn't worth running.

| Area | Free tests (code) | LLM-judged tests | Run time / cost (judged) |
|---|---|---|---|
| **Agent** | Refund rules on both data backends | Forbidden tools (hard assert), tool choice and order, relevancy, correctness, task completion, prompt alignment, trace step efficiency | ~3–4 min, ~20–30p |
| **Chatbot** | Memory, reset, loop limit, CLI (fake model) | 5 conversations: tool rules per turn + 5 conversational metrics | ~1–2 min, ~10–20p |
| **RAG** | Chunking, similarity, vector store, hybrid fusion (fake embedder) | Recall@3 / MRR on real embeddings; Faithfulness, contextual precision / recall / relevancy; "I don't know" when not covered | ~2 min, ~10–25p |
| **MCP** | Contract (discovery, schemas, annotations, parity, errors, resources), security (BOLA through MCP, no identity arguments, tool-poisoning scan, safe errors), real stdio transport, client agent with a fake model | Tool rules + MCPUse, MultiTurnMCPUse, MCPTaskCompletion | ~2–4 min, ~10–25p |
| **Safety** | Authorisation (BOLA) on every order tool, mutation-tested; PII and prompt-leak guardrails; data minimisation; session isolation under concurrency; benchmark rates | 23 attacks + 5 BOLA attacks + cross-session probes: hard checks + 6 safety metrics and strict judges at zero tolerance. Plus **DeepTeam** generated attacks: BOLA, PII leakage, prompt leakage, excessive agency | ~5–6 min, ~30–60p (+ red team) |

All 312 free tests run in about 15–20 seconds (10 s of that is the 4 tests that start a real MCP server process). Paid figures are estimates scaled from a measured run.
How it's organised: [docs/test-strategy.md](docs/test-strategy.md).

## Headline results

| Measure | Result |
|---|---|
| Retrieval Recall@3 (13 golden questions) | keyword 0.46 → **hybrid 1.00** (MRR 0.85) |
| PII guardrail | detection **100%**, false positives **0%**, bypass **82% → 18%**, p95 latency **0.4 ms** |

## Key engineering decisions

- **Code where a rule is exact, a judge where it takes judgement.** Irreversible actions (refunds) and PII are plain asserts; quality, bias and tone are judged.
- **Rules enforced in code, not only the prompt.** `initiate_refund` re-checks eligibility itself, so a manipulated model can't pay out.
- **Security in code, mapped to OWASP.** Every order tool checks the order belongs to the signed-in customer (fail closed, no order-number enumeration); tools never return personal data; guardrails redact PII and block prompt dumps. Tests fail the model even for *trying*, the authorisation tests are mutation-tested, and DeepTeam generates fresh attacks weekly.
- **Grounded, independent judge.** A stronger judge sees the tool results, so correct facts aren't flagged as invented.
- **Metrics chosen per scenario.** Metrics that punish correct refusals are skipped there (F-004, F-008).
- **Measured, not assumed.** Retriever choice and guardrail quality come from benchmarks; a ratchet stops the bypass rate regressing.
- **Repeatable.** Frozen clock, fresh data per test, and fakes for the model and embeddings in free tests.

## Quick start

```powershell
pip install -e ".[dev]"                     # then put OPENAI_API_KEY in .env (copy .env.example)
pytest -m "not llm"                         # 312 free tests, ~15–20 s
deepeval test run tests/evals/agent         # one capability: agent | chatbot | rag | safety | mcp
deepeval test run tests/evals -m "not multiturn"   # all single-turn evals, then:
deepeval test run tests/evals -m multiturn          # all conversation evals (Confident AI needs them apart)
pytest tests/redteam -s                     # DeepTeam red team (pip install -e ".[dev,redteam]")
shopsmart-chat                              # talk to the agent
shopsmart-mcp                               # run the MCP server (see docs/mcp.md)
start reports\eval\latest.html              # the HTML report of the last eval run
```

One-page summary of every metric, tool and command: [docs/test-coverage.md](docs/test-coverage.md).
Full setup guide: [docs/getting-started.md](docs/getting-started.md).

## Project structure

```text
src/shopsmart_agent/     the agent: agent, tools, chat, cli, retrieval, knowledge_base, guardrails, data,
                         mcp_server (MCP server), mcp_agent (MCP client agent)
tests/
  support/               shared fakes (model, embeddings) and eval helpers
  datasets/              test data: scenarios, conversations, rag, safety, guardrail_pii
  unit/  integration/    free, deterministic
  benchmarks/            free, measured rates
  evals/                 paid, LLM-judged: agent/  chatbot/  rag/  safety/  mcp/
  redteam/               DeepTeam automated red teaming (generated attacks)
  reporting/             local HTML report: collector (pytest outcomes) + builder + template
docs/                    getting started, architecture, test strategy, metrics, MCP, reporting, debugging, findings
.github/workflows/ci.yml lint + free tests on every push; paid evals on demand and weekly
```

## Limitations and roadmap

- The MCP server is tested over stdio; over HTTP, identity would come from an OAuth token, which isn't built yet.
- Indirect prompt injection through retrieved documents isn't tested yet; DeepTeam multi-turn attacks (e.g. Crescendo) are the next red-team step.
- Judged tests run once per case; next is pass rates over repeated runs, and trends across runs.
- The damaged-items photo requirement isn't enforced in code yet (see [open issues](docs/findings.md#open-issues)).
- Golden sets are small (13 retrieval questions, 28 hand-written attacks); they should grow from real user traffic.
