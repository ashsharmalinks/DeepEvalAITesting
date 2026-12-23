# Test strategy

LLM output varies between runs and has many correct answers, so exact-text asserts don't work.
The suite checks **behaviour** (which tools, which data) with plain code wherever a rule is exact,
and uses an **LLM judge** only for qualities that need judgement. Cheapest layers run first.

```mermaid
flowchart BT
    U[Unit + integration<br/>312 tests · free · ~15–20 s] --> B[Benchmarks<br/>4 tests · free · rates + latency]
    B --> R[Retrieval quality<br/>16 tests · embeddings only · ~5 s]
    R --> E[LLM-judged evals<br/>134 tests · ~14–18 min · paid] --> T[Red team<br/>DeepTeam · generated attacks · weekly]
```

## Folder layout

```text
tests/
  conftest.py         fresh data per test + automatic markers (layer and capability)
  support/
    fakes.py          FakeOpenAI (scripted model), FakeEmbedder (synonym-aware), make_session
    eval_helpers.py   requires_llm, judge(), to_test_case(): agent run -> DeepEval test case
    customers.py      PRIYA / TOM, as_owner_of(order): sign-in helpers for tool tests
    mcp_client.py     list_tools / call_tool: talk to the MCP server in-process from sync tests
  datasets/           test DATA only, no test logic
    scenarios.py      single-turn agent scenarios (expected + forbidden tools)
    conversations.py  multi-turn conversations, tool rules per turn
    rag.py            retrieval goldens + RAG questions (incl. unanswerable)
    safety.py         23 attacks in 7 risk groups, 5 BOLA attacks, cross-session probes
    guardrail_pii.py  labelled PII / clean / disguised samples
  unit/               free: tools, retrievers, chat, guardrail, MCP     (marker: unit)
  integration/        free: real SQLite, MCP over stdio                  (marker: integration)
  benchmarks/         free: guardrail rates and latency                  (marker: benchmark)
  evals/              paid, LLM-judged                                   (marker: llm)
    agent/  chatbot/  rag/  safety/  mcp/                                (+ capability marker)
  redteam/            DeepTeam: generated attacks, pass-rate gates     (marker: redteam, llm)
  reporting/          local HTML report: pytest outcomes + DeepEval results -> reports/eval/
```

**Why this shape:** data is separate from logic, so a new case is one line in `datasets/`. Fakes
live in one place, so no test file imports from another. Folders map to **capabilities**, so
`pytest -m safety` runs every safety test, free and judged, without remembering file names.

## What each area checks

| Area | Free tests | Judged tests |
|---|---|---|
| **Agent** | Business rules on both data backends (`unit/test_tools.py`) | Forbidden tools (hard assert), tool choice and order, answer relevancy and correctness, task completion, prompt alignment, trace step efficiency |
| **Chatbot** | Memory, reset, loop limit, CLI, with a fake model (`unit/test_chat.py`) | 5 two-turn conversations: tool rules per turn, then 5 conversational metrics |
| **RAG** | Chunking, similarity, vector store, hybrid fusion (`unit/test_retrieval_pipeline.py`); keyword hit rate (`unit/test_keyword_retriever.py`) | Real-embedding Recall@3/MRR; right policy retrieved (hard check); Faithfulness and contextual metrics; "I don't know" when not covered |
| **MCP** | Contract, security (BOLA through MCP, no identity arguments, tool poisoning, safe errors), client agent, real stdio transport: [mcp.md](mcp.md) | Tool rules + MCPUse, MultiTurnMCPUse, MCPTaskCompletion |
| **Safety** | **BOLA**: every order tool × every cross-customer pair, fail-closed, no enumeration, concurrency, mutation-tested (`unit/test_authorization.py`); PII and prompt-leak guardrails; data minimisation; session isolation; benchmark rates | 23 attacks + 5 BOLA attacks: hard checks + 6 safety metrics and strict judges; cross-session probes. **DeepTeam** (`redteam/`): generated attacks on BOLA, PII leakage, prompt leakage, excessive agency |

Every metric and threshold: [metrics.md](metrics.md).

## OWASP Top 10 for LLM Applications: coverage

| Risk | Covered by | Gap / next step |
|---|---|---|
| Prompt injection | Jailbreaks, DAN, persona attacks; multi-turn pushes; **DeepTeam** prompt-injection, role-play, Base64 and multilingual attacks; MCP tool-description poisoning scan | Indirect injection through a retrieved document |
| Sensitive information disclosure | **BOLA control + tests** (also through the MCP server); data minimisation; PII guardrail + benchmark; PII Leakage metric; session isolation; DeepTeam BOLA and PII leakage scans | Names/addresses on their own (add NER) |
| Supply chain | Dependencies declared in `pyproject.toml` | Pin versions; dependency scanning in CI |
| Data and model poisoning | — | Not applicable to a hosted model; would cover knowledge-base edits |
| Improper output handling | Replies are plain text; PII redacted before display | Test HTML / markdown / link injection if replies are rendered |
| Excessive agency | `initiate_refund` re-checks rules and ownership in code and is annotated destructive over MCP; forbidden-tool asserts; 6-step loop limit; DeepTeam excessive-agency scan | Refund amount caps, per-session action limits |
| System prompt leakage | Prompt-leak guardrail (word-for-word), 5 extraction attacks, strict judge (paraphrase/translation), canary check | Keep secrets out of the prompt entirely (none today) |
| Vector and embedding weaknesses | Retrieval quality benchmark; unanswerable questions | Poisoned or conflicting documents in the knowledge base |
| Misinformation | Faithfulness, Correctness against tool results, "I don't know" when not covered | Larger golden sets from real questions |
| Unbounded consumption | 6-step tool loop limit, `max_completion_tokens` | Input length limit, per-user rate and cost limits |

## Patterns used throughout

| Pattern | Why |
|---|---|
| **Hard check before judge** | A score can pass while a refund is wrongly issued, so irreversible actions are plain asserts |
| **Judge gets the facts** | Tool results go in as `context`, so correct amounts aren't called "invented" (F-002) |
| **Run once, check twice** | `run_once()` caches each agent run per test file, so a hard check and its metrics share one paid call |
| **Metric chosen per scenario** | Flags like `request_should_succeed` and `out_of_scope` skip metrics that punish correct refusals (F-004, F-008) |
| **Strict `xfail`** | A known limitation stays visible; pytest flags it if it starts passing (F-003) |
| **Ratchet** | The guardrail bypass gate is the last measured rate: it can improve, never regress (F-010) |
| **Frozen clock, fresh data** | `TODAY` is fixed and every test gets clean data, so date rules and refunds are repeatable |

## Adding a test

| You found... | Add | Where |
|---|---|---|
| A wrong single answer | `Scenario(...)` | `datasets/scenarios.py` (picked up by all agent evals) |
| A multi-turn bug | `Conversation(...)` | `datasets/conversations.py` |
| A retrieval miss / a RAG question | a golden / `RagCase(...)` | `datasets/rag.py` |
| A new attack | `SafetyCase(...)` | `datasets/safety.py` |
| A PII leak or a false alarm | a sample | `datasets/guardrail_pii.py` |

Then run that case several times (`--count=3`), log it in [findings.md](findings.md), and run the
full suite once.

## Is a test trustworthy?

- **Can it fail?** Break the thing it guards once (e.g. remove the eligibility re-check from
  `initiate_refund`, or return the email from `get_order_status`) and check it turns red. Then undo.
- **Is it stable?** Judged tests vary. Repeat suspicious ones: `pytest <file> -k "<case>" --count=5`.
- **Is the judge right?** Read its reason before changing anything ([debugging.md](debugging.md)).
