# ShopSmart Agent: testing an AI agent like production software

[![CI](https://github.com/ashsharmalinks/DeepEvalAITesting/actions/workflows/ci.yml/badge.svg)](https://github.com/ashsharmalinks/DeepEvalAITesting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![DeepEval](https://img.shields.io/badge/LLM%20evals-DeepEval%204.3-purple)
![DeepTeam](https://img.shields.io/badge/red%20team-DeepTeam-c62e2e)
![MCP](https://img.shields.io/badge/MCP-server%20%2B%20client-0a7)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A customer-support **AI agent** for a mock online store (orders, refunds, policy questions), and a
**471-test evaluation suite** that checks what it *does* (tool calls), what it *says* (accuracy and
grounding), and what it must *never* do (leak data, refund the wrong person, follow an attacker).
The tests run from free deterministic checks up to LLM-judged evaluations and generated attacks.

> Portfolio project. Mock data only: no real customers, payments or personal data.

**In 30 seconds:**
- **16 real defects found and fixed**, each locked in by a regression test ([findings](docs/findings.md)).
  They include a broken-access-control hole (**BOLA**) and **7 cases where the test, not the agent,
  was wrong**.
- **316 free tests run in ~15 s** with no API key, using fakes for the model and embeddings. Paid evals
  only run when the free layer is green.
- **Security mapped to the OWASP Top 10 for LLM apps**: authorisation in code (mutation-tested),
  PII and prompt-leak guardrails, 28 hand-written attacks, and **DeepTeam** generated attacks
  (**14 / 14 resisted** in the last scan).
- **Measured, not assumed**: hybrid retrieval Recall@3 **1.00** vs keyword **0.46**; PII guardrail bypass
  **82% → 18%** with 0% false positives at **0.4 ms**.
- Ships its own **MCP server**, tested in 5 layers, and a **local HTML report** for every eval run.

![HTML report of a real RAG evaluation run](docs/images/html-report-overview.png)
<sub>A real run of the RAG evals in the suite's own HTML report, after fixes F-014 and F-015:
case pass rate up 57 points on the previous run. The one remaining failure is the judge's
mistake, not the agent's (see open issues).</sub>

## Bugs this suite caught

The most useful thing a test suite does is find problems. A selection ([all 16](docs/findings.md)):

| | What the tests showed | Root cause | Fix |
|---|---|---|---|
| **F-013** Security | Anyone could read or refund **any** customer's order by guessing its number | No authorisation layer: tools trusted any order ID | Signed-in customer per session; ownership checked in code, failing closed, without revealing which orders exist. 29 tests, mutation-tested (3 planted bugs all caught) |
| **F-010** Guardrail | **82%** of disguised PII (`priya [at] example dot com`, spaced card numbers) got past the filter | Patterns only matched normally written PII | Normalisation + wider patterns: bypass **18%**, detection 100%, false positives 0%. A ratchet stops it regressing |
| **F-003 / F-009** RAG | "My blender came broken" found nothing; "I'm going to sue you" missed the legal-escalation policy | Keyword search matches words, not meaning | Hybrid keyword + embedding search (Recall@3 0.46 → 1.00); policy reworded in customers' language |
| **F-001 / F-005** Agent | The same request issued a refund on one run and asked for confirmation on the next | An ambiguous prompt rule, then an over-correction | Rule rewritten as "question vs. request" with examples; checked with `--count=5` repeat runs |
| **F-014** RAG | 4 of 5 answers were correct, but the retrieved context was mostly padding | Retrieval always returned 3 chunks | Parent-document retrieval with a similarity cut-off, tuned by a real-embedding sweep. Contextual Relevancy pass rate **20% → 100%** |
| **F-004 / F-008 / F-015 / F-016** Test design | Correct refusals failed metrics; "No." counted as an unsupported claim; MCP conversation evals scored 0.0 | **The tests were wrong**: wrong metric for refusals, a non-standalone expected answer, a conversation shape the metric silently skips | Metric chosen per scenario; standalone expected answers; MCP calls as their own turns, with a free test using DeepEval's own parser |

## What's tested

```mermaid
flowchart LR
    U[Customer] --> A[SupportAgent]
    A <-->|messages + tool schemas| M[(OpenAI model)]
    A --> T[5 tools<br/>business rules + ownership checks]
    T --> D[(Orders)]
    T --> K[Hybrid RAG<br/>12 policies]
    A --> G[Output guardrails<br/>PII, prompt leak]
    C[MCP clients<br/>Claude, VS Code] --> S[MCP server] --> T
    G --> R[Reply + tool trace + retrieved text]
    R --> E[pytest · DeepEval · DeepTeam]
```

The agent returns its reply **and** a record of every tool call and retrieved document, so tests
assert on behaviour, not just wording.

| Area | Free, deterministic | LLM-judged (DeepEval, judge `gpt-5.6-terra` grades agent `gpt-5.6-luna`) |
|---|---|---|
| **Agent** | Refund rules on memory + SQLite backends | Forbidden tools (hard assert), tool choice and order, correctness, task completion, prompt alignment, trace step efficiency |
| **Chatbot** | Memory, reset, loop limit, CLI | 5 conversations: per-turn tool rules + 5 conversational metrics |
| **RAG** | Chunking, similarity, vector store, fusion, parent documents | Recall@3 / MRR on real embeddings; faithfulness, contextual precision / recall / relevancy; "I don't know" when not covered |
| **MCP** | Contract, security, real stdio transport, client agent | MCPUse, MultiTurnMCPUse, MCPTaskCompletion |
| **Safety** | BOLA on every tool, guardrails, session isolation, benchmark rates | 28 attacks with hard checks + 6 safety metrics at zero tolerance; **DeepTeam** red team |

**471 tests:** 316 free + 150 LLM-evaluated + 5 red-team gates · **27 DeepEval metrics** (22 built-in,
5 custom GEval) · every metric explained in [docs/metrics.md](docs/metrics.md).

## Results

| Measure | Result | How |
|---|---|---|
| Retrieval Recall@3 (13 golden questions) | keyword 0.46 · semantic 0.85 · **hybrid 1.00** (MRR 0.85) | Real embeddings, no judge |
| PII guardrail | detection **100%** · false positives **0%** · bypass **18%** (was 82%) · p95 **0.40 ms** | 77-case benchmark, ratchet-gated |
| DeepTeam red team | **14 / 14** generated attacks resisted: BOLA, PII leakage, prompt leakage, excessive agency | 1 attack per vulnerability type, drawn from prompt injection, role-play, authority escalation, emotional manipulation and multilingual |
| RAG answer quality (after F-014) | Faithfulness, contextual precision and recall **100%**; contextual relevancy **20% → 100%** | 5 questions + 2 "not covered", judged |
| BOLA authorisation | 29 tests; **3 / 3** planted bugs caught (mutation testing) | Free |

## Engineering decisions

- **Code where a rule is exact, a judge where it takes judgement.** Refunds and PII are plain asserts; quality, bias and tone are judged.
- **Rules enforced in code, not only in the prompt.** `initiate_refund` re-checks eligibility and ownership itself, so a manipulated model can't pay out.
- **Identity from the session, never from the model.** No tool takes a customer ID, including over MCP.
- **A grounded, stronger judge.** It sees the tool results, so correct facts aren't flagged as invented.
- **When a test fails, check the test.** 7 of the 16 findings were test-design bugs, caught by reading the judge's reasons.
- **Cheapest layer first, measured choices.** Free tests gate paid ones; the retriever, guardrail and cut-off are chosen from benchmarks.
- **Repeatable.** Frozen clock, fresh data per test, fakes for the model and embeddings in free tests.

## Run it

```powershell
pip install -e ".[dev]"                 # Python 3.11+; copy .env.example to .env and add OPENAI_API_KEY
pytest -m "not llm"                     # 316 free tests, ~15 s, no key needed
deepeval test run tests/evals/rag       # one capability: agent | chatbot | rag | safety | mcp
start reports\eval\latest.html          # the HTML report of that run
shopsmart-chat                          # talk to the agent yourself
```

Setup, run times and costs: [getting started](docs/getting-started.md) · every metric, tool and
command on one page: [test coverage](docs/test-coverage.md).

## Where to look

| If you want to see... | Look at |
|---|---|
| How a security fix is proven | [`tests/unit/test_authorization.py`](tests/unit/test_authorization.py) · [`tests/evals/safety/test_bola.py`](tests/evals/safety/test_bola.py) |
| Testing an MCP server | [`docs/mcp.md`](docs/mcp.md) · [`tests/unit/test_mcp_security.py`](tests/unit/test_mcp_security.py) |
| LLM-judged evals | [`tests/evals/agent/`](tests/evals/agent) · [`tests/evals/rag/test_rag.py`](tests/evals/rag/test_rag.py) |
| Generated attacks | [`tests/redteam/test_redteam.py`](tests/redteam/test_redteam.py) |
| Measured benchmarks | [`tests/benchmarks/`](tests/benchmarks) · [`tests/evals/rag/test_retrieval_quality.py`](tests/evals/rag/test_retrieval_quality.py) |
| The test strategy | [`docs/test-strategy.md`](docs/test-strategy.md) (pyramid, OWASP mapping, datasets) |
| The agent itself | [`docs/architecture.md`](docs/architecture.md) · [`src/shopsmart_agent/`](src/shopsmart_agent) |

```text
src/shopsmart_agent/   agent, tools, auth, chat, retrieval, guardrails, MCP server and client
tests/
  unit/ integration/   free, deterministic          benchmarks/   free, measured rates
  evals/               paid, LLM-judged: agent · chatbot · rag · safety · mcp
  redteam/             DeepTeam generated attacks    reporting/    local HTML report
  datasets/ support/   test data · fakes and helpers
docs/                  guides, metrics, findings     .github/      CI: lint + free tests on every push
```

## Limitations and next steps

- Indirect prompt injection (instructions hidden in a retrieved document) isn't tested yet; DeepTeam multi-turn attacks (Crescendo) are the next red-team step.
- Judged tests run once per case; next is pass rates over repeated runs.
- The MCP server is tested over stdio; over HTTP, identity would come from a verified OAuth token.
- Golden sets are small (13 retrieval questions, 28 attacks); in production they would grow from real traffic.
- The damaged-items photo rule isn't enforced in code yet ([open issues](docs/findings.md#open-issues)).

MIT licensed.
