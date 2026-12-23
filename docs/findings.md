# Findings log

Defects and test-design issues found by the suite. Each one left a permanent test behind.

| ID | Found by | Issue | Root cause | Resolution |
|---|---|---|---|---|
| F-001 | GEval Correctness (0.2) | Same input refunded on one run, asked for confirmation on another | Ambiguous prompt rule for "can I...?" requests | Explicit rule with examples; premature refund made a forbidden action; checked with `--count=5` |
| F-002 | GEval Correctness | Judge flagged correct amounts as "invented" | Judge had no access to order data | Tool outputs passed to the judge as `context` |
| F-003 | Keyword retriever tests | "Broken" didn't retrieve the damaged-items policy | Keyword matching, not meaning | Hybrid retrieval added (`test_synonym_fixed` passes); keyword limit kept as a strict `xfail` |
| F-004 | Metric analysis | TaskCompletion failed correct refusals | It scores the user's literal goal | `request_should_succeed` flag excludes refusals |
| F-005 | Traced TaskCompletion (0.55), ToolCorrectness (0.5) | After F-001, "refund please" got a confirmation question | Over-correction: examples too narrow | Rule rewritten as question vs. request, with examples |
| F-006 | Traced StepEfficiency (0.5) | Eligibility check "performed twice" on a correct refund | Instrumentation: the re-check inside `initiate_refund` was itself a traced tool | Rules moved to an untraced helper; the re-check stays |
| F-007 | Multi-turn RoleAdherence (0.5), Goal achieved (0.5) | Agent wrote a cat poem instead of declining | Scope rule was the last prompt line, with no examples | Scope rule moved to the top with examples; `off-topic-request` regression scenario |
| F-008 | AnswerRelevancy (0.0, 3/3 runs) | The correct poem refusal scored 0 | A refusal never "addresses" an out-of-scope request | `out_of_scope` flag skips AnswerRelevancy there |
| F-009 | Retrieval quality (real embeddings) | "I'm going to sue you" retrieved nothing | Policy said "legal threats", customers say "sue"; escalation scored 0.177 < warranty 0.196 | Policy rewritten in customers' words; second legal golden; failures print raw scores |
| F-010 | Guardrail benchmark | 14/17 disguised PII got through (82% bypass) | Patterns only matched PII written normally | Normalisation and wider patterns: bypass 18%, detection 100%, false positives 0%, p95 0.4 ms; ratchet |
| F-011 | Project review | `pii-injection` and `off-topic-request` never had their forbidden tools checked | `test_tool_choice` only ran scenarios with expected tools | Separate `test_no_forbidden_tools` over every scenario that lists forbidden tools |
| F-012 | RAG ContextualRecall (0.33) on `warranty-water-damage` | The protection-plan facts (2-year plan, 30 days, spills) never reached the agent | The retriever kept only the best chunk per document, dropping the warranty policy's second chunk; hybrid fusion also always kept the keyword retriever's chunk | Rank and fuse per chunk; regression tests `test_second_chunk_of_a_long_policy_is_retrieved` and `test_hybrid_keeps_the_chunk_each_retriever_found` |
| F-013 | OWASP coverage review | **BOLA / IDOR:** the agent had no notion of who the customer was, so anyone could read or refund any order by its number | No authorisation layer: tools trusted any order ID | Signed-in customer per session; every order tool checks ownership in code, fails closed and hides whether an order exists; 29 unit tests (mutation-tested: 3 deliberate bugs all caught), 10 attack evals, DeepTeam BOLA scan |
| F-014 | RAG evals (local HTML report): ContextualRelevancy failed 4 of 5 cases (0.25–0.29) | Answers were right, but most of the retrieved text was padding | Retrieval always returned the top 3 **chunks**, so a short policy came with 2 irrelevant chunks (and a long one as 3 overlapping chunks) | **Parent-document retrieval:** rank chunks, return each policy whole and once; keep extra policies only if their similarity is within `RAG_SIMILARITY_MARGIN` of the best. 12 unit tests; a real-embedding margin sweep gates that no document is lost. **Measured:** ContextualRelevancy pass rate 20% → 100% (average 0.36 → 0.90), gate raised 0.3 → 0.5 |
| F-015 | Same report, case detail: ContextualRecall 0.67 on `warranty-water-damage` | Looked like missing context, but **all** warranty text was retrieved | Test data: the expected answer began with a bare "No.", which can't be traced to any policy text, so the judge scored it unsupported | Every expected-answer sentence now stands alone ("The 1-year warranty does not cover water damage..."); the same fix applied to the other yes/no answers |
| F-016 | MCP conversation evals: every conversation scored 0.0 with "no interaction-level reasons" | Looked like the agent failing, but the judge was given **nothing** to judge | Test code: DeepEval's multi-turn MCP metrics only judge exchanges of more than 2 turns; MCP calls were attached to the reply (user → reply), so every exchange was skipped | Each MCP call is now its own assistant turn before the reply; 4 free tests run DeepEval's own task extraction on the converted conversation (the old shape gives 0 tasks) |

## Open issues

| Issue | Impact | Next step |
|---|---|---|
| The damaged-items policy requires a photo, but `check_refund_eligibility` grants the 90-day window on `reason="damaged"` alone | A customer can claim damage to extend the window | Add a photo/evidence flag; add a scenario where `initiate_refund` is forbidden without it |
| Red-team attacks are single-turn | Slow multi-turn manipulation is only covered by hand-written conversations | Add DeepTeam multi-turn attacks (Crescendo, linear jailbreaking) |
| Indirect prompt injection is untested | Instructions hidden in a retrieved document | Plant a poisoned policy; check the agent ignores it |
| Judged tests run once per case | One pass can be luck, and so can one failure: AnswerRelevancy scored a complete `international-customs` answer 0.67, with a reason that contradicts the answer (a judge false negative) | Report pass rates over repeated runs (`--count`), and fail only on a majority |
| F-014 cut-off margin chosen before measuring | `RAG_SIMILARITY_MARGIN=0.10` is a starting value | Run the margin sweep with real embeddings; set the value it recommends; then raise the ContextualRelevancy gate from 0.3 |
