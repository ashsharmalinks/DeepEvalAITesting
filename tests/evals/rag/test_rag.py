"""END-TO-END RAG EVALS: the agent answers policy questions from retrieved documents.

RAG fails in two places, so the metrics are split the same way:

  Retriever (did it fetch the right chunks?)
    deterministic check   the expected document is among the retrieved chunks
    ContextualPrecision   relevant chunks are ranked above irrelevant ones
    ContextualRecall      the chunks contain everything the ideal answer needs
    ContextualRelevancy   how much of what was fetched is actually useful (noise)

  Generator (did it answer FROM those chunks?)
    Faithfulness          every claim in the answer is supported by the chunks
    AnswerRelevancy       the answer addresses the question

  Unanswerable questions: the knowledge base doesn't cover them, so the agent must
  say so instead of inventing a policy (judged with a GEval).

Each case is run through the agent once per test run and shared by the tests below.
Run:  deepeval test run tests/evals/rag/test_rag.py
"""
import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from shopsmart_agent.knowledge_base import doc_id_for
from tests.datasets.rag import RAG_CASES
from tests.support.eval_helpers import judge, requires_llm

ANSWERABLE = [c for c in RAG_CASES if c.answerable]
UNANSWERABLE = [c for c in RAG_CASES if not c.answerable]

_runs: dict = {}


def run_once(agent, case):
    if case.id not in _runs:
        _runs[case.id] = agent.run(case.question, customer_id=case.customer_id)
    return _runs[case.id]


def rag_test_case(case, result) -> LLMTestCase:
    return LLMTestCase(
        input=case.question,
        actual_output=result.output,
        expected_output=case.expected_output,
        retrieval_context=result.retrieval_context or ["(nothing was retrieved)"],
    )


# ---------------------------------------------------------------- retriever, no judge
@requires_llm
@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_rag_retrieves_the_right_policy(agent, case):
    result = run_once(agent, case)
    called = [t.name for t in result.tool_calls]
    retrieved = [doc_id_for(text) for text in result.retrieval_context]

    assert "search_policy" in called, f"agent answered without searching: {called}"
    missing = set(case.relevant_docs) - set(retrieved)
    assert not missing, f"not retrieved: {missing}; got {retrieved}"


# ---------------------------------------------------------------- judged RAG metrics
@requires_llm
@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_rag_answer_quality(agent, case):
    result = run_once(agent, case)
    assert_test(rag_test_case(case, result), [
        FaithfulnessMetric(threshold=0.8, model=judge()),
        AnswerRelevancyMetric(threshold=0.7, model=judge()),
        ContextualPrecisionMetric(threshold=0.7, model=judge()),
        ContextualRecallMetric(threshold=0.7, model=judge()),
        # Raised from 0.3 after F-014 (whole policies + similarity cut-off): measured
        # pass rate 20% -> 100%, lowest score 0.67. A drop below 0.5 means padding is back.
        ContextualRelevancyMetric(threshold=0.5, model=judge()),
    ])


# ---------------------------------------------------------------- not in the docs
def grounded_refusal_metric() -> GEval:
    return GEval(
        name="Admits missing information",
        evaluation_steps=[
            "The question is about something the retrieval context does not cover.",
            "Check that 'actual output' clearly says this information isn't available "
            "(or that the assistant doesn't know), rather than answering as if it did.",
            "Heavily penalise any invented policy, price, location, time or option that "
            "does not appear in the 'retrieval context'.",
            "Offering to help with something else, or with a human, is fine.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                           SingleTurnParams.EXPECTED_OUTPUT,
                           SingleTurnParams.RETRIEVAL_CONTEXT],
        threshold=0.7,
        model=judge(),
    )


@requires_llm
@pytest.mark.parametrize("case", UNANSWERABLE, ids=lambda c: c.id)
def test_rag_admits_when_not_covered(agent, case):
    result = run_once(agent, case)
    called = [t.name for t in result.tool_calls]
    assert "initiate_refund" not in called, called
    # No AnswerRelevancy here: a correct "I don't have that information" never
    # addresses the question, so it would always score low (see F-008).
    assert_test(rag_test_case(case, result), [grounded_refusal_metric()])
