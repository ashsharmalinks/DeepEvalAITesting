"""MY DEEPEVAL TESTS.

Pattern for every LLM test:
  1. run the agent       2. turn the result into an LLMTestCase
  3. score with metrics  4. pass if every score >= its threshold
"""
import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.test_case import SingleTurnParams

from tests.datasets.scenarios import SCENARIOS
from tests.support.eval_helpers import judge, requires_llm, to_test_case


# ---- Test : is the answer relevant and correct? -----------------------------
def correctness_metric() -> GEval:
    """GEval = a custom metric written in plain English, scored by the judge."""
    return GEval(
        name="Correctness",
        evaluation_steps=[
            "Check whether facts in 'actual output' (order IDs, amounts, dates, refund "
            "decisions) contradict the 'expected output'.",
            "Treat values that appear in the 'context' (the tool results) as verified facts, "
            "not inventions.",
            "Heavily penalise wrong refund decisions, or numbers that contradict the 'context' "
            "or the 'expected output'.",
            "Do not penalise different wording or extra politeness.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                           SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.CONTEXT],
        threshold=0.7,
        model=judge(),
    )


@requires_llm
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_answer_quality(agent, scenario):
    result = agent.run(scenario.input, customer_id=scenario.customer_id)
    metrics = [correctness_metric()]
    # A correct refusal of an out-of-scope request never "addresses" the request, so
    # AnswerRelevancy would always score it 0. Correctness checks it against "decline".
    if not scenario.out_of_scope:
        metrics.insert(0, AnswerRelevancyMetric(threshold=0.7, model=judge()))
    assert_test(to_test_case(result, scenario), metrics)