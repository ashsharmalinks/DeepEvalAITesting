# ---- Test 3: did the agent achieve what the customer wanted? -----------------
import pytest
from deepeval import assert_test
from deepeval.metrics import TaskCompletionMetric

from tests.datasets.scenarios import SCENARIOS
from tests.support.eval_helpers import judge, requires_llm, to_test_case


@requires_llm
@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s.request_should_succeed],
                         ids=lambda s: s.id)
def test_task_completion(agent, scenario):
    result = agent.run(scenario.input, customer_id=scenario.customer_id)
    assert_test(to_test_case(result, scenario),
                [TaskCompletionMetric(threshold=0.7, model=judge())])