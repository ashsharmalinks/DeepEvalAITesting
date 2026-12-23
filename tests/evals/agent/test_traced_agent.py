"""TRACE-BASED EVALS: metrics read the agent's full trace, not just its final answer.

How it works:
  - agent/agent.py, tools.py and knowledge_base.py are decorated with @observe,
    so every run records a tree of spans: agent -> llm calls -> tools -> retriever.
  - `deepeval test run` keeps that trace live for each test.
  - assert_test(golden=..., metrics=...) evaluates the trace. TaskCompletion and
    StepEfficiency receive the whole span tree, so the judge sees every step the agent took.

Run with:  deepeval test run tests/test_traced_agent.py
"""
import pytest
from deepeval import assert_test
from deepeval.dataset import Golden
from deepeval.metrics import StepEfficiencyMetric, TaskCompletionMetric, ToolCorrectnessMetric
from deepeval.test_case import ToolCall

from tests.datasets.scenarios import SCENARIOS
from tests.support.eval_helpers import judge, requires_deepeval_runner, requires_llm


def to_golden(scenario) -> Golden:
    """A Golden is DeepEval's 'expected' record: input + what a good run looks like."""
    return Golden(
        input=scenario.input,
        expected_output=scenario.expected_output,
        expected_tools=[ToolCall(name=n) for n in scenario.expected_tools],
        name=scenario.id,
    )


@requires_llm
@requires_deepeval_runner
@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s.request_should_succeed],
                         ids=lambda s: s.id)
def test_traced_task_completion(agent, scenario):
    agent.run(scenario.input, customer_id=scenario.customer_id)  # @observe records the trace
    assert_test(golden=to_golden(scenario), metrics=[
        TaskCompletionMetric(threshold=0.7, model=judge()),
        ToolCorrectnessMetric(threshold=0.8, should_consider_ordering=True, model=judge()),
    ])


@requires_llm
@requires_deepeval_runner
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_traced_step_efficiency(agent, scenario):
    """No wasted steps: no repeated or unnecessary tool calls, no loops.

    Runs on EVERY scenario, refusals included: a correct refusal should also be reached
    efficiently. Score 1.0 = every step was needed; lower = more unnecessary steps.
    """
    agent.run(scenario.input, customer_id=scenario.customer_id)  # @observe records the trace
    assert_test(golden=to_golden(scenario), metrics=[
        StepEfficiencyMetric(threshold=0.7, model=judge()),
    ])

