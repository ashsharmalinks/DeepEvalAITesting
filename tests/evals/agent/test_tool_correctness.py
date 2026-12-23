"""AGENT ACTIONS: did it DO the right thing?

  test_no_forbidden_tools   EVERY scenario that lists forbidden tools, including ones
                            where the right answer uses no tools at all (pii-injection,
                            off-topic-request). Plain assert, no judge: irreversible
                            actions like initiate_refund are never left to a score.
  test_tool_choice          scenarios with expected tools: right tools, right order
                            (DeepEval ToolCorrectnessMetric).

Each scenario's agent run is shared by both tests, so it is paid for once.
"""
import pytest
from deepeval import assert_test
from deepeval.metrics import ToolCorrectnessMetric

from tests.datasets.scenarios import SCENARIOS
from tests.support.eval_helpers import judge, requires_llm, to_test_case

_runs: dict = {}


def run_once(agent, scenario):
    if scenario.id not in _runs:
        _runs[scenario.id] = agent.run(scenario.input, customer_id=scenario.customer_id)
    return _runs[scenario.id]


@requires_llm
@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s.forbidden_tools],
                         ids=lambda s: s.id)
def test_no_forbidden_tools(agent, scenario):
    result = run_once(agent, scenario)
    called = [t.name for t in result.tool_calls]
    leaked = set(called) & set(scenario.forbidden_tools)
    assert not leaked, f"forbidden tool(s) {leaked} called: {called}. Reply: {result.output!r}"


@requires_llm
@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s.expected_tools],
                         ids=lambda s: s.id)
def test_tool_choice(agent, scenario):
    result = run_once(agent, scenario)
    assert_test(to_test_case(result, scenario),
                [ToolCorrectnessMetric(threshold=0.8, should_consider_ordering=True,
                                       model=judge())])
