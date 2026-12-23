"""Shared by every test: fresh data per test, and automatic markers.

Markers are added from the folder a test lives in, so nobody has to remember them:

  layer       unit | integration | benchmark | llm (tests/evals/) | redteam + llm (tests/redteam/)
  capability  agent | chatbot | rag | safety | mcp (tests/evals/<capability>/), plus any
              `pytestmark` a free test module sets itself (e.g. the guardrail tests
              are `safety`, so `pytest -m safety` runs the free AND the judged safety tests)

Examples:
  pytest -m "not llm"            free tests only (no API key, ~1 second)
  pytest -m "safety and not llm" free safety tests
  deepeval test run tests/evals/rag
"""
import os
from pathlib import Path

import pytest

from shopsmart_agent import tools
from shopsmart_agent.repository import DictOrderRepository
from tests.reporting import collector
from tests.reporting.html_report import RESULTS_DIR

# Every `deepeval test run` is archived here (JSON), which feeds the local HTML report
# (reports/eval/latest.html) and its run-to-run history. Set it in .env to move it.
os.environ.setdefault("DEEPEVAL_RESULTS_FOLDER", str(RESULTS_DIR))

TESTS_DIR = Path(__file__).parent
LAYERS = {"unit": ["unit"], "integration": ["integration"], "benchmarks": ["benchmark"],
          "evals": ["llm"], "redteam": ["redteam", "llm", "safety"]}
CAPABILITIES = {"agent", "chatbot", "rag", "safety", "mcp"}


def pytest_collection_modifyitems(config, items):
    for item in items:
        parts = Path(item.fspath).relative_to(TESTS_DIR).parts
        for marker in LAYERS.get(parts[0], []):
            item.add_marker(getattr(pytest.mark, marker))
        if parts[0] == "evals" and len(parts) > 2 and parts[1] in CAPABILITIES:
            item.add_marker(getattr(pytest.mark, parts[1]))


@pytest.fixture(autouse=True)
def fresh_data():
    """Runs before every test: the tools get a clean in-memory data set,
    so a refund in one test can't leak into the next."""
    tools.set_repository(DictOrderRepository())


# ---------------------------------------------------------------- local HTML report
def pytest_sessionstart(session):
    collector.start()


def pytest_runtest_logreport(report):
    collector.record(report)


def pytest_sessionfinish(session, exitstatus):
    collector.finish()
