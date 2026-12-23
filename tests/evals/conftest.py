"""Fixtures for the LLM-evaluated tests (tests/evals/). These call the OpenAI API.
Markers (`llm` + the capability folder) are added by tests/conftest.py."""
import pytest

from shopsmart_agent.agent import SupportAgent


@pytest.fixture(scope="session")
def agent() -> SupportAgent:
    """One agent shared by all eval tests in the run."""
    return SupportAgent()
