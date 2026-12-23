"""Fixtures for the free unit tests."""
import pytest

from shopsmart_agent import knowledge_base


@pytest.fixture(autouse=True)
def keyword_retrieval():
    """Unit tests must never call the embeddings API, so they use the keyword
    retriever whatever RETRIEVER says in .env. Restored afterwards."""
    knowledge_base.set_retriever(knowledge_base.keyword_retriever())
    yield
    knowledge_base.set_retriever(None)
