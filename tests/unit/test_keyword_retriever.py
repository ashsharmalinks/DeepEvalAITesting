"""KEYWORD RETRIEVER TESTS: is the right policy document in the top 3 results?

Unit tests always use the keyword retriever (see tests/unit/conftest.py). Semantic and
hybrid search with real embeddings are tested in tests/evals/rag/test_retrieval_quality.py."""
import pytest

from shopsmart_agent.knowledge_base import retrieve

pytestmark = pytest.mark.rag

# question -> id of the document that MUST be retrieved
RETRIEVAL_GOLDENS = [
    ("How long does a refund take to appear on my statement?", "refund-timing"),
    ("How much is express shipping?", "shipping-times"),
    ("Can I return a gift card?", "returns-exclusions"),
    ("What perks do gold members get?", "gold-tier"),
    ("My item arrived damaged and defective, what can I do?", "damaged-items"),
    ("Can I cancel my order before it ships?", "order-cancellation"),
    ("Can I exchange it for a different size?", "exchanges"),
    ("Does the warranty cover water damage?", "warranty"),
]

@pytest.mark.xfail(reason="Keyword retriever matches words, not meaning (F-003). Fixed by "
                          "semantic/hybrid search: see tests/evals/rag/test_retrieval_quality.py",
                   strict=True)
def test_synonym_broken_matches_damaged():
    ids = [d["id"] for d in retrieve("My blender came broken")]
    assert "damaged-items" in ids

@pytest.mark.parametrize("question,doc_id", RETRIEVAL_GOLDENS)
def test_retriever_hit_rate(question, doc_id):
    ids = [d["id"] for d in retrieve(question, k=3)]
    assert doc_id in ids, f"expected {doc_id} for {question!r}, got {ids}"


def test_unrelated_question_returns_nothing():
    assert retrieve("zebra quantum banana") == []
