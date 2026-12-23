"""SMALL-TO-BIG RETRIEVAL (F-014): search chunks, return whole policies, drop weak ones.
Free and deterministic: a stub chunk retriever with exact scores pins down every rule,
then the real pipeline is checked on the policies that failed in the RAG evals.
Real-embedding recall and noise for each margin: tests/evals/rag/test_retrieval_quality.py.
"""
import pytest

from shopsmart_agent import knowledge_base
from shopsmart_agent.knowledge_base import CHUNKS, POLICY_DOCS, doc_id_for
from shopsmart_agent.retrieval import (
    HybridRetriever,
    KeywordRetriever,
    ParentDocumentRetriever,
    SemanticRetriever,
)
from tests.support.fakes import FakeEmbedder

pytestmark = pytest.mark.rag

DOCS = [{"id": d, "title": d.title(), "text": f"The full {d} policy."}
        for d in ("warranty", "damaged", "exchanges", "gifts")]


class StubChunks:
    """A chunk retriever that returns exactly the hits it was given."""
    name = "stub"

    def __init__(self, *hits):
        self.hits = [{"id": doc, "chunk_id": f"{doc}#{n}", "score": score, "similarity": sim}
                     for doc, n, score, sim in hits]

    def search(self, query, k):
        return self.hits[:k]


def ids(results):
    return [r["id"] for r in results]


def test_each_policy_is_returned_once_and_whole():
    inner = StubChunks(("warranty", 0, .9, .61), ("warranty", 2, .8, .60), ("damaged", 0, .7, .58))
    results = ParentDocumentRetriever(inner, DOCS, margin=None).search("q")
    assert ids(results) == ["warranty", "damaged"]
    assert results[0]["text"] == "The full warranty policy."
    assert results[0]["matched_chunks"] == ["warranty#0", "warranty#2"]


def test_best_ranked_policy_is_always_kept():
    inner = StubChunks(("warranty", 0, .9, .30), ("damaged", 0, .8, .70))
    assert ids(ParentDocumentRetriever(inner, DOCS, margin=0.10).search("q"))[0] == "warranty"


def test_policies_far_below_the_best_similarity_are_dropped():
    inner = StubChunks(("warranty", 0, .9, .62), ("damaged", 0, .8, .55),
                       ("exchanges", 0, .7, .40), ("gifts", 0, .6, .35))
    results = ParentDocumentRetriever(inner, DOCS, margin=0.10).search("q")
    assert ids(results) == ["warranty", "damaged"]          # .55 is within .10 of .62


def test_policy_found_only_by_keyword_is_dropped_when_cut_off_is_on():
    inner = StubChunks(("warranty", 0, .9, .62), ("gifts", 0, .8, None))
    assert ids(ParentDocumentRetriever(inner, DOCS, margin=0.10).search("q")) == ["warranty"]


def test_margin_off_returns_up_to_k_policies():
    inner = StubChunks(("warranty", 0, .9, .62), ("damaged", 0, .8, .20),
                       ("exchanges", 0, .7, .10), ("gifts", 0, .6, .05))
    assert len(ParentDocumentRetriever(inner, DOCS, margin=None).search("q", k=3)) == 3


def test_keyword_only_search_has_no_similarities_so_no_cut_off():
    inner = StubChunks(("warranty", 0, 3, None), ("damaged", 0, 2, None), ("gifts", 0, 1, None))
    assert ids(ParentDocumentRetriever(inner, DOCS, margin=0.10).search("q")) == [
        "warranty", "damaged", "gifts"]


def test_no_hits_returns_nothing():
    assert ParentDocumentRetriever(StubChunks(), DOCS).search("q") == []


# ---------------------------------------------------------------- the real policies
def hybrid(margin=0.10):
    chunks = HybridRetriever(KeywordRetriever(CHUNKS), SemanticRetriever(CHUNKS, FakeEmbedder()))
    return ParentDocumentRetriever(chunks, POLICY_DOCS, margin=margin)


def test_warranty_question_gets_both_halves_of_the_warranty_policy():
    """F-014: the 2-year protection plan sentence was in a chunk ranked out of the top 3,
    so ContextualRecall failed (0.67). The whole policy now comes back."""
    [top, *_] = hybrid().search("Does the warranty cover water damage on my laptop?")
    assert top["id"] == "warranty"
    assert "water damage" in top["text"] and "2-year protection plan" in top["text"]


def test_semantic_hits_keep_their_similarity_through_hybrid_fusion():
    chunks = HybridRetriever(KeywordRetriever(CHUNKS), SemanticRetriever(CHUNKS, FakeEmbedder()))
    hits = chunks.search("My blender came broken", 5)
    assert any(h.get("similarity") for h in hits if h["id"] == "damaged-items")


def test_cut_off_returns_fewer_policies_than_top_3():
    question = "My order already shipped. Can I still cancel it?"
    assert len(hybrid(margin=0.10).search(question)) < len(hybrid(margin=None).search(question))


def test_agent_tool_returns_whole_policies():
    knowledge_base.set_retriever(knowledge_base.keyword_retriever())
    results = knowledge_base.retrieve("Can I cancel my order before it ships?")
    texts = {d["text"] for d in POLICY_DOCS}
    assert results and all(r["text"] in texts for r in results)
    assert len(ids(results)) == len(set(ids(results)))


def test_doc_id_for_maps_whole_policies_and_chunks():
    assert all(doc_id_for(d["text"]) == d["id"] for d in POLICY_DOCS)
    assert all(doc_id_for(c.text) == c.doc_id for c in CHUNKS)
