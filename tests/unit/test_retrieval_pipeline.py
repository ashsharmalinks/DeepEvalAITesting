"""RAG PIPELINE TESTS: chunking, similarity, vector store, and the three retrievers.

Free and deterministic: FakeEmbedder (tests/support/fakes.py) replaces the embeddings API.
Synonyms share a direction in it ("broken" = "damaged"), the one property of real
embeddings this logic depends on. The QUALITY of real embeddings is measured in
tests/evals/rag/test_retrieval_quality.py.
"""
import math

import pytest

from shopsmart_agent.knowledge_base import CHUNKS, POLICY_DOCS, doc_id_for
from shopsmart_agent.retrieval import (
    Chunk,
    HybridRetriever,
    InMemoryVectorStore,
    KeywordRetriever,
    SemanticRetriever,
    build_chunks,
    chunk_text,
    cosine,
    make_retriever,
)
from tests.support.fakes import FakeEmbedder

pytestmark = pytest.mark.rag

DOCS = [
    {"id": "damaged", "title": "Damaged items", "text": "Damaged or defective items get a refund."},
    {"id": "timing", "title": "Refund time", "text": "A refund takes 5-7 days."},
    {"id": "gifts", "title": "Gift cards", "text": "Gift cards are non-returnable."},
]


@pytest.fixture
def chunks():
    return build_chunks(DOCS)


# ---------------------------------------------------------------- chunking
def test_short_text_is_one_chunk():
    assert chunk_text("One sentence. Two sentences.") == ["One sentence. Two sentences."]


def test_long_text_splits_on_sentences_within_the_word_limit():
    text = " ".join(f"Sentence number {i} has six words." for i in range(10))
    chunks = chunk_text(text, max_words=20, overlap_sentences=0)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 20 for c in chunks)
    assert all(c.endswith(".") for c in chunks)          # never cut mid-sentence


def test_consecutive_chunks_overlap_by_one_sentence():
    text = " ".join(f"Sentence number {i} has six words." for i in range(10))
    first, second = chunk_text(text, max_words=20, overlap_sentences=1)[:2]
    last_sentence_of_first = first.split(". ")[-1]
    assert second.startswith(last_sentence_of_first.rstrip("."))


def test_no_text_is_lost_when_chunking():
    text = " ".join(f"Fact {i} is here." for i in range(30))
    joined = " ".join(chunk_text(text, max_words=12, overlap_sentences=0))
    assert joined == text


def test_every_policy_chunk_respects_the_size_limit_and_maps_back_to_its_document():
    assert {c.doc_id for c in CHUNKS} == {d["id"] for d in POLICY_DOCS}
    assert all(len(c.text.split()) <= 60 for c in CHUNKS)
    assert all(doc_id_for(c.text) == c.doc_id for c in CHUNKS)
    assert sum(c.doc_id == "warranty" for c in CHUNKS) > 1   # the long doc was split


# ---------------------------------------------------------------- similarity + store
def test_cosine_similarity():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([1, 1], [1, 0]) == pytest.approx(1 / math.sqrt(2))
    assert cosine([0, 0], [1, 0]) == 0.0                    # no crash on an empty vector


def test_vector_store_returns_nearest_first():
    store = InMemoryVectorStore()
    a, b = Chunk("a#0", "a", "A", "a"), Chunk("b#0", "b", "B", "b")
    store.add([a, b], [[1.0, 0.0], [0.0, 1.0]])
    hits = store.search([0.9, 0.1], k=2)
    assert [c.doc_id for _, c in hits] == ["a", "b"]
    assert len(store) == 2


# ---------------------------------------------------------------- retrievers
def test_keyword_retriever_misses_synonyms(chunks):
    """The known keyword limitation (F-003), shown on a tiny example."""
    assert KeywordRetriever(chunks).search("my blender came broken") == []


def test_semantic_retriever_finds_synonyms(chunks):
    results = SemanticRetriever(chunks, FakeEmbedder()).search("my blender came broken")
    assert results[0]["id"] == "damaged"


def test_semantic_retriever_drops_weak_matches(chunks):
    """An unrelated question must return nothing, not the 'least unrelated' docs."""
    assert SemanticRetriever(chunks, FakeEmbedder()).search("zebra quantum banana") == []


def test_semantic_index_is_built_once(chunks):
    embedder = FakeEmbedder()
    retriever = SemanticRetriever(chunks, embedder)
    retriever.search("refund")
    retriever.search("gift card")
    assert embedder.calls == 3  # 1 call for all chunks + 1 per question, not per chunk


def test_results_are_chunks_and_respect_k():
    many = build_chunks([{"id": "w", "title": "Warranty",
                          "text": " ".join(["The warranty covers a fault."] * 30)},
                         *DOCS], max_words=10)
    results = SemanticRetriever(many, FakeEmbedder()).search("warranty repair", k=2)
    assert len(results) == 2
    assert len({r["chunk_id"] for r in results}) == 2  # two different chunks, same policy OK


def test_second_chunk_of_a_long_policy_is_retrieved():
    """F-012: the protection-plan half of the warranty policy was dropped because only
    the best chunk per document was kept. Both halves must be available to the agent."""
    results = KeywordRetriever(CHUNKS).search("Does the warranty cover water damage, "
                                              "or can a protection plan cover spills?")
    assert {"warranty#0", "warranty#1"} <= {r["chunk_id"] for r in results}


def test_hybrid_keeps_the_chunk_each_retriever_found(chunks):
    """Fusion is per chunk, so a chunk found only by semantic search keeps its own text."""
    hybrid = HybridRetriever(KeywordRetriever(chunks), SemanticRetriever(chunks, FakeEmbedder()))
    for hit in hybrid.search("gift card arrived broken", k=3):
        assert hit["text"] in {c.text for c in chunks if c.chunk_id == hit["chunk_id"]}


def test_hybrid_combines_both_retrievers(chunks):
    """Keyword finds the exact phrase, semantic finds the synonym: hybrid finds both."""
    hybrid = HybridRetriever(KeywordRetriever(chunks), SemanticRetriever(chunks, FakeEmbedder()))
    ids = [r["id"] for r in hybrid.search("gift card arrived broken", k=3)]
    assert {"gifts", "damaged"} <= set(ids)


def test_hybrid_ranks_documents_found_by_both_first(chunks):
    hybrid = HybridRetriever(KeywordRetriever(chunks), SemanticRetriever(chunks, FakeEmbedder()))
    assert hybrid.search("how many days until my refund shows up", k=3)[0]["id"] == "timing"


def test_make_retriever_by_name(chunks):
    assert isinstance(make_retriever("keyword", chunks), KeywordRetriever)
    assert isinstance(make_retriever("semantic", chunks, FakeEmbedder()), SemanticRetriever)
    assert isinstance(make_retriever("hybrid", chunks, FakeEmbedder()), HybridRetriever)
    with pytest.raises(ValueError):          # rejected before any API client is created
        make_retriever("magic", chunks)
