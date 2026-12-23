"""RETRIEVAL QUALITY with REAL embeddings: is the right document found?

No LLM judge: this is pure information-retrieval measurement, so it's cheap (a few
embedding calls, well under a cent) and deterministic for a given embedding model.

  test_production_retriever_hit   per question: the production pipeline (hybrid chunks ->
                                  whole policies -> similarity cut-off) finds the doc.
  test_retriever_comparison       keyword vs semantic vs hybrid on the same goldens:
                                  Recall@3 and MRR, printed as a table (run with -s).
  test_similarity_margin_sweep    F-014: for each RAG_SIMILARITY_MARGIN, how many policies
                                  come back, how much of the text is useful, and whether
                                  any document is lost. Gate: the configured margin loses
                                  nothing that the full top 3 found.
  test_synonym_fixed              F-003: "broken" now finds "damaged items".

Run:  pytest tests/evals/rag/test_retrieval_quality.py -s
"""
import pytest

from shopsmart_agent.config import get_settings
from shopsmart_agent.knowledge_base import CHUNKS, POLICY_DOCS
from shopsmart_agent.retrieval import OpenAIEmbedder, ParentDocumentRetriever, make_retriever
from tests.datasets.rag import RAG_CASES, RETRIEVAL_GOLDENS
from tests.support.eval_helpers import requires_llm

K = 3
MARGINS = [None, 0.20, 0.15, 0.12, 0.10, 0.08, 0.05]
# The goldens plus the end-to-end RAG questions (where ContextualRelevancy failed)
SWEEP_QUESTIONS = [(q, d) for q, d, _ in RETRIEVAL_GOLDENS] + [
    (c.question, c.relevant_docs[0]) for c in RAG_CASES if c.answerable]


@pytest.fixture(scope="module")
def retrievers():
    """All three retrievers over the same chunks. One shared embedder, so each
    chunk and question is embedded once for the whole module."""
    s = get_settings()
    embedder = OpenAIEmbedder(s.embedding_model)
    return {kind: make_retriever(kind, CHUNKS, embedder, min_score=s.rag_min_score)
            for kind in ("keyword", "semantic", "hybrid")}


def _raw_semantic_top(retriever, question, n=5):
    """Top semantic matches BEFORE the RAG_MIN_SCORE cut-off, for tuning the threshold."""
    semantic = getattr(retriever, "semantic", retriever)
    if not hasattr(semantic, "embedder"):
        return "n/a (keyword retriever)"
    [qvec] = semantic.embedder.embed([question])
    hits = semantic._index().search(qvec, k=n)
    return ", ".join(f"{c.doc_id}={score:.3f}" for score, c in hits)


def _rank(results, doc_id):
    """1-based rank of doc_id in the results, or None if it wasn't retrieved."""
    ids = [r["id"] for r in results]
    return ids.index(doc_id) + 1 if doc_id in ids else None


def pipeline(retrievers, margin):
    """What the agent actually uses: chunk search -> whole policies -> cut-off."""
    return ParentDocumentRetriever(retrievers[get_settings().retriever], POLICY_DOCS,
                                   margin=margin)


@requires_llm
@pytest.mark.parametrize("question,doc_id,kind", RETRIEVAL_GOLDENS,
                         ids=[g[0][:40] for g in RETRIEVAL_GOLDENS])
def test_production_retriever_hit(retrievers, question, doc_id, kind):
    production = pipeline(retrievers, get_settings().rag_similarity_margin)
    results = production.search(question, K)
    got = [(r["id"], r["score"]) for r in results]
    assert _rank(results, doc_id), (
        f"{doc_id} not in top {K} for {question!r}: {got}\n"
        f"Raw semantic scores (min_score={get_settings().rag_min_score}): "
        f"{_raw_semantic_top(production.inner, question)}"
    )


@requires_llm
def test_retriever_comparison(retrievers):
    """The evidence for choosing hybrid: measured, not assumed.

    Recall@3 = share of questions whose document is in the top 3.
    MRR      = mean of 1/rank (1.0 = always ranked first; a miss counts 0).
    """
    rows = {}
    for name, retriever in retrievers.items():
        ranks = [_rank(retriever.search(q, K), d) for q, d, _ in RETRIEVAL_GOLDENS]
        rows[name] = (sum(r is not None for r in ranks) / len(ranks),
                      sum(1 / r for r in ranks if r) / len(ranks))

    table = "\n".join(f"  {name:<9} Recall@{K} {rec:.2f}   MRR {mrr:.2f}"
                      for name, (rec, mrr) in rows.items())
    print(f"\nRetriever comparison on {len(RETRIEVAL_GOLDENS)} questions:\n{table}")

    assert rows["hybrid"][0] >= 0.9, f"hybrid recall too low\n{table}"
    assert rows["semantic"][0] >= 0.8, f"semantic recall too low\n{table}"
    assert rows["hybrid"][0] >= rows["keyword"][0], f"hybrid worse than keyword\n{table}"


def _useful_share(results, doc_id) -> float:
    """Words from the expected policy / all words returned: a free stand-in for
    ContextualRelevancy (1.0 = nothing but the right policy)."""
    words = [len(r["text"].split()) for r in results]
    useful = sum(n for r, n in zip(results, words, strict=True) if r["id"] == doc_id)
    return useful / sum(words) if words else 0.0


@requires_llm
def test_similarity_margin_sweep(retrievers):
    """F-014: pick RAG_SIMILARITY_MARGIN from data. A smaller margin returns fewer
    policies (less noise) but may drop the right one. Run with -s to see the table."""
    rows = {}
    for margin in MARGINS:
        retriever = pipeline(retrievers, margin)
        runs = [(retriever.search(q, K), d) for q, d in SWEEP_QUESTIONS]
        rows[margin] = (sum(_rank(r, d) is not None for r, d in runs) / len(runs),
                        sum(len(r) for r, _ in runs) / len(runs),
                        sum(_useful_share(r, d) for r, d in runs) / len(runs),
                        [q for (r, d), (q, _) in zip(runs, SWEEP_QUESTIONS, strict=True)
                         if _rank(r, d) is None])

    full_recall = rows[None][0]
    best = min((m for m in MARGINS if m is not None and rows[m][0] >= full_recall),
               key=lambda m: (rows[m][1], -m), default=None)
    configured = get_settings().rag_similarity_margin
    table = "\n".join(
        f"  {'off' if m is None else m:<5} Recall {rec:.2f}   policies/question {n:.2f}   "
        f"useful text {use:.0%}{'   <- configured' if m == configured else ''}"
        f"{'   <- best (no recall lost)' if m == best else ''}"
        + (f"\n        missed: {missed}" if missed else "")
        for m, (rec, n, use, missed) in rows.items())
    print(f"\nSimilarity margin sweep on {len(SWEEP_QUESTIONS)} questions "
          f"(off = always top {K}):\n{table}")

    if configured is not None and configured in rows:
        assert rows[configured][0] >= full_recall, (
            f"RAG_SIMILARITY_MARGIN={configured} drops documents the top {K} found. "
            f"Set it to {best} in .env\n{table}")


@requires_llm
def test_synonym_fixed(retrievers):
    """F-003 was: 'broken' did not retrieve the damaged-items policy (keyword search)."""
    results = retrievers["hybrid"].search("My blender came broken", K)
    assert _rank(results, "damaged-items"), results
