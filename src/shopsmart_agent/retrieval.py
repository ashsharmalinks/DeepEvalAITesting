"""The retrieval pipeline: the "R" in RAG.

    documents -> chunk -> embed -> vector store -> search (keyword / semantic / hybrid)

Three chunk retrievers, all with the same interface, `search(query, k) -> list[dict]`:

  KeywordRetriever   matches shared words. Fast, free, exact (good for IDs and codes),
                     but misses synonyms: "broken" does not find "damaged" (F-003).
  SemanticRetriever  compares embeddings (meaning). Finds synonyms and paraphrases,
                     but can miss exact terms and always returns *something* similar,
                     so it needs a minimum similarity score.
  HybridRetriever    runs both and merges the rankings with Reciprocal Rank Fusion.
                     This is what most production RAG systems use.

On top of any of them, ParentDocumentRetriever ("small-to-big") searches the small chunks
but returns each matching WHOLE policy once, and drops policies whose meaning is much
further from the question than the best match (F-014).

Everything is plain Python (no vector database to install). In production the
InMemoryVectorStore would be pgvector, Chroma, Pinecone...: the interface is the same.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Protocol

# ---------------------------------------------------------------- 1. chunking
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str   # "warranty#1"
    doc_id: str     # "warranty"
    title: str
    text: str

    def as_result(self, score: float, similarity: float | None = None) -> dict:
        """One search hit. `similarity` = cosine similarity to the question (semantic
        search only), used by ParentDocumentRetriever's cut-off."""
        hit = {"id": self.doc_id, "chunk_id": self.chunk_id, "title": self.title,
               "text": self.text, "score": round(score, 4)}
        if similarity is not None:
            hit["similarity"] = round(similarity, 4)
        return hit


def chunk_text(text: str, max_words: int = 60, overlap_sentences: int = 1) -> list[str]:
    """Split text into chunks of whole sentences, at most `max_words` words each
    (a single sentence longer than that becomes its own chunk).

    Consecutive chunks share `overlap_sentences` sentences, so a fact that sits at a
    chunk boundary is still found with the sentence that explains it.
    """
    sentences = [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        words = sum(len(s.split()) for s in current) + len(sentence.split())
        if current and words > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            # Drop the overlap if it alone would push this sentence over the limit
            if sum(len(s.split()) for s in current) + len(sentence.split()) > max_words:
                current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(docs: list[dict], max_words: int = 60) -> list[Chunk]:
    """Chunk every document. Chunk ids are '<doc id>#<n>'."""
    return [
        Chunk(f"{doc['id']}#{i}", doc["id"], doc["title"], text)
        for doc in docs
        for i, text in enumerate(chunk_text(doc["text"], max_words=max_words))
    ]


# ---------------------------------------------------------------- 2. embeddings
class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """Turns text into vectors with OpenAI's embeddings API. Caches every text it has
    seen, so the documents are embedded once per process, not on every question."""

    def __init__(self, model: str = "text-embedding-3-small", client=None):
        from openai import OpenAI

        self.name = model
        self.client = client or OpenAI()  # reads OPENAI_API_KEY
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            resp = self.client.embeddings.create(model=self.name, input=missing)
            for text, item in zip(missing, resp.data, strict=True):
                self._cache[text] = item.embedding
        return [self._cache[t] for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity: 1 = same direction (same meaning), 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


# ---------------------------------------------------------------- 3. vector store
class InMemoryVectorStore:
    """Stores (vector, chunk) pairs and finds the nearest vectors to a query vector.
    Brute force: fine for hundreds of chunks. Real stores use an ANN index (HNSW)."""

    def __init__(self):
        self._items: list[tuple[list[float], Chunk]] = []

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self._items += list(zip(vectors, chunks, strict=True))

    def search(self, query_vector: list[float], k: int) -> list[tuple[float, Chunk]]:
        scored = [(cosine(query_vector, vec), chunk) for vec, chunk in self._items]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._items)


# ---------------------------------------------------------------- 4. retrievers
def _top_chunks(scored: list[tuple[float, Chunk]], k: int, semantic: bool = False) -> list[dict]:
    """The k best CHUNKS. A long policy can contribute several chunks: keeping only one
    per document lost the second half of the warranty policy (F-012)."""
    ranked = sorted(scored, key=lambda p: p[0], reverse=True)[:k]
    return [chunk.as_result(score, score if semantic else None) for score, chunk in ranked]


_STOP = {"the", "a", "an", "is", "to", "of", "and", "or", "for", "my", "i", "it", "can",
         "do", "how", "what", "in", "on", "be", "you", "your", "me", "with", "are", "if"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP}


class KeywordRetriever:
    name = "keyword-overlap"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = _tokens(query)
        scored = [(float(len(q & _tokens(c.title + " " + c.text))), c) for c in self.chunks]
        return _top_chunks([(s, c) for s, c in scored if s > 0], k)


class SemanticRetriever:
    """Embedding search. `min_score` drops weak matches, so an unrelated question
    returns nothing instead of the 'least unrelated' documents. Tune it with the
    retrieval evals (tests/evals/rag/test_retrieval_quality.py), not by guessing."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, min_score: float = 0.25):
        self.chunks = chunks
        self.embedder = embedder
        self.min_score = min_score
        self.name = f"semantic:{embedder.name}"
        self._store: InMemoryVectorStore | None = None

    def _index(self) -> InMemoryVectorStore:
        """Build the index on first use (one embeddings call for all chunks)."""
        if self._store is None:
            store = InMemoryVectorStore()
            store.add(self.chunks, self.embedder.embed([c.title + ". " + c.text
                                                        for c in self.chunks]))
            self._store = store
        return self._store

    def search(self, query: str, k: int = 3) -> list[dict]:
        [qvec] = self.embedder.embed([query])
        hits = self._index().search(qvec, k=len(self.chunks))
        return _top_chunks([(s, c) for s, c in hits if s >= self.min_score], k, semantic=True)


class HybridRetriever:
    """Keyword + semantic, merged with Reciprocal Rank Fusion (RRF):
    score(doc) = sum over retrievers of 1 / (rrf_k + rank). Uses ranks, not raw scores,
    because keyword counts and cosine similarities aren't on the same scale."""

    def __init__(self, keyword: KeywordRetriever, semantic: SemanticRetriever,
                 rrf_k: int = 60, candidates: int = 10):
        self.keyword = keyword
        self.semantic = semantic
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.name = f"hybrid({keyword.name}+{semantic.name})"

    def search(self, query: str, k: int = 3) -> list[dict]:
        # Fused per CHUNK: each chunk keeps its own text, whichever retriever found it
        fused: dict[str, float] = {}
        hits: dict[str, dict] = {}
        for results in (self.keyword.search(query, self.candidates),
                        self.semantic.search(query, self.candidates)):
            for rank, hit in enumerate(results, start=1):
                cid = hit["chunk_id"]
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
                hits[cid] = {**hits.get(cid, {}), **hit}   # keeps the semantic similarity
        ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return [{**hits[cid], "score": round(fused[cid], 4)} for cid in ranked]


class ParentDocumentRetriever:
    """Small-to-big retrieval: rank the small chunks (precise matching), then return
    each matching document WHOLE, once, best first (F-014).

    Why: a chunk such as "Protection plans also cover accidental damage..." is only
    useful with the sentence before it ("buy a 2-year plan within 30 days"). Policies
    are short, so returning the whole policy gives the agent complete facts.

    Cut-off: the best-ranked document is always kept. Another document is kept only if
    its similarity to the question is within `margin` of the best similarity, so a
    focused question gets 1 policy instead of 1 useful + 2 padding (low
    ContextualRelevancy). margin=None keeps up to k documents. With the keyword
    retriever there are no similarities, so no cut-off applies.
    """

    def __init__(self, inner, docs: list[dict], margin: float | None = 0.10,
                 candidates: int = 8):
        self.inner = inner
        self.docs = {d["id"]: d for d in docs}
        self.margin = margin
        self.candidates = candidates
        self.name = f"parent-docs({inner.name}, margin={margin})"

    def search(self, query: str, k: int = 3) -> list[dict]:
        grouped: dict[str, dict] = {}
        for hit in self.inner.search(query, self.candidates):
            doc = grouped.setdefault(hit["id"], {"id": hit["id"], "score": hit["score"],
                                                 "similarity": None, "matched_chunks": []})
            doc["matched_chunks"].append(hit["chunk_id"])
            if hit.get("similarity") is not None:
                doc["similarity"] = max(doc["similarity"] or 0.0, hit["similarity"])
        ranked = list(grouped.values())
        best = max((d["similarity"] for d in ranked if d["similarity"] is not None),
                   default=None)
        kept = []
        for i, doc in enumerate(ranked):
            if len(kept) == k:
                break
            if i > 0 and self.margin is not None and best is not None and (
                    doc["similarity"] is None or doc["similarity"] < best - self.margin):
                continue
            source = self.docs[doc["id"]]
            kept.append({**doc, "chunk_id": doc["matched_chunks"][0],
                         "title": source["title"], "text": source["text"]})
        return kept


def make_retriever(kind: str, chunks: list[Chunk], embedder: Embedder | None = None,
                   min_score: float = 0.25, embedding_model: str = "text-embedding-3-small"):
    """Build a retriever by name: 'keyword', 'semantic' or 'hybrid'."""
    if kind not in {"keyword", "semantic", "hybrid"}:
        raise ValueError(f"Unknown RETRIEVER {kind!r}: use keyword, semantic or hybrid")
    keyword = KeywordRetriever(chunks)
    if kind == "keyword":
        return keyword
    semantic = SemanticRetriever(chunks, embedder or OpenAIEmbedder(embedding_model),
                                 min_score=min_score)
    if kind == "semantic":
        return semantic
    return HybridRetriever(keyword, semantic)
