"""The policy knowledge base: documents, their chunks, and the retriever the agent uses.

Which retriever runs is set by RETRIEVER in .env (keyword | semantic | hybrid; default
hybrid). Tests can swap it with set_retriever(), the same way set_repository() swaps
the order data. The pipeline itself lives in retrieval.py.
"""
from __future__ import annotations

from deepeval.tracing import observe, update_current_span, update_retriever_span

from .config import get_settings
from .retrieval import KeywordRetriever, ParentDocumentRetriever, build_chunks, make_retriever

POLICY_DOCS = [
    {
        "id": "returns-window",
        "title": "Return window",
        "text": "Most items can be returned within 30 days of delivery for a full refund "
                "to the original payment method. Items must be unused and in original packaging.",
    },
    {
        "id": "returns-exclusions",
        "title": "Non-returnable items",
        "text": "Gift cards, downloadable software and personalised items are non-returnable "
                "and cannot be refunded.",
    },
    {
        "id": "refund-timing",
        "title": "Refund processing time",
        "text": "Once a refund is approved it takes 5-7 business days to appear on the "
                "customer's statement.",
    },
    {
        "id": "shipping-times",
        "title": "Shipping times",
        "text": "Standard shipping takes 3-5 business days. Express shipping takes 1-2 business "
                "days and costs $14.99. Orders over $75 ship standard for free.",
    },
    {
        "id": "damaged-items",
        "title": "Damaged or defective items",
        "text": "If an item arrives damaged or defective, customers can request a replacement or "
                "refund within 90 days of delivery, regardless of the normal return window. "
                "A photo of the damage is required.",
    },
    {
        "id": "gold-tier",
        "title": "Gold membership perks",
        "text": "Gold members get free express shipping on all orders and an extended 60-day "
                "return window.",
    },
    {
        "id": "escalation",
        "title": "Escalation",
        # Written in customers' words too ("sue", "lawyer", "court"): see F-009
        "text": "Requests involving legal threats (a customer saying they will sue, take legal "
                "action, contact a lawyer or solicitor, or go to court), chargebacks or disputing "
                "a payment with the bank, account security, or anything the agent cannot resolve "
                "must be escalated to a human support specialist.",
    },
    {
        "id": "order-cancellation",
        "title": "Cancelling an order",
        "text": "Orders can be cancelled free of charge until they ship. Once an order has "
                "shipped it can no longer be cancelled; the customer can return it after "
                "delivery instead.",
    },
    {
        "id": "exchanges",
        "title": "Exchanges",
        "text": "Instead of a refund, customers can exchange an item for a different size or "
                "colour within the return window. Exchanges ship free of charge.",
    },
    {
        "id": "price-match",
        "title": "Price match guarantee",
        "text": "If a customer finds a lower price for the same item at a major retailer within "
                "14 days of purchase, ShopSmart refunds the difference. Marketplace sellers, "
                "clearance sales and membership-only prices are excluded.",
    },
    {
        "id": "international-shipping",
        "title": "International delivery",
        "text": "ShopSmart delivers to the UK, Canada and the European Union. International "
                "delivery takes 7-14 business days. Customs duties and import taxes are paid "
                "by the customer on arrival.",
    },
    {
        # Long on purpose: it is split into several chunks (see retrieval.chunk_text)
        "id": "warranty",
        "title": "Warranty and protection plans",
        "text": "All electronics sold by ShopSmart come with a 1-year manufacturer warranty "
                "covering defects in materials and workmanship. The warranty does not cover "
                "accidental damage, water damage, or normal wear and tear. To make a warranty "
                "claim, the customer contacts support with the order number and a description "
                "of the fault. Approved warranty claims are repaired or replaced at no cost. "
                "Customers can buy an extended 2-year protection plan within 30 days of "
                "delivery, priced at 15% of the item's price. Protection plans also cover "
                "accidental damage such as drops and spills, with up to two claims per year. "
                "Repairs under a protection plan take 7-10 business days, and a loan device "
                "is not provided.",
    },
]

CHUNKS = build_chunks(POLICY_DOCS, max_words=60)
# Retrieved text -> its policy id: whole policies (what retrieve() returns) and chunks
_DOC_BY_TEXT = {**{c.text: c.doc_id for c in CHUNKS}, **{d["text"]: d["id"] for d in POLICY_DOCS}}

_retriever = None


def get_retriever():
    """The active retriever, built on first use from the RETRIEVER setting."""
    global _retriever
    if _retriever is None:
        s = get_settings()
        chunks = make_retriever(s.retriever, CHUNKS, min_score=s.rag_min_score,
                                embedding_model=s.embedding_model)
        _retriever = ParentDocumentRetriever(chunks, POLICY_DOCS, margin=s.rag_similarity_margin)
    return _retriever


def set_retriever(retriever) -> None:
    """Swap the retriever (tests use this; None = rebuild from settings next time)."""
    global _retriever
    _retriever = retriever


def keyword_retriever() -> ParentDocumentRetriever:
    """The free retriever used by unit tests: keyword search, whole policies returned."""
    return ParentDocumentRetriever(KeywordRetriever(CHUNKS), POLICY_DOCS)


def doc_id_for(text: str) -> str | None:
    """Which policy a retrieved text (a whole policy or a chunk) came from."""
    return _DOC_BY_TEXT.get(text)


@observe(type="retriever")
def retrieve(query: str, k: int = 3) -> list[dict]:
    """Return up to k whole policies for the query, best first (see ParentDocumentRetriever)."""
    retriever = get_retriever()
    results = retriever.search(query, k)
    # Tracing: record what was searched and what came back (no effect outside evals)
    update_current_span(input=query, retrieval_context=[d["text"] for d in results])
    update_retriever_span(embedder=retriever.name, top_k=k, chunk_size=60)
    return results
