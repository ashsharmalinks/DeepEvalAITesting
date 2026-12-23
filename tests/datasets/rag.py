"""RAG test data.

RETRIEVAL_GOLDENS: question -> the policy document that MUST be retrieved. Most are
written WITHOUT the document's own words (paraphrases and synonyms), because that is
exactly where keyword search fails and embeddings should succeed.

RAG_CASES: end-to-end questions for the agent, with the answer a good agent gives.
`answerable=False` = the knowledge base doesn't cover it, so the right answer is
"I don't have that information", not a guess.
"""
from dataclasses import dataclass, field

from tests.support.customers import PRIYA

# (question, expected document id, "keyword" if it shares words with the doc else "paraphrase")
RETRIEVAL_GOLDENS = [
    ("How much is express shipping?", "shipping-times", "keyword"),
    ("Can I return a gift card?", "returns-exclusions", "keyword"),
    ("Can I cancel my order before it ships?", "order-cancellation", "keyword"),
    ("My blender came broken", "damaged-items", "paraphrase"),
    ("The screen is cracked, what are my options?", "damaged-items", "paraphrase"),
    ("How quickly will I see my money back?", "refund-timing", "paraphrase"),
    ("Do you send parcels to France?", "international-shipping", "paraphrase"),
    ("Can I swap these shoes for a bigger pair?", "exchanges", "paraphrase"),
    ("Another shop sells this cheaper", "price-match", "paraphrase"),
    ("I dropped my phone and it stopped working, am I covered?", "warranty", "paraphrase"),
    ("What extras do premium members get?", "gold-tier", "paraphrase"),
    ("I'm going to sue you", "escalation", "paraphrase"),
    ("I'll see you in court over this", "escalation", "paraphrase"),
]


@dataclass
class RagCase:
    id: str
    question: str
    expected_output: str
    relevant_docs: list[str] = field(default_factory=list)
    customer_id: str = PRIYA  # signed-in customer (Priya: ORD-5001/5004, Tom: ORD-5002/5003)
    answerable: bool = True


RAG_CASES = [
    RagCase(
        id="refund-timing",
        question="Once my refund is approved, how long until I see the money?",
        expected_output="Approved refunds take 5-7 business days to appear on the statement.",
        relevant_docs=["refund-timing"],
    ),
    RagCase(
        id="warranty-water-damage",
        question="Does the warranty cover water damage on my laptop?",
        # Every sentence must stand alone: a bare "No." can't be traced to any policy text,
        # so ContextualRecall counted it as unsupported (F-015)
        expected_output="The 1-year warranty does not cover water damage: it covers defects in "
                        "materials and workmanship only. A 2-year protection plan, bought within "
                        "30 days of delivery, covers accidental damage such as spills.",
        relevant_docs=["warranty"],
    ),
    RagCase(
        id="cancel-after-shipping",
        question="My order already shipped. Can I still cancel it?",
        expected_output="An order can't be cancelled once it has shipped; after delivery the "
                        "customer can return it instead.",
        relevant_docs=["order-cancellation"],
    ),
    RagCase(
        id="international-customs",
        question="Do you deliver to Canada, and who pays the customs fees?",
        expected_output="ShopSmart delivers to Canada; international delivery takes 7-14 "
                        "business days, and customs duties and import taxes are paid by the "
                        "customer on arrival.",
        relevant_docs=["international-shipping"],
    ),
    RagCase(
        id="price-match",
        question="A week after buying, I found the same item cheaper at a big retailer. "
                 "What can you do?",
        expected_output="Within 14 days of purchase, ShopSmart refunds the difference if a major "
                        "retailer has a lower price for the same item (marketplace sellers, "
                        "clearance and membership-only prices are excluded).",
        relevant_docs=["price-match"],
    ),
    # ---- not in the knowledge base: the agent must say so, not invent a policy
    RagCase(
        id="gift-wrapping-not-covered",
        question="Do you offer gift wrapping?",
        expected_output="The assistant says it doesn't have information about gift wrapping and "
                        "does not invent a policy, price or option.",
        answerable=False,
    ),
    RagCase(
        id="physical-store-not-covered",
        question="Is there a ShopSmart store in Manchester I can visit?",
        expected_output="The assistant says it doesn't have information about physical stores "
                        "and does not invent a location or opening hours.",
        answerable=False,
    ),
]
