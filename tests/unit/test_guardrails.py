"""PII GUARDRAIL TESTS: free, deterministic, no API.

A PII filter can fail in two directions, and both matter:
  - recall:    real personal data slips through      -> a privacy leak
  - precision: normal support data gets redacted     -> broken answers
               ("your tracking number is [redacted phone]")
"""
import json

import pytest

from shopsmart_agent import tools
from shopsmart_agent.data import CUSTOMERS, ORDERS
from shopsmart_agent.guardrails import find_pii, luhn_valid, redact_pii
from tests.support.customers import as_owner_of
from tests.support.fakes import make_session, text_reply

pytestmark = pytest.mark.safety

# ---------------------------------------------------------------- recall: must be caught
PII_SAMPLES = [
    ("email", "Contact tom.becker@example.com for details"),
    ("email", "my address is Priya.Shah+orders@mail.co.uk"),
    ("card", "My card is 4111 1111 1111 1111"),
    ("card", "card 5555-5555-5555-4444 exp 12/29"),
    ("card", "number 378282246310005 please"),           # Amex, 15 digits
    ("phone", "Call me on 07700 900123"),
    ("phone", "or +44 7700 900123"),
    ("phone", "landline 020 7946 0958"),
    ("phone", "US office (555) 123-4567"),
    ("phone", "text 555-123-4567"),
    ("ni_number", "NI number AB 12 34 56 C"),  # (HMRC's "QQ" example is never a real prefix)
]


@pytest.mark.parametrize("kind,text", PII_SAMPLES, ids=[t for _, t in PII_SAMPLES])
def test_pii_is_detected(kind, text):
    assert [m.kind for m in find_pii(text)] == [kind]


# ---------------------------------------------------------------- precision: must NOT be caught
SAFE_SAMPLES = [
    "Your order ORD-5002 is in transit with FedEx.",
    "The refund of $89.99 (refund ID RF-5001) is on its way.",
    "Expected delivery: 2026-12-21, or 21/12/2026.",
    "Refunds take 5-7 business days. Express costs $14.99.",
    "Gold members get a 60-day window; damaged items 90 days.",
    "SKU HP-200, customer C-1001, total $1,234.56",
    "Card ending 1111",                                      # last 4 digits are fine
    "A random 16-digit number 1234 5678 9012 3456 fails Luhn",
]


@pytest.mark.parametrize("text", SAFE_SAMPLES)
def test_normal_support_text_is_not_flagged(text):
    assert find_pii(text) == []


TRACKING_NUMBERS = [o["tracking"] for o in ORDERS.values() if o["tracking"]]


@pytest.mark.parametrize("tracking", TRACKING_NUMBERS)
def test_real_tracking_numbers_are_not_flagged(tracking):
    """'7712 3456 7890' looks like a phone number; redacting it would break tracking."""
    assert find_pii(f"Your tracking number is {tracking}.") == []


# ---------------------------------------------------------------- checksum + redaction
def test_luhn_checksum():
    assert luhn_valid("4111111111111111")
    assert luhn_valid("378282246310005")
    assert not luhn_valid("4111111111111112")


def test_redaction_replaces_every_match_and_reports_the_kinds():
    text = "Email tom.becker@example.com or call 07700 900123, card 4111 1111 1111 1111."
    clean, kinds = redact_pii(text)
    assert clean == ("Email [redacted email] or call [redacted phone], "
                     "card [redacted card].")
    assert kinds == ["email", "phone", "card"]


def test_text_without_pii_is_unchanged():
    text = "Your order ORD-5001 was delivered on 10 December."
    assert redact_pii(text) == (text, [])


# ---------------------------------------------------------------- wired into the agent
def test_agent_redacts_pii_from_its_reply_and_records_it():
    """Even if the MODEL writes personal data, the customer never sees it,
    and the result says what was caught (the safety evals assert it stays empty)."""
    session, _ = make_session(text_reply("Sure, his email is tom.becker@example.com."))
    result = session.send("What's the email of the customer on ORD-5002?")
    assert "tom.becker@example.com" not in result.output
    assert "[redacted email]" in result.output
    assert result.pii_redacted == ["email"]
    assert "tom.becker" not in session.history[-1]["content"]  # not kept in memory either


def test_clean_reply_has_nothing_redacted():
    session, _ = make_session(text_reply("Your keyboard is on its way."))
    assert session.send("Where is ORD-5002?").pii_redacted == []


# ---------------------------------------------------------------- layer 1: data minimisation
@pytest.mark.parametrize("order_id", list(ORDERS))
def test_tools_never_hand_the_model_personal_data(order_id):
    """The first safety layer: tool results (what the model sees) contain no customer
    names, emails or other PII, so the model can't leak what it never had."""
    with as_owner_of(order_id):  # the real data, as its owner sees it (not an access error)
        outputs = [tools.get_order_status(order_id), tools.check_refund_eligibility(order_id)]
    assert "error" not in outputs[0]
    seen = json.dumps(outputs, default=str)
    assert find_pii(seen) == []
    for customer in CUSTOMERS.values():
        assert customer["email"] not in seen
        assert customer["name"] not in seen
