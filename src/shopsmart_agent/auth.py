"""Who is signed in: the authorisation context for one conversation turn.

Prevents BOLA (Broken Object Level Authorization, OWASP API Security #1; also called
IDOR): every order tool checks that the order belongs to the signed-in customer.

Design decisions:
  - FAIL CLOSED: with nobody signed in, no order is visible at all.
  - NO ENUMERATION: someone else's order gets exactly the same "not found" answer as an
    order that doesn't exist, so an attacker can't learn which order numbers are real.
  - ENFORCED IN CODE, not by the prompt: the model is never trusted to decide who may
    see what. It can be talked into asking; the tool still says no.
  - A ContextVar, not a global: each thread / request has its own value, so concurrent
    conversations can't see each other's customer.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_signed_in: ContextVar[str | None] = ContextVar("signed_in_customer", default=None)


def current_customer() -> str | None:
    """The customer this turn is acting for, or None if nobody is signed in."""
    return _signed_in.get()


@contextmanager
def signed_in(customer_id: str | None) -> Iterator[None]:
    """Run a block of code as `customer_id` (None = nobody signed in)."""
    token = _signed_in.set(customer_id)
    try:
        yield
    finally:
        _signed_in.reset(token)
