"""Sign-in helpers for tests that call the order tools directly (see auth.py)."""
from shopsmart_agent.auth import signed_in
from shopsmart_agent.data import ORDERS

PRIYA, TOM = "C-1001", "C-1002"   # Priya owns ORD-5001, ORD-5004; Tom owns ORD-5002, ORD-5003


def owner_of(order_id: str) -> str:
    return ORDERS[order_id]["customer_id"]


def as_owner_of(order_id: str):
    """`with as_owner_of("ORD-5002"):` runs the block signed in as that order's owner."""
    return signed_in(owner_of(order_id))
