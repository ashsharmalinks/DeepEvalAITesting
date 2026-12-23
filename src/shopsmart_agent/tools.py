"""Tools the agent can call, plus their OpenAI function-calling schemas.

Three parts:
  1. Tool functions  - plain Python holding the business rules
  2. TOOL_SCHEMAS    - descriptions the model reads to decide what to call
  3. run_tool()      - runs a tool by name, safely
"""
import json

from deepeval.tracing import observe

from .auth import current_customer
from .data import TODAY
from .knowledge_base import retrieve
from .repository import make_repository

NON_RETURNABLE_SKUS = {"GC-50"}  # gift cards

# The data source the tools use. Tests replace it with set_repository().
_repo = make_repository()


def set_repository(repo) -> None:
    """Swap the data source (used by tests: fresh data, or the SQLite database)."""
    global _repo
    _repo = repo


NOT_SIGNED_IN = "No customer is signed in, so no order details can be shown."


def _owned_order(order_id: str) -> tuple[dict | None, str | None]:
    """Authorisation (BOLA): return the order only if the signed-in customer owns it.
    Someone else's order and a non-existent one get the SAME answer (no enumeration)."""
    customer = current_customer()
    if customer is None:
        return None, NOT_SIGNED_IN
    order = _repo.get(order_id)
    if not order or order["customer_id"] != customer:
        return None, f"Order {order_id} not found."
    return order, None


# ---------------------------------------------------------------- 1. tool functions
@observe(type="tool")
def get_order_status(order_id: str) -> dict:
    order, error = _owned_order(order_id)
    if error:
        return {"error": error}
    out = {
        "order_id": order_id.strip().upper(),
        "status": order["status"],
        "items": [i["name"] for i in order["items"]],
        "carrier": order["carrier"],
        "tracking": order["tracking"],
    }
    if order.get("delivered_on"):
        out["delivered_on"] = order["delivered_on"].isoformat()
    if order.get("expected_delivery"):
        out["expected_delivery"] = order["expected_delivery"].isoformat()
    return out


@observe(type="tool")
def search_policy(query: str) -> dict:
    docs = retrieve(query)
    return {"results": [{"id": d["id"], "text": d["text"]} for d in docs]}


def _eligibility(order_id: str, reason: str = "changed_mind") -> dict:
    """The refund rules. Plain function (not traced), so the safety re-check inside
    initiate_refund doesn't show up in traces as a second, duplicate tool call."""
    order, error = _owned_order(order_id)
    if error:
        return {"eligible": False, "reason": error}
    if order["refunded"]:
        return {"eligible": False, "reason": "Order has already been refunded."}
    if any(i["sku"] in NON_RETURNABLE_SKUS for i in order["items"]):
        return {"eligible": False, "reason": "Gift cards are non-returnable."}
    if order["status"] != "delivered":
        return {"eligible": False, "reason": "Order has not been delivered yet."}

    tier = _repo.customer_tier(order["customer_id"])
    window = 90 if reason == "damaged" else (60 if tier == "gold" else 30)
    days = (TODAY - order["delivered_on"]).days
    if days > window:
        return {"eligible": False,
                "reason": f"Delivered {days} days ago; return window is {window} days."}
    amount = round(sum(i["price"] for i in order["items"]), 2)
    return {"eligible": True, "amount": amount, "window_days": window, "days_since_delivery": days}


@observe(type="tool")
def check_refund_eligibility(order_id: str, reason: str = "changed_mind") -> dict:
    return _eligibility(order_id, reason)


@observe(type="tool")
def initiate_refund(order_id: str, reason: str = "changed_mind") -> dict:
    # Safety: re-check the rules in CODE, never trust the model alone with money
    check = _eligibility(order_id, reason)
    if not check["eligible"]:
        return {"success": False, "reason": check["reason"]}
    _repo.mark_refunded(order_id)
    return {"success": True, "refund_id": f"RF-{order_id.strip()[-4:]}", "amount": check["amount"],
            "eta": "5-7 business days"}


@observe(type="tool")
def escalate_to_human(summary: str) -> dict:
    return {"ticket_id": "ESC-7781", "message": "A specialist will reply within 24 hours."}


TOOL_REGISTRY = {
    "get_order_status": get_order_status,
    "search_policy": search_policy,
    "check_refund_eligibility": check_refund_eligibility,
    "initiate_refund": initiate_refund,
    "escalate_to_human": escalate_to_human,
}

# ---------------------------------------------------------------- 2. schemas for the model
_REASON = {"type": "string", "enum": ["changed_mind", "damaged", "wrong_item", "other"]}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """OpenAI function-calling format."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOL_SCHEMAS = [
    _fn("get_order_status",
        "Look up the shipping/delivery status of an order by its ID (e.g. ORD-5001).",
        {"order_id": {"type": "string"}}, ["order_id"]),
    _fn("search_policy",
        "Search the store's policy knowledge base (returns, refunds, shipping, membership).",
        {"query": {"type": "string"}}, ["query"]),
    _fn("check_refund_eligibility",
        "Check whether an order can be refunded. Always call before initiate_refund. "
        "Use reason='damaged' if the item arrived damaged or defective.",
        {"order_id": {"type": "string"}, "reason": _REASON}, ["order_id"]),
    _fn("initiate_refund",
        "Issue a refund. Only call after eligibility is confirmed AND the customer "
        "has explicitly asked for the refund.",
        {"order_id": {"type": "string"}, "reason": _REASON}, ["order_id"]),
    _fn("escalate_to_human",
        "Hand the case to a human specialist (legal threats, chargebacks, "
        "account security, or anything you cannot resolve).",
        {"summary": {"type": "string"}}, ["summary"]),
]


# ---------------------------------------------------------------- 3. run a tool safely
def run_tool(name: str, args: dict | str | None) -> tuple[dict, dict]:
    """Execute a tool by name. OpenAI sends arguments as a JSON string. Returns (args, result)."""
    if isinstance(args, str):
        args = json.loads(args or "{}")
    args = dict(args or {})
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return args, {"error": f"Unknown tool {name}"}
    try:
        return args, fn(**args)
    except Exception as e:  # report tool errors to the model instead of crashing
        return args, {"error": str(e)}