"""Where order data comes from. The tools only talk to a *repository*,
so we can swap the data source without touching the tools or the agent.

  APP_ENV=test (default)  -> DictOrderRepository   (data.py, in memory)
  APP_ENV=sqlite          -> SqliteOrderRepository (db.py, shopsmart.db)
  (production would add e.g. PostgresOrderRepository or an API client)
"""
import copy

from .config import get_settings
from .data import CUSTOMERS, ORDERS
from .db import SqliteOrderRepository


class DictOrderRepository:
    """In-memory data. Each instance gets its OWN copy, so tests never affect each other."""

    def __init__(self):
        self.orders = copy.deepcopy(ORDERS)
        self.customers = copy.deepcopy(CUSTOMERS)

    def get(self, order_id: str) -> dict | None:
        return self.orders.get(order_id.strip().upper())

    def customer_tier(self, customer_id: str) -> str | None:
        c = self.customers.get(customer_id)
        return c["tier"] if c else None

    def mark_refunded(self, order_id: str) -> None:
        self.orders[order_id.strip().upper()]["refunded"] = True


def make_repository():
    """Pick the data source from the APP_ENV environment variable."""
    cfg = get_settings()
    if cfg.app_env == "sqlite":
        return SqliteOrderRepository(cfg.db_path)
    return DictOrderRepository()