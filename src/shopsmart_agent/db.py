"""A real SQLite database for ShopSmart (a single file, no server needed).

- create_database(path): builds the tables and fills them with seed data
- SqliteOrderRepository: reads/updates orders with SQL

Create the database file:  shopsmart-init-db   (or: python -m shopsmart_agent.db)
"""
import sqlite3
from datetime import date

from .config import get_settings
from .data import CUSTOMERS, ORDERS  # our fake data becomes the SEED data

DB_PATH = get_settings().db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    tier        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id          TEXT PRIMARY KEY,
    customer_id       TEXT NOT NULL REFERENCES customers(customer_id),
    status            TEXT NOT NULL,
    delivered_on      TEXT,            -- ISO date 'YYYY-MM-DD' or NULL
    expected_delivery TEXT,
    carrier           TEXT,
    tracking          TEXT,
    refunded          INTEGER NOT NULL DEFAULT 0   -- SQLite has no boolean: 0/1
);
CREATE TABLE IF NOT EXISTS order_items (
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    sku      TEXT NOT NULL,
    name     TEXT NOT NULL,
    price    REAL NOT NULL
);
"""


def _iso(d):
    return d.isoformat() if d else None


def create_database(path: str = DB_PATH, reset: bool = True) -> str:
    """Create tables and insert the seed data. reset=True wipes old data first."""
    with sqlite3.connect(path) as conn:
        if reset:
            conn.executescript("DROP TABLE IF EXISTS order_items; "
                               "DROP TABLE IF EXISTS orders; DROP TABLE IF EXISTS customers;")
        conn.executescript(SCHEMA)
        for cid, c in CUSTOMERS.items():
            conn.execute("INSERT INTO customers VALUES (?, ?, ?, ?)",
                         (cid, c["name"], c["email"], c["tier"]))
        for oid, o in ORDERS.items():
            conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (oid, o["customer_id"], o["status"], _iso(o.get("delivered_on")),
                          _iso(o.get("expected_delivery")), o["carrier"], o["tracking"],
                          int(o["refunded"])))
            for item in o["items"]:
                conn.execute("INSERT INTO order_items VALUES (?, ?, ?, ?)",
                             (oid, item["sku"], item["name"], item["price"]))
    return path


class SqliteOrderRepository:
    """All SQL lives here. It returns orders in the SAME shape as data.ORDERS,
    so the tools work unchanged whichever data source is used."""

    def __init__(self, path: str = DB_PATH):
        self.path = path

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row      # rows behave like dicts: row["status"]
        return conn

    def get(self, order_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?",
                               (order_id.strip().upper(),)).fetchone()
            if row is None:
                return None
            items = conn.execute("SELECT sku, name, price FROM order_items WHERE order_id = ?",
                                 (row["order_id"],)).fetchall()
        return {
            "customer_id": row["customer_id"],
            "items": [dict(i) for i in items],
            "status": row["status"],
            "delivered_on": (date.fromisoformat(row["delivered_on"])
                             if row["delivered_on"] else None),
            "expected_delivery": (date.fromisoformat(row["expected_delivery"])
                                  if row["expected_delivery"] else None),
            "carrier": row["carrier"],
            "tracking": row["tracking"],
            "refunded": bool(row["refunded"]),
        }

    def customer_tier(self, customer_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT tier FROM customers WHERE customer_id = ?",
                               (customer_id,)).fetchone()
        return row["tier"] if row else None

    def mark_refunded(self, order_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE orders SET refunded = 1 WHERE order_id = ?",
                         (order_id.strip().upper(),))


def main() -> None:
    print("Created", create_database())


if __name__ == "__main__":
    main()