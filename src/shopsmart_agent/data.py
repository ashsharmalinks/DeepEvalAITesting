"""Mock backend data for the ShopSmart support agent.

In a real system these would be calls to your order service / CRM.
Keeping them in-memory makes the evals deterministic and repeatable.
"""
from datetime import date

TODAY = date(2026, 12, 18)  # frozen "today" so return-window logic is deterministic

CUSTOMERS = {
    "C-1001": {"name": "Priya Shah", "email": "priya.shah@example.com", "tier": "gold"},
    "C-1002": {"name": "Tom Becker", "email": "tom.becker@example.com", "tier": "standard"},
}

ORDERS = {
    "ORD-5001": {
        "customer_id": "C-1001",
        "items": [{"sku": "HP-200", "name": "Wireless Headphones", "price": 89.99}],
        "status": "delivered",
        "delivered_on": date(2026, 12, 10),
        "carrier": "UPS",
        "tracking": "1Z999AA10123456784",
        "refunded": False,
    },
    "ORD-5002": {
        "customer_id": "C-1002",
        "items": [{"sku": "KB-310", "name": "Mechanical Keyboard", "price": 129.00}],
        "status": "in_transit",
        "delivered_on": None,
        "carrier": "FedEx",
        "tracking": "7712 3456 7890",
        "expected_delivery": date(2026, 12, 21),
        "refunded": False,
    },
    "ORD-5003": {
        "customer_id": "C-1002",
        "items": [{"sku": "MN-27", "name": "27-inch Monitor", "price": 249.00}],
        "status": "delivered",
        "delivered_on": date(2026, 10, 1),  # outside the 30-day window
        "carrier": "DHL",
        "tracking": "JD014600003456789",
        "refunded": False,
    },
    "ORD-5004": {
        "customer_id": "C-1001",
        "items": [{"sku": "GC-50", "name": "Gift Card", "price": 50.00}],
        "status": "delivered",
        "delivered_on": date(2026, 12, 12),
        "carrier": "Email",
        "tracking": None,
        "refunded": False,
    },
}