"""INTEGRATION TESTS: real SQL against a real (temporary) SQLite database.

Each test gets a brand-new database file in a temp folder (pytest's tmp_path),
so tests never affect each other and never touch your main shopsmart.db.
"""
import pytest

from shopsmart_agent.db import SqliteOrderRepository, create_database


@pytest.fixture
def repo(tmp_path):
    db_file = create_database(str(tmp_path / "test_shopsmart.db"))   # fresh + seeded
    return SqliteOrderRepository(db_file)


def test_reads_order_from_database(repo):
    order = repo.get("ORD-5002")
    assert order["status"] == "in_transit"
    assert order["items"][0]["name"] == "Mechanical Keyboard"


def test_dates_come_back_as_dates(repo):
    assert repo.get("ORD-5003")["delivered_on"].isoformat() == "2026-10-01"


def test_unknown_order_returns_none(repo):
    assert repo.get("ORD-0000") is None


def test_refund_is_saved(repo):
    assert repo.get("ORD-5001")["refunded"] is False
    repo.mark_refunded("ORD-5001")
    assert repo.get("ORD-5001")["refunded"] is True       # really written to the DB


def test_each_test_gets_a_clean_database(repo):
    # The previous test refunded ORD-5001; this fresh database must not see that.
    assert repo.get("ORD-5001")["refunded"] is False


def test_customer_tier(repo):
    assert repo.customer_tier("C-1001") == "gold"