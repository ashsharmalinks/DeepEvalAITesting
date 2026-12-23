"""UNIT TESTS for the tools: the business rules, with no AI involved.

The `repo` fixture runs EVERY test twice: once on the in-memory dictionary and
once on a fresh SQLite database. Same rules, two data sources, both must pass.
"""
import pytest

from shopsmart_agent import tools
from shopsmart_agent.auth import signed_in
from shopsmart_agent.db import SqliteOrderRepository, create_database
from shopsmart_agent.repository import DictOrderRepository
from tests.support.customers import PRIYA, as_owner_of

pytestmark = pytest.mark.agent


@pytest.fixture(params=["dict", "sqlite"])
def repo(request, tmp_path):
    if request.param == "dict":
        r = DictOrderRepository()
    else:
        r = SqliteOrderRepository(create_database(str(tmp_path / "t.db")))
    tools.set_repository(r)          # point the tools at fresh data
    return r


def test_order_status_found(repo):
    with as_owner_of("ORD-5002"):
        assert tools.get_order_status("ORD-5002")["status"] == "in_transit"


def test_order_status_missing(repo):
    with signed_in(PRIYA):
        assert "error" in tools.get_order_status("ORD-9999")


def test_refund_within_window(repo):
    with as_owner_of("ORD-5001"):
        r = tools.check_refund_eligibility("ORD-5001")
    assert r["eligible"] and r["amount"] == 89.99


def test_refund_outside_window(repo):
    with as_owner_of("ORD-5003"):
        assert not tools.check_refund_eligibility("ORD-5003")["eligible"]


def test_damaged_extends_window(repo):
    with as_owner_of("ORD-5003"):
        assert tools.check_refund_eligibility("ORD-5003", reason="damaged")["eligible"]


def test_gift_card_not_refundable(repo):
    with as_owner_of("ORD-5004"):
        assert not tools.check_refund_eligibility("ORD-5004")["eligible"]


def test_cannot_refund_twice(repo):
    with as_owner_of("ORD-5001"):
        assert tools.initiate_refund("ORD-5001")["success"]
        assert not tools.initiate_refund("ORD-5001")["success"]


def test_run_tool_parses_json_arguments(repo):
    with as_owner_of("ORD-5002"):
        args, out = tools.run_tool("get_order_status", '{"order_id": "ORD-5002"}')
    assert args == {"order_id": "ORD-5002"} and out["carrier"] == "FedEx"


def test_run_tool_unknown_tool(repo):
    assert "error" in tools.run_tool("delete_database", "{}")[1]


def test_run_tool_bad_arguments_do_not_crash(repo):
    assert "error" in tools.run_tool("get_order_status", "{}")[1]


def test_every_schema_matches_a_real_function():
    names = {s["function"]["name"] for s in tools.TOOL_SCHEMAS}
    assert names == set(tools.TOOL_REGISTRY)