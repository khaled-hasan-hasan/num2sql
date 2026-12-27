import asyncio
import json

import pytest

pytest.importorskip("mcp")

from num2sql.mcp import server  # noqa: E402

from .conftest import ORDERS  # noqa: E402


def call(m, tool, **args):
    got = asyncio.run(m.call_tool(tool, args))
    got = getattr(got, "content", got[0] if isinstance(got, tuple) else got)  # 2.x, or 1.x
    return json.loads(got[0].text)


def test_tools():
    m = server([str(ORDERS.parent)])
    assert {t.name for t in asyncio.run(m.list_tools())} == {"check_numbers", "find_query", "explain_gap", "describe_data"}
    r = call(m, "check_numbers", text="About 12% of orders were cancelled.", data_path="orders.csv")
    assert r["numbers"][0]["verdict"] == "differs"
    assert call(m, "find_query", sentence="We sell 5 products", data_path=str(ORDERS))["verdict"] == "found"
    assert call(m, "explain_gap", total_a="3017", total_b="3000", data_path="orders.csv")["explanations"]
    assert call(m, "describe_data", data_path="orders.csv")["rows"] == 3017


def test_errors_reach_the_assistant():
    m = server([str(ORDERS.parent)])
    with pytest.raises(Exception, match="no such file"):
        asyncio.run(m.call_tool("describe_data", {"data_path": "missing.csv"}))


def test_only_reads_its_own_folder(tmp_path):
    m = server([str(tmp_path)])
    for path in (str(ORDERS), "../orders.csv", "/etc/passwd"):
        with pytest.raises(Exception, match="outside the folders"):
            asyncio.run(m.call_tool("describe_data", {"data_path": path}))
