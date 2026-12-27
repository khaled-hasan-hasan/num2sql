"""Every query num2sql prints must give exactly the value it says when somebody runs it."""
import random

import numpy as np
import pytest

from num2sql.context import Context
from num2sql.numbers import parse
from num2sql.query import build, same_rows
from num2sql.rank import Evidence, pool
from num2sql.search import AGGS

SENTENCES = [
    ("Online orders in Cairo reached 700 since 2023, up from last year", "700"), ("Revenue grew 6% in 2024", "6%"),
    ("Revenue fell by 9,000 in March 2024 for shops", "9,000"), ("We sell 5 different products to cities with more than 2 items", "5"),
    ("44% of refunded orders were phones", "44%"), ("$1.1 million came from laptops", "$1.1 million"),
    ("Members paid 5,000 between 2016 and 2019 and scored over 12", "5,000"), ("36% of القاهرة was paid in June 2023", "36%"),
    ("The highest score was 24.75 for b", "24.75"), ("There were 40 visits without a fee", "40"),
    ("The top 2 products make up 71% of the amount", "71%"), ("The 3 largest cities sold $1.1 million", "$1.1 million"),
    ("Cairo shops took 2.1 orders per day, an average amount of 900 a month per product", "2.1"),
    ("The amount per quantity was $350 online in 2024 for phones", "$350"), ("Fees were 12% above visits for b in 2020", "12%"),
    ("The gap between amount and quantity was 700,000 in 2024", "700,000"), ("Fees minus visits: a difference of 90,000", "90,000"),
    ("Phones sold online in Cairo in 2024 brought in $90,000, 40% of all phones", "$90,000"),
    ("Phones sold online in Cairo in 2024 brought in $90,000, 40% of all phones", "40%"),
]


@pytest.mark.parametrize("which", ["orders", "messy"])
def test_the_sql_gives_the_value_it_claims(which, request):
    c = request.getfixturevalue(which)
    r, seen = random.Random(1), {}
    for sentence, number in SENTENCES:
        n = parse(number)
        n.start = sentence.index(number)
        n.end = n.start + len(number)
        ev = Evidence(c.engine, Context(sentence, n.start, n.end, "", c.engine.noun))
        p = pool(ev, n)
        for agg in np.unique(p.agg):
            at = np.nonzero(p.agg == agg)[0].tolist()
            for i in r.sample(at, min(25, len(at))):
                x = build(ev.e, p, i, n.percent)
                got = c.table.con.execute(x.sql).fetchall()
                assert got and got[0][0] is not None, x.sql
                assert got[0][0] == pytest.approx(x.value, rel=1e-9, abs=1e-9), x.sql
                if x.kind not in ("min", "max", "growth", "change", "percent", "share", "top"):
                    rows = c.table.con.execute(f"SELECT count(*) FROM ({x.rows_sql})").fetchone()[0]
                    assert rows >= x.rows, x.rows_sql
                assert x.says and same_rows(ev.e, p, i)
                seen[AGGS[agg]] = seen.get(AGGS[agg], 0) + 1
    wanted = set(AGGS) - ({"value"} if which == "orders" else set())
    assert wanted <= set(seen), f"never tried: {wanted - set(seen)}"


@pytest.mark.parametrize("dialect, says", [("tsql", "[amount]"), ("postgres", '"amount"'), ("mysql", "`amount`"), ("bigquery", "`amount`")])
def test_other_dialects(orders, dialect, says):
    pytest.importorskip("sqlglot")
    x = orders.find("Total sales were $1.1 million", "$1.1 million").best
    assert says in x.to(dialect)
