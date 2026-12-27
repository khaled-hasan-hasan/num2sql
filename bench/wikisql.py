"""Questions people wrote about Wikipedia tables, each with the right SQL (WikiSQL, Zhong et al. 2017).

We give num2sql the question and the answer, and ask for the query.

python wikisql.py lessons        3,000 training questions to learn from, one in eight with a wrong number; kept in work/
python wikisql.py dev            600 development questions, for looking at mistakes
python wikisql.py test [skip]    1,000 test questions, after skipping some
"""

import csv
import os
import pickle
import random
import sys
import tempfile
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import claims  # noqa: E402
import duckdb  # noqa: E402
import numpy as np  # noqa: E402

from num2sql import Checker  # noqa: E402
from num2sql import search as S  # noqa: E402
from num2sql.context import Context  # noqa: E402
from num2sql.rank import FEATURES, Evidence, features, pool, softmax, weights  # noqa: E402
from num2sql.report import exact  # noqa: E402
from num2sql.verdict import judge, ranking  # noqa: E402

AGG = ["value", "max", "min", "count", "sum", "avg"]
SAME = {"value": (S.VALUE, S.SUM, S.AVG, S.MIN, S.MAX), "max": (S.MAX, S.VALUE), "min": (S.MIN, S.VALUE),
        "sum": (S.SUM, S.VALUE), "avg": (S.AVG, S.VALUE)}
CPUS = int(os.environ.get("CPUS", os.cpu_count() or 1))


def number(x) -> float | None:
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def answer(rows, sql) -> tuple[float | None, np.ndarray]:
    """Value and rows of the right query, with the comparison rules of the official scorer."""
    keep, c = np.ones(len(rows), bool), sql["conds"]
    for col, op, v in zip(c["column_index"], c["operator_index"], c["condition"]):
        x, xs = number(v), [number(r[col]) for r in rows]
        if op == 0:
            keep &= [str(r[col]).strip().lower() == str(v).strip().lower() or x is not None and y == x for r, y in zip(rows, xs)]
        else:
            keep &= [y is not None and x is not None and (y > x if op == 1 else y < x) for y in xs]
    agg = AGG[sql["agg"]]
    if agg == "count":
        return float(keep.sum()), keep
    xs = [number(r[sql["sel"]]) for r, k in zip(rows, keep) if k and str(r[sql["sel"]]).strip()]
    if not xs or None in xs or (agg == "value" and len(xs) != 1):
        return None, keep
    return float({"value": xs[0], "max": max(xs), "min": min(xs), "sum": sum(xs), "avg": sum(xs) / len(xs)}[agg]), keep


def questions(part: str) -> list[tuple]:
    """Every question of a split whose answer is a number."""
    path = os.path.join(claims.DATA, "wikisql", part + ".parquet")
    got = duckdb.connect().execute('SELECT question, "table".header, "table".rows, sql FROM read_parquet(?)', [path]).fetchall()
    out = []
    for q, header, rows, sql in got:
        value, keep = answer(rows, sql)
        if value is not None and keep.any():
            out.append((q, header, rows, sql, value, keep))
    print(f"{part}: {len(got):,} questions, {len(out):,} have a number as the answer")
    return out


def load(header, rows) -> tuple[Checker, list[str]]:
    names = []
    for i, h in enumerate(header):
        h = h.strip() or "column"
        names.append(h if h not in names else f"{h} {i}")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "data.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([names, *rows])
        return Checker(path), names


def look(item, said: float | None = None):
    """What num2sql considers for one question, and which candidates are right. ``said`` is a wrong number to look for."""
    question, header, rows, sql, value, keep = item
    c, names = load(header, rows)
    t, col, agg = c.table, names[sql["sel"]], AGG[sql["agg"]]
    if t.n != len(rows):
        return None
    n, s = exact(round(value if said is None else said, 2)), question.strip().rstrip("?") + " "
    n.start = n.end = len(s)
    ev = Evidence(c.engine, Context(s, len(s), len(s), "", c.engine.noun))
    e, p = ev.e, pool(ev, n)

    def right(i):
        mask, a = np.ones(t.n, bool), p.agg[i]
        for d, v in p.filters(i):
            mask &= e.dims[d].codes == v
        if agg == "count":
            same = a == S.COUNT and p.measure[i] < 0 or a == S.DISTINCT and e.cols[p.measure[i]] == col and p.value[i] == value
            return same and np.array_equal(mask, keep)
        if a not in SAME[agg] or e.measures[p.measure[i]].col != col:
            return False
        has = ~np.isnan(e.measures[p.measure[i]].data)
        return np.array_equal(mask & has, keep & has)

    y = np.array([abs(v - value) <= 1e-6 * max(1, abs(value)) and right(i) for i, v in enumerate(p.value)], bool)
    return ev, p, n, features(ev, p, n), y


def score(item) -> tuple:
    got, sql = look(item), item[3]
    hard = len(sql["conds"]["column_index"]) > 2 or any(sql["conds"]["operator_index"])
    if got is None:
        return AGG[sql["agg"]], hard, 0, "none", False, item[0]
    ev, p, n, X, y = got
    s = X @ weights("alone")
    v = judge(ev, p, X, s, n)
    place = next((i + 1 for i, (j, _) in enumerate(ranking(ev, p, softmax(s))) if y[j]), 0)
    return AGG[sql["agg"]], hard, place, v.name, bool(y[v.ranked[0][0]]), item[0]


def test(part: str, skip: int, n: int) -> None:
    items = questions(part)
    random.Random(1).shuffle(items)
    with ProcessPoolExecutor(CPUS) as ex:
        got = list(ex.map(score, items[skip : skip + n], chunksize=10))
    print(f"questions {skip + 1:,} to {skip + len(got):,} after shuffling with seed 1")
    groups = [("all", got), ('up to 2 conditions, all "="', [r for r in got if not r[1]])]
    groups += [("   " + a, [r for r in groups[1][1] if r[0] == a]) for a in AGG] + [("3 or 4 conditions, or < and >", [r for r in got if r[1]])]
    for name, xs in groups:
        print(f"  {name:32}{len(xs):5}  " + "  ".join(f"top-{k} {100 * np.mean([0 < r[2] <= k for r in xs]):5.1f}%" for k in (1, 3, 5)))
    for v in ("found", "unsure", "differs", "none"):
        xs = [r for r in got if r[3] == v]
        print(f"  says {v:8}{len(xs):5} times" + (f", first query right in {100 * np.mean([r[4] for r in xs]):.1f}%" if xs else ""))
    if "-v" in sys.argv:
        for r in got:
            if r[3] == "found" and not r[4] or r[3] == "differs":
                print("   ", r[3], "|", r[5])


# ------------------------------------------------------------------- lessons


def slip(v: float, item, r: random.Random) -> float | None:
    """The mistakes people and language models make: another row, another rounding, a slip of the pen."""
    column = [x for x in (number(row[item[3]["sel"]]) for row in item[2]) if x is not None]
    kind = r.random()
    if kind < 0.35 and column:
        w = r.choice(column)
    elif kind < 0.6:
        w = v + r.choice([-2, -1, 1, 2]) * 10 ** max(0, len(str(int(abs(v)))) - r.choice([1, 2, 3]))
    elif kind < 0.8:
        s = list(str(v if v != int(v) else int(v)))
        s[r.choice([i for i, c in enumerate(s) if c.isdigit()])] = str(r.randrange(10))
        w = float("".join(s))
    else:
        w = v * r.choice([0.9, 0.95, 1.05, 1.1, 1.5, 2, 0.5])
        w = round(w, 0 if abs(w) > 10 else 1)
    return None if abs(w - v) < 1e-9 else w


def lesson(task) -> dict | None:
    item, said = task
    got = look(item, said)
    if got is None or not got[4].any():
        return None
    _, _, _, X, y = got
    f = {k: X[:, FEATURES.index(k)] for k in ("fits", "cover", "lonely")}  # all that fit, the best by words, and some at random
    keep = y | (f["fits"] > 0) | (np.random.RandomState(0).rand(len(y)) < 400 / max(1, len(y)))
    keep[np.argsort(f["lonely"] - f["cover"], kind="stable")[:300]] = True
    return {"X": X[keep], "y": y[keep], "wrong": said is not None}


def lessons(n: int = 3000) -> None:
    items, r = questions("train"), random.Random(5)
    r.shuffle(items)
    todo = [(x, slip(x[4], x, r) if r.random() < 0.125 else None) for x in items[:n]]
    with ProcessPoolExecutor(CPUS) as ex:
        got = [x for x in ex.map(lesson, todo, chunksize=20) if x]
    os.makedirs(claims.WORK, exist_ok=True)
    with open(os.path.join(claims.WORK, "questions.pkl"), "wb") as f:
        pickle.dump(got, f)
    print(len(got), "of", n, "used,", sum(x["wrong"] for x in got), "of them with a wrong number")


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "lessons":
        lessons()
    elif sys.argv[1] == "dev":
        test("dev", 0, 600)
    else:
        test("test", int(sys.argv[2]) if len(sys.argv) > 2 else 0, 1000)
    print(f"{time.time() - t0:.0f} s", file=sys.stderr)
