"""The 392 published claims (AggChecker, SIGMOD 2019, as released with CEDAR, VLDB 2025).

Each claim is a number in a real article, with the query the authors of the data
set agreed on. ``truth()`` turns that query into row masks, so a query can be
compared by what it selects instead of by how it is spelled.
"""

import csv
import functools
import glob
import html
import io
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from num2sql import search as S  # noqa: E402
from num2sql.numbers import Number, parse  # noqa: E402
from num2sql.table import Table, q  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("NUM2SQL_DATA", os.path.join(HERE, "data"))
WORK = os.environ.get("NUM2SQL_WORK", os.path.join(HERE, "work"))
ROOT = os.path.join(DATA, "CEDAR", "data", "AggChecker", "")
MARK = re.compile(r"\{@claim@:@(.*?)@\}", re.S)
SENTENCE = re.compile(r"(?<=[.!?])[\"”’)]*\s+(?=[A-Z\"“‘(])")


def rows() -> list[dict]:
    with open(ROOT + "claims.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(io.StringIO(f.read(), newline="")))


def file(folder: str, ending: str) -> str:
    found = glob.glob(f"{ROOT}*/{folder}/{folder}{ending}")
    return found[0] if found else ""


@functools.lru_cache(None)
def table(folder: str) -> Table:
    return Table.load(file(folder, ".csv"))


# ------------------------------------------------------------------ the claim


def claim(r: dict) -> tuple[str, Number | None, str]:
    """The sentence as it was printed, the number in it, and what a reader has read before it."""
    s = r["Sentence"]
    m = MARK.search(s)
    left, right = (MARK.sub(lambda k: k[1], x) for x in (s[: m.start()], s[m.end():]))
    sentence, start, end = left + m[1] + right, len(left), len(left) + len(m[1])
    try:
        n = parse(m[1])
    except ValueError:
        return sentence, None, ""
    n.start, n.end = start, end
    n.percent = n.percent or bool(re.match(r"\s*(%|percent|per cent)", sentence[end:]))
    if not n.currency and sentence[:start].rstrip().endswith(("$", "£", "€")):
        n.currency = "$"
    return sentence, n, before(r["Folder"], sentence)


@functools.lru_cache(None)
def article(folder: str) -> str:
    """The article as a reader sees it. The released file carries the answers in its markup: only the printed number is kept."""
    path = file(folder, "-refined.txt")
    if not path:
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        s = f.read()
    s = re.sub(r"\{@(?:(?!\{@).)*?@:@((?:(?!@:@|@\}).)*)@\}", r"\1", s, flags=re.S)
    s = re.sub(r"\{@statistic(.*?)\}", r"\1", s)
    assert "{@" not in s, folder
    return html.unescape(s)


def squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def before(folder: str, sentence: str) -> str:
    """Title, nearest headline, start of the paragraph and the sentence before."""
    paragraphs = [x.strip() for x in re.split(r"\n\s*\n|\n(?=<h)|(?<=>)\n", article(folder)) if x.strip()]
    key = squash(sentence)[:60]
    title = next((re.sub("<.*?>", "", p) for p in paragraphs if p.startswith("<h1")), "")
    head = ""
    for p in paragraphs:
        if p.startswith("<h"):
            head = re.sub("<.*?>", "", p)
        elif key and key in squash(p):
            parts = SENTENCE.split(p)
            k = next((i for i, x in enumerate(parts) if key[:40] in squash(x)), 0)
            return " . ".join(dict.fromkeys([title, head, parts[0] if k > 1 else "", parts[k - 1] if k else ""]))
    return title


# ------------------------------------------------------------------ the answer


def norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def column(t: Table, name: str) -> str | None:
    """The table's column for a name in the published query."""
    k, names = norm(name), list(t.kinds)
    hit = [c for c in names if norm(c) == k]
    hit = hit or [c for c in names if norm(c).startswith(k) or k.startswith(norm(c)) and len(norm(c)) > 3]
    return hit[0] if hit else None


def rows_with(t: Table, name: str, value) -> np.ndarray | None:
    """Rows where the column has the published value. The release stores values in lower case."""
    c, v = column(t, name), str(value).strip()
    if c is None:
        return None

    def run(condition, x):
        got = t.con.execute(f"SELECT {condition} FROM {q(t.name)}", [x]).fetchnumpy()
        return np.ma.filled(next(iter(got.values())), False).astype(bool)

    hit = run(f"lower(trim(CAST({q(c)} AS VARCHAR))) = lower(?)", v)
    if not hit.any() and re.fullmatch(r"-?\d+(\.\d+)?", v):
        hit = run(f"TRY_CAST({q(c)} AS DOUBLE) = ?", float(v))
    if not hit.any() and re.match(r"\d{4}-\d\d-\d\d", v):
        hit = run(f"CAST(TRY_CAST({q(c)} AS TIMESTAMP) AS DATE) = CAST(? AS DATE)", v[:10])
    return hit


@functools.lru_cache(None)
def filled(folder: str, c: str) -> np.ndarray:
    t = table(folder)
    got = t.con.execute(f"SELECT {q(c)} IS NOT NULL FROM {q(t.name)}").fetchnumpy()
    return np.asarray(next(iter(got.values()))).astype(bool)


def truth(r: dict) -> tuple | str:
    """(kind, column, rows, rows it is a percentage of, value) for a published query, or the reason why it cannot be mapped."""
    t, f, masks = table(r["Folder"]), r["AggFunction"], []
    for i in "12":
        name, value = r["PredicateColumn" + i], r["PredicateValue" + i]
        if name:
            m = rows_with(t, name, value)
            if m is None or not m.any():
                return f"nothing for {name[:40]} = {value[:40]}"
            masks.append(m)
    everything = np.ones(t.n, bool)
    mask = np.logical_and.reduce(masks) if masks else everything
    c = None if r["AggColumn"] in ("*", "") else column(t, r["AggColumn"])
    if c is None and r["AggColumn"] not in ("*", ""):
        return "no column " + r["AggColumn"]
    full = filled(r["Folder"], c) if c else everything
    if f == "COUNT":
        return "count", None, mask & full, None, float((mask & full).sum())
    if f == "PERCENTAGE":
        return "percent", None, mask & full, full, 100 * (mask & full).sum() / full.sum()
    if f == "CONDITIONAL":
        return "percent", None, mask, masks[0], 100 * mask.sum() / masks[0].sum()
    if f == "COUNT DISTINCT":
        got = t.con.execute(f"SELECT CAST({q(c)} AS VARCHAR) FROM {q(t.name)}").fetchnumpy()
        return "distinct", c, mask, None, float(len(set(np.ma.getdata(next(iter(got.values())))[mask & full])))
    data = next((m.data for m in t.measures if m.col == c), None)
    if data is None:
        return f"{c} is not a number here"
    return f.lower(), c, mask, None, float(np.nansum(data[mask]) if f == "SUM" else np.nanmean(data[mask]))


def right(folder: str, e: S.Engine, p: S.Pool, answer) -> np.ndarray:
    """Which candidates select the same rows and do the same thing to them as the published query?"""
    out = np.zeros(len(p), bool)
    if isinstance(answer, str):
        return out
    kind, col, rows_, base, value = answer
    everything = np.ones(e.t.n, bool)

    same_value = np.abs(p.value - value) <= 1e-6 * max(1, abs(value))
    for i in np.nonzero(same_value & (p.agg < S.GROWTH))[0]:
        a, masks = p.agg[i], [e.dims[d].codes == v for d, v in p.filters(i)]
        both = np.logical_and.reduce(masks) if masks else everything
        if kind == "count":
            if a == S.COUNT and p.measure[i] >= 0:
                both = both & filled(folder, e.cols[p.measure[i]])
            out[i] = a == S.COUNT and np.array_equal(both, rows_)
        elif kind == "percent":
            if a == S.PERCENT and np.array_equal(both, rows_):
                of = {S.ALL_ROWS: lambda: everything, S.FILLED: lambda: e.dims[p.d1[i]].codes >= 0, S.OF_FIRST: lambda: masks[0],
                      S.OF_SECOND: lambda: masks[1], S.OF_REST: lambda: masks[0] & masks[1]}
                out[i] = of[int(p.base[i])]().sum() == base.sum()
        elif kind == "distinct":
            if a == S.COUNT and p.measure[i] < 0:  # every row has its own value, so counting rows is the same
                out[i] = np.array_equal(both, rows_) and value == rows_.sum()
            else:
                out[i] = a == S.DISTINCT and e.cols[p.measure[i]] == col and np.array_equal(both, rows_)
        elif a in {"sum": (S.SUM, S.VALUE), "avg": (S.AVG, S.VALUE)}[kind] and e.measures[p.measure[i]].col == col:
            has = ~np.isnan(e.measures[p.measure[i]].data)
            out[i] = np.array_equal(both & has, rows_ & has)
    return out


if __name__ == "__main__":  # how many published queries give the published value on the published table?
    agree, other = 0, []
    for r in rows():
        got = truth(r)
        want = float(r["QueryValue"] or "nan")
        if not isinstance(got, str) and abs(got[4] - want) <= 1e-4 * max(1, abs(want)):
            agree += 1
        else:
            other.append((r["Folder"], r["AggFunction"], got if isinstance(got, str) else round(got[4], 3), want))
    print(agree, "of", len(rows()), "agree")
    for x in other:
        print("  ", *x)
