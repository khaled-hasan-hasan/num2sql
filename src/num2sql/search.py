"""Try every plausible query on a table and keep the ones that could have produced a number.

Rows are coded as small integers, so a GROUP BY is one ``bincount``. Counting,
adding, averaging, percentages, distinct counts and single values are tried with
no filter, with each filter alone, with pairs of filters, and with three filters
when the sentence names them all. When the words ask for it, two columns are
compared (spent against budget, revenue per customer) and the largest groups are
added up (the top 10 customers).
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .table import Dim, Measure, Table
from .words import split, stem

AGGS = ("count", "percent", "sum", "avg", "min", "max", "median", "distinct", "share", "value", "growth", "change",
        "ratio", "gap", "top")
COUNT, PERCENT, SUM, AVG, MIN, MAX, MEDIAN, DISTINCT, SHARE, VALUE, GROWTH, CHANGE, RATIO, GAP, TOP = range(15)
#: these give 0.125 when the column holds 0.125, although the text says 12.5%
IN_HUNDREDTHS = (AVG, MIN, MAX, MEDIAN, VALUE)
#: what a percentage is a percentage of: all rows, rows where the column is filled in, or rows that meet the other filters
ALL_ROWS, FILLED, OF_FIRST, OF_SECOND, OF_REST = range(5)
#: what a growth rate compares (kept in the same column as the above)
G_SUM, G_AVG, G_COUNT = range(3)
LAST_YEAR = 4  #: added to the above: the same month a year earlier instead of the month before
COLUMNS = ("agg", "measure", "d1", "v1", "d2", "v2", "d3", "v3", "base", "value", "rows")


@dataclass
class Pool:
    """Candidate queries as columns, one row per query.

    For a ratio or a gap, ``measure`` and ``base`` are the two things that are compared:
    -1 is the number of rows, a small number the total of a measure, and anything from
    ``len(measures)`` up the number of different values of a dimension. For a top,
    ``base`` is the dimension, ``v1`` how many groups, and ``v2`` is 1 to leave out empty ones.
    """

    agg: list = field(default_factory=list)
    measure: list = field(default_factory=list)  #: index of a measure, or of a column for distinct
    d1: list = field(default_factory=list)
    v1: list = field(default_factory=list)
    d2: list = field(default_factory=list)
    v2: list = field(default_factory=list)
    d3: list = field(default_factory=list)
    v3: list = field(default_factory=list)
    base: list = field(default_factory=list)
    value: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    around: int = 0  #: how many of all the queries tried gave something between half and twice the number

    def add(self, agg, value, rows, measure=-1, d1=-1, v1=-1, d2=-1, v2=-1, d3=-1, v3=-1, base=ALL_ROWS):
        """Add a block of queries. Anything that is not an array is the same for the whole block."""
        value = np.atleast_1d(np.asarray(value, float))
        self.value.append(value)
        for column, x in ((self.agg, agg), (self.measure, measure), (self.d1, d1), (self.v1, v1), (self.d2, d2),
                          (self.v2, v2), (self.d3, d3), (self.v3, v3), (self.base, base), (self.rows, rows)):
            column.append(x)

    def done(self) -> Pool:
        sizes = [len(v) for v in self.value]
        for name in (c for c in COLUMNS if c != "value"):
            x = [np.asarray(v) if hasattr(v, "__len__") else np.full(n, v) for v, n in zip(getattr(self, name), sizes)]
            setattr(self, name, np.concatenate(x) if x else np.zeros(0, int))
        self.value = np.concatenate(self.value) if self.value else np.zeros(0)
        ok = np.isfinite(self.value)
        return self.take(ok) if not ok.all() else self

    def take(self, keep) -> Pool:
        p = Pool()
        for name in COLUMNS:
            setattr(p, name, getattr(self, name)[keep])
        return p

    def __len__(self):
        return len(self.value)

    def filters(self, i: int) -> list[tuple[int, int]]:
        """The filters of query ``i`` as (dimension, value)."""
        return [(int(d), int(v)) for d, v in ((self.d1[i], self.v1[i]), (self.d2[i], self.v2[i]), (self.d3[i], self.v3[i])) if d >= 0]

    def seen(self, number: float, minus: bool = False, way: int = 0) -> np.ndarray:
        """Results the way people write them: "refunds of $90" may be stored as -90, and "fell 5%" is a change of -5%.

        ``way`` is 1 when the sentence says up, -1 when it says down, and 0 when it says neither or both."""
        if number < 0:
            return self.value
        grew = (self.agg == GROWTH) | (self.agg == CHANGE)
        v = np.where(minus | grew | (self.agg == GAP), np.abs(self.value), self.value)
        return np.where(grew, way * self.value, v) if way else v


def period_before(d: Dim, v: int, base: int) -> int:
    """The month, quarter or year that value ``v`` is compared with."""
    return d.values.index(f"{int(d.values[v][:4]) - 1}{d.values[v][4:]}") if base >= LAST_YEAR else v - 1


def grouped(codes: np.ndarray, n: int, x: np.ndarray):
    """Count, sum, min, max and median of ``x`` for each code."""
    ok = (codes >= 0) & ~np.isnan(x)
    c, v = codes[ok], x[ok]
    cnt = np.bincount(c, minlength=n)
    total = np.bincount(c, weights=v, minlength=n)
    order = np.lexsort((v, c))
    v = v[order]
    end = np.cumsum(cnt)
    start = end - cnt
    out = np.full((3, n), np.nan)
    g = np.nonzero(cnt)[0]
    out[0, g], out[1, g] = v[start[g]], v[end[g] - 1]
    out[2, g] = (v[start[g] + (cnt[g] - 1) // 2] + v[start[g] + cnt[g] // 2]) / 2
    return cnt, total, *out


def whole(x: np.ndarray) -> float:
    total, below = float(np.nansum(x)), float(-np.nansum(np.minimum(x, 0)))
    return total if below <= 0.2 * (total + below) else 0.0


class Engine:
    """Everything that can be worked out before a number is known."""

    max_seconds_pairs = 1.5

    def __init__(self, table: Table):
        self.t = table
        self.dims, self.measures = table.dims, table.measures
        self.cols = list(table.kinds)
        self.filled = [d.filled for d in self.dims]
        self._one: Pool | None = None
        words = [stem(w) for w in split(table.name)]
        named = {stem(w) for c in self.cols for w in split(c)}
        named |= {stem(w) for d in self.dims if d.part == "" and d.n <= 60 for v in d.values for w in split(str(v))}
        #: what one row is, when the table is named after it: in "orders", the word "orders" points at no column or value
        self.noun = words[0] if len(words) == 1 and words[0] not in named else ""
        self.names: dict[tuple[str, str], int] = {}  #: ranges seen in this report, so that two sentences can share one
        #: totals for "share of the total", only where little is negative, such as refunds among sales
        self.whole = [whole(m.data) if not m.label else 0.0 for m in self.measures]
        self.sums: dict[tuple[int, int], np.ndarray] = {}
        self.fulls: dict[tuple[int, int], np.ndarray] = {}
        self.unique = [d.n > 0.98 * max(1, f) and d.n > 60 for d, f in zip(self.dims, self.filled)]

    def extend(self, extra: list[Dim]) -> Engine:
        """The same engine with a few more filters, for one sentence."""
        if not extra:
            return self
        e = copy(self)
        base = self.one()
        e.dims, e.sums, e.fulls = self.dims + extra, dict(self.sums), dict(self.fulls)
        e.filled = [d.filled for d in e.dims]
        e.unique = self.unique + [False] * len(extra)
        p = Pool()
        for k in range(len(self.dims), len(e.dims)):
            e._filter(p, k)
        e._one = join([base, p.done()])
        return e

    # ---------------------------------------------------- no filter, one filter

    def one(self) -> Pool:
        """All queries with at most one filter. Worked out once per table."""
        if self._one is None:
            p, t = Pool(), self.t
            p.add(COUNT, t.n, t.n)
            for j, m in enumerate(self.measures):
                x = m.data[~np.isnan(m.data)]
                if len(x):
                    got = [(SUM, x.sum()), (AVG, x.mean()), (MEDIAN, np.median(x))] * (not m.label) + [(MIN, x.min()), (MAX, x.max())]
                    p.add([a for a, _ in got], [v for _, v in got], len(x), j)
            for k, d in enumerate(self.dims):
                if d.part in ("", "year", "year-month", "day") and d.n > 1 and not (d.n == t.n and d.part == ""):
                    p.add(DISTINCT, d.n, self.filled[k], self.cols.index(d.col))
                if self.filled[k] < t.n:
                    p.add(COUNT, self.filled[k], self.filled[k], self.cols.index(d.col))
            listed = {d.col for d in self.dims}
            for m in self.measures:
                if m.label and m.col not in listed:
                    x = m.data[~np.isnan(m.data)]
                    many = len(np.unique(x))
                    if 1 < many < len(x):
                        p.add(DISTINCT, many, len(x), self.cols.index(m.col))
            for k in range(len(self.dims)):
                self._filter(p, k)
            self._one = p.done()
        return self._one

    def _filter(self, p: Pool, k: int) -> None:
        d, n = self.dims[k], self.t.n
        i = np.arange(d.n)
        p.add(COUNT, d.counts, d.counts, d1=k, v1=i)
        p.add(PERCENT, 100 * d.counts / n, d.counts, d1=k, v1=i, base=ALL_ROWS)
        if self.filled[k] < n:
            p.add(PERCENT, 100 * d.counts / self.filled[k], d.counts, d1=k, v1=i, base=FILLED)
        for j, m in enumerate(self.measures):
            if m.col != d.col or d.part == "range":
                self._measures(p, d.codes, d.n, j, m, d1=k, v1=i)

    def total(self, k: int, j: int) -> np.ndarray:
        """Sum of measure ``j`` for each value of dimension ``k``."""
        if (k, j) not in self.sums:
            d, x = self.dims[k], self.measures[j].data
            ok = (d.codes >= 0) & ~np.isnan(x)
            self.sums[k, j] = np.bincount(d.codes[ok], weights=x[ok], minlength=d.n)
        return self.sums[k, j]

    def count(self, k: int, j: int) -> np.ndarray:
        """How many rows of each value of dimension ``k`` have measure ``j`` filled in."""
        if (k, j) not in self.fulls:
            c = self.dims[k].codes
            self.fulls[k, j] = np.bincount(c[(c >= 0) & ~np.isnan(self.measures[j].data)], minlength=self.dims[k].n)
        return self.fulls[k, j]

    def _measures(self, p: Pool, codes, n, j, m: Measure, rows=None, **at):
        x = m.data if rows is None else m.data[rows]
        cnt, total, lo, hi, mid = grouped(codes, n, x)
        many = cnt > 1
        pick = lambda keep: {a: (v[keep] if isinstance(v, np.ndarray) else v) for a, v in at.items()}
        one = cnt == 1
        if one.any():
            p.add(VALUE, total[one], 1, j, **pick(one))
        if many.any():
            w = pick(many)
            for agg, v in ((SUM, total), (AVG, total / np.maximum(cnt, 1)), (MIN, lo), (MAX, hi), (MEDIAN, mid)):
                if not m.label or agg in (MIN, MAX):
                    p.add(agg, v[many], cnt[many], j, **w)
        some = cnt > 0
        if self.whole[j] > 0 and some.any():
            p.add(SHARE, 100 * total[some] / self.whole[j], cnt[some], j, **pick(some))
        if rows is not None and self.whole[j] > 0 and some.any():  # share of a part: online sales as a % of Cairo sales
            inside, across = np.nansum(x), self.total(at["d2"], j)
            if inside > 0:
                p.add(SHARE, 100 * total[some] / inside, cnt[some], j, **pick(some), base=OF_FIRST)
            good = some & (across > 0)
            p.add(SHARE, 100 * total[good] / across[good], cnt[good], j, **pick(good), base=OF_SECOND)

    # ------------------------------------------------------------- two filters

    def two(self, first: list[tuple[int, int]], measures: list[int], second: list[int]) -> Pool:
        """Queries with a pair of filters, where the first one is given."""
        p = Pool()
        for k, i in first:
            d = self.dims[k]
            rows = np.nonzero(d.codes == i)[0]
            if len(rows) < 2:
                continue
            for k2 in second:
                e = self.dims[k2]
                if e.col == d.col and (not (e.part and d.part) or {"range", "any", "empty"} & {e.part, d.part}) or k2 == k:
                    continue
                c = e.codes[rows]
                cnt = np.bincount(c[c >= 0], minlength=e.n)
                g = np.nonzero((cnt > 0) & (cnt < len(rows)))[0]
                if not len(g):
                    continue
                at = dict(d1=k, v1=i, d2=k2, v2=g)
                p.add(COUNT, cnt[g], cnt[g], **at)
                p.add(PERCENT, 100 * cnt[g] / len(rows), cnt[g], **at, base=OF_FIRST)
                p.add(PERCENT, 100 * cnt[g] / e.counts[g], cnt[g], **at, base=OF_SECOND)
                p.add(PERCENT, 100 * cnt[g] / self.t.n, cnt[g], **at, base=ALL_ROWS)
                for j in measures:
                    m = self.measures[j]
                    if m.col not in (d.col, e.col):
                        self._measures(p, c, e.n, j, m, rows, d1=k, v1=i, d2=k2, v2=np.arange(e.n))
        return p.done()

    # ----------------------------------- filters that the sentence itself names

    def apart(self, fs: list[tuple[int, int]]) -> bool:
        """One filter per column, except that "Q4 2011" is a year and a quarter."""
        ds = [self.dims[k] for k, _ in fs]
        return all(a.col != b.col or {a.part, b.part} == {"year", "quarter"} for a, b in combinations(ds, 2))

    def named(self, first: list[tuple[int, int]], sizes=(2, 3)):
        """Rows that meet two or three of the given filters, where every filter leaves something out."""
        masks = [self.dims[k].codes == i for k, i in first]
        for n in sizes:
            for which in combinations(range(len(first)), n):
                fs = [first[w] for w in which]
                if self.apart(fs):
                    hit = np.logical_and.reduce([masks[w] for w in which])
                    size = int(hit.sum())
                    rest = [np.logical_and.reduce([masks[w] for w in which if w != x]) for x in which]
                    if size and all(r.sum() > size for r in rest):
                        yield fs, np.nonzero(hit)[0], rest

    def three(self, first: list[tuple[int, int]], measures: list[int]) -> Pool:
        """Queries with three filters."""
        p = Pool()
        for fs, rows, rest in self.named(sorted(first), (3,)):
            at = {f"{x}{n + 1}": f[y] for n, f in enumerate(fs) for x, y in (("d", 0), ("v", 1))}
            p.add(COUNT, len(rows), len(rows), **at)
            cols = {self.dims[k].col for k, _ in fs}
            ms = [j for j in measures if self.measures[j].col not in cols]
            for j in ms:
                m = self.measures[j]
                x = m.data[rows]
                x = x[~np.isnan(x)]
                if len(x) == 1:
                    p.add(VALUE, x[0], 1, j, **at)
                elif len(x):
                    got = [(SUM, x.sum()), (AVG, x.mean()), (MEDIAN, np.median(x))] * (not m.label) + [(MIN, x.min()), (MAX, x.max())]
                    p.add([a for a, _ in got], [v for _, v in got], len(x), j, **at)
            for last in range(3):  # one filter as a share of the rows that meet the other two
                order = [f for n, f in enumerate(fs) if n != last] + [fs[last]]
                at = {f"{x}{n + 1}": f[y] for n, f in enumerate(order) for x, y in (("d", 0), ("v", 1))}
                p.add(PERCENT, 100 * len(rows) / rest[last].sum(), len(rows), **at, base=OF_REST)
                for j in ms:
                    x = self.measures[j].data
                    if self.whole[j] > 0 and np.nansum(x[rest[last]]) > 0:
                        p.add(SHARE, 100 * np.nansum(x[rows]) / np.nansum(x[rest[last]]), len(rows), j, **at, base=OF_REST)
        return p.done()

    # -------------------------------------------- two columns, the largest groups

    def compare(self, first: list[tuple[int, int]], pairs: list[tuple[int, int]], percent: bool, gap: bool, sign: int) -> Pool:
        """Two totals: one as a share of the other or per unit of the other, and the difference between them."""
        p, js = Pool(), sorted({j for ab in pairs for j in ab})

        def add(total, count, rows, **at):
            for a, b in pairs:
                ok = (count[a] > 0) & (count[b] > 0) & (total[b] != 0)
                x, y = total[a][ok], total[b][ok]
                where = {k: v[ok] if isinstance(v, np.ndarray) else v for k, v in at.items()}
                p.add(RATIO, (100 if percent else 1) * x / y, rows[ok], a, base=b, **where)
                if gap:
                    d = 100 * (x / y - 1) if percent else x - y
                    keep = (d != 0) & ((np.sign(d) == sign) | (sign == 0) if percent else d > 0)
                    where = {k: v[keep] if isinstance(v, np.ndarray) else v for k, v in where.items()}
                    p.add(GAP, d[keep], rows[ok][keep], a, base=b, **where)

        def of(rows):
            xs = {j: self.measures[j].data[rows] for j in js}
            return {j: np.array([np.nansum(x)]) for j, x in xs.items()}, {j: np.array([np.sum(~np.isnan(x))]) for j, x in xs.items()}

        add(*of(slice(None)), np.array([self.t.n]))
        for k, d in enumerate(self.dims):
            if d.n > 1 and d.n <= 5000:
                add({j: self.total(k, j) for j in js}, {j: self.count(k, j) for j in js}, d.counts, d1=k, v1=np.arange(d.n))
        periods = [k for k, d in enumerate(self.dims) if d.part in ("year", "quarter", "month", "year-month") or self.year(k)]
        for k1, i in first[:4]:  # "overtime was 68% over budget": in which year?
            rows = np.nonzero(self.dims[k1].codes == i)[0]
            for k in periods:
                d, c = self.dims[k], self.dims[k].codes[rows]
                if d.col != self.dims[k1].col and len(rows) > 1:
                    xs = {j: np.where(c >= 0, self.measures[j].data[rows], np.nan) for j in js}
                    full = {j: ~np.isnan(x) for j, x in xs.items()}
                    at = dict(d1=k1, v1=i, d2=k, v2=np.arange(d.n)) if k1 < k else dict(d1=k, v1=np.arange(d.n), d2=k1, v2=i)
                    add({j: np.bincount(c[full[j]], weights=xs[j][full[j]], minlength=d.n) for j in js},
                        {j: np.bincount(c[full[j]], minlength=d.n) for j in js}, np.bincount(c[c >= 0], minlength=d.n), **at)
        for fs, rows, _ in self.named(sorted(first)):
            add(*of(rows), np.array([len(rows)]), **{f"{x}{n + 1}": f[y] for n, f in enumerate(fs) for x, y in (("d", 0), ("v", 1))})
        return p.done()

    def per(self, first: list[tuple[int, int]], measures: list[int], things: list[int], units: list[int]) -> Pool:
        """Rows, totals and different values per different value: orders per customer, revenue per day."""
        p, m = Pool(), len(self.measures)
        spots = [((), slice(None))] + [((f,), np.nonzero(self.dims[f[0]].codes == f[1])[0]) for f in sorted(first)]
        for fs, rows in spots + [(fs, rows) for fs, rows, _ in self.named(sorted(first), (2,))]:
            at = {f"{x}{n + 1}": f[y] for n, f in enumerate(fs) for x, y in (("d", 0), ("v", 1))}
            cols = {self.dims[k].col for k, _ in fs}
            size = self.t.n if fs == () else len(rows)
            many = {k: int(np.count_nonzero(np.bincount(c[c >= 0]))) for k in {*things, *units} if self.dims[k].col not in cols
                    for c in (self.dims[k].codes[rows],)}
            for u in units:
                if many.get(u, 0) > 1:
                    top = [(-1, size)] + [(m + k, many[k]) for k in things if k != u and many.get(k, 0) > 1]
                    top += [(j, np.nansum(self.measures[j].data[rows])) for j in measures if self.measures[j].col not in cols]
                    p.add(RATIO, [v / many[u] for _, v in top], size, [c for c, _ in top], base=m + u, **at)
        return p.done()

    def top(self, k: int, share: bool, measures: list[int], percent: bool) -> Pool:
        """The ``k`` largest groups added up (or the largest ``k`` percent of all groups)."""
        p = Pool()
        for i, d in enumerate(self.dims):
            many = max(1, round(d.n * k / 100)) if share else k
            if d.part != "" or not 1 <= many < d.n:
                continue
            for j in [-1, *measures]:
                if j >= 0 and self.measures[j].col == d.col:
                    continue
                v = d.counts.astype(float) if j < 0 else self.total(i, j)
                best = np.sort(v)[::-1][:many].sum()
                whole = self.t.n if j < 0 else self.whole[j]
                if not percent:
                    p.add(TOP, best, many, j, v1=many, base=i)
                elif whole > 0:
                    p.add(TOP, 100 * best / whole, many, j, v1=many, base=i)
                    if self.filled[i] < self.t.n and v.sum() > 0:
                        p.add(TOP, 100 * best / v.sum(), many, j, v1=many, v2=1, base=i)
        return p.done()

    # ----------------------------------------------- different values, growth

    def distinct(self, first: list[tuple[int, int]], columns: list[int]) -> Pool:
        """How many different values of a column are left after a filter."""
        p = Pool()
        which = [k for k, d in enumerate(self.dims) if d.part in ("", "year") and d.n > 1 and self.cols.index(d.col) in columns]
        for k, i in first:
            rows = np.nonzero(self.dims[k].codes == i)[0]
            for k2 in which if len(rows) > 1 else ():
                e = self.dims[k2]
                if k2 != k and e.col != self.dims[k].col:
                    c = e.codes[rows]
                    c = c[c >= 0]
                    n = int(np.count_nonzero(np.bincount(c, minlength=e.n)))
                    if n < len(rows):  # one row per value is the same as counting rows
                        p.add(DISTINCT, n, len(c), self.cols.index(e.col), d1=k, v1=i)
        return p.done()

    def year(self, k: int) -> bool:
        """Is this a column with a year in it?"""
        d = self.dims[k]
        return d.part == "" and self.t.kinds[d.col] == "number" and d.n > 1 and d.values[0] >= 1500 and d.values[-1] <= 2200

    def growth(self, first: list[tuple[int, int]], measures: list[int], percent: bool) -> Pool:
        """Change from one period to the next, for all rows and for each filter in ``first``."""
        p = Pool()
        for k, d in enumerate(self.dims):
            if not (self.year(k) or d.part in ("year", "year-month")) or d.n < 2:
                continue
            back = [(np.arange(d.n) - 1, 0)]
            if d.part == "year-month":
                at = {v: i for i, v in enumerate(d.values)}
                back.append((np.array([at.get(f"{int(v[:4]) - 1}{v[4:]}", -1) for v in d.values]), LAST_YEAR))
            for k1, i in [(-1, -1), *first]:
                if k1 >= 0 and self.dims[k1].col == d.col:
                    continue
                rows = np.nonzero(self.dims[k1].codes == i)[0] if k1 >= 0 else slice(None)
                codes = d.codes[rows]
                cnt = np.bincount(codes[codes >= 0], minlength=d.n).astype(float)
                series = [(-1, G_COUNT, cnt)]
                for j in measures:
                    x = self.measures[j].data[rows]
                    ok = (codes >= 0) & ~np.isnan(x)
                    n = np.bincount(codes[ok], minlength=d.n)
                    s = np.bincount(codes[ok], weights=x[ok], minlength=d.n)
                    series += [(j, G_SUM, np.where(n > 0, s, np.nan)), (j, G_AVG, s / np.where(n > 0, n, np.nan))]
                for j, how, s in series:
                    for prev, plus in back:
                        with np.errstate(divide="ignore", invalid="ignore"):
                            was = np.where(prev >= 0, s[prev], np.nan)
                            v = 100 * (s / was - 1) if percent else s - was
                        ok = np.isfinite(v) & (v != 0)
                        if ok.any():
                            p.add(GROWTH if percent else CHANGE, v[ok], cnt[ok], j, d1=k, v1=np.nonzero(ok)[0], d2=k1, v2=i, base=how + plus)
        return p.done()


def join(ps: list[Pool]) -> Pool:
    p = Pool()
    for name in COLUMNS:
        setattr(p, name, np.concatenate([getattr(x, name) for x in ps]))
    return p
