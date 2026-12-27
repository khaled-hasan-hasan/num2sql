"""Turn a candidate into SQL somebody can run, and into a sentence somebody can read."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .numbers import show
from .search import (
    AVG,
    CHANGE,
    COUNT,
    DISTINCT,
    FILLED,
    G_AVG,
    G_COUNT,
    GAP,
    GROWTH,
    IN_HUNDREDTHS,
    LAST_YEAR,
    MAX,
    MEDIAN,
    MIN,
    OF_FIRST,
    OF_REST,
    OF_SECOND,
    PERCENT,
    RATIO,
    SHARE,
    SUM,
    TOP,
    VALUE,
    Engine,
    Pool,
    period_before,
)
from .table import Dim, q

NAMES = {SUM: "sum", AVG: "avg", MIN: "min", MAX: "max", MEDIAN: "median"}
SAY = {SUM: "Total", AVG: "Average", MIN: "Lowest", MAX: "Highest", MEDIAN: "Median"}


@dataclass
class Query:
    """One query that could have produced a number."""

    sql: str
    says: str  #: the same thing in words
    value: float
    rows: int  #: how many rows it uses
    rows_sql: str = ""  #: the rows behind the number
    probability: float = 0.0
    fits: bool = False  #: does the value round to the number that was written?
    kind: str = ""
    column: str = ""
    filters: list[tuple[str, str]] = field(default_factory=list)
    assumes: list[str] = field(default_factory=list)  #: filters that the sentence does not mention
    percent: bool = False

    @property
    def shown(self) -> str:
        return show(self.value, self.percent)

    def to(self, dialect: str) -> str:
        """The SQL for another database: tsql, postgres, snowflake, bigquery, mysql, sqlite…"""
        try:
            import sqlglot
        except ImportError as e:  # pragma: no cover
            raise ImportError("other SQL dialects need: pip install 'num2sql[dialects]'") from e
        return sqlglot.transpile(self.sql, read="duckdb", write=dialect)[0]

    def as_dict(self) -> dict:
        return {"sql": self.sql, "says": self.says, "value": self.value, "rows_used": self.rows,
                "probability": round(self.probability, 3), "fits": bool(self.fits), "assumes": self.assumes}


def _where(conds: list[str]) -> str:
    return f" WHERE {' AND '.join(conds)}" if conds else ""


def _different(d: Dim) -> tuple[str, str]:
    """What to count to get the number of different values, and how to say it."""
    c = q(d.col)
    return {"year": (f"year({c})", "years"), "year-month": (f"strftime({c}, '%Y-%m')", "months"),
            "day": (f"CAST({c} AS DATE)", "days"), "quarter": (f"quarter({c})", "quarters"), "month": (f"month({c})", "months of the year")}.get(d.part, (c, f"different values of {d.col}"))


def _side(e: Engine, code: int) -> tuple[str, str]:
    """One of the two things in a ratio or a gap: SQL and words."""
    if code < 0:
        return "count(*)", "rows"
    if code < len(e.measures):
        return f"sum({e.measures[code].sql})", f"total {e.measures[code].col}"
    expr, words = _different(e.dims[code - len(e.measures)])
    return f"count(DISTINCT {expr})", words


def build(e: Engine, p: Pool, i: int, percent: bool = False) -> Query:
    """``percent`` is only needed for ratios, gaps and tops: is the number a percentage?"""
    t = e.t
    a, m, base, value = int(p.agg[i]), int(p.measure[i]), int(p.base[i]), float(p.value[i])
    pick = p.filters(i)
    conds = [t.where(e.dims[d], v) for d, v in pick]
    names = [(e.dims[d].col, t.label(e.dims[d], v)) for d, v in pick]
    is_ = [f"{c} is {v}" for c, v in names]
    src, where = f"FROM {q(t.name)}", _where(conds)
    said = f" where {' and '.join(is_)}" if is_ else ""
    rows, col = f"SELECT * {src}{where}", ""
    if a == COUNT:
        kind = "count"
        if m >= 0:
            col = e.cols[m]
            sql, says = f"SELECT count({q(col)}) {src}{where}", f"Rows where {col} is filled in"
        else:
            sql, says = f"SELECT count(*) {src}{where}", f"Rows{said}" if said else "All rows"
    elif a == DISTINCT:
        kind, col = "distinct", e.cols[m]
        # a date can be counted in years, months or days; a number of its own has no part
        d = next((d for d in e.dims if d.col == col and (d.n == int(value) if not conds else d.part in ("", "year"))), Dim(col))
        sql, says = f"SELECT count(DISTINCT {_different(d)[0]}) {src}{where}", f"Different values of {col}{said}"
    elif a in (PERCENT, SHARE):
        kind, percent = ("percent" if a == PERCENT else "share"), True
        c = e.measures[m].sql if a == SHARE else ""
        col = e.measures[m].col if a == SHARE else ""
        what = f"Share of total {col}" if a == SHARE else "Share of rows"
        if base in (OF_FIRST, OF_SECOND, OF_REST):
            h = {OF_FIRST: 1, OF_SECOND: 0, OF_REST: 2}[base]  # the filter that is the share of the others
            others = [k for k in range(len(pick)) if k != h]
            part, outer = conds[h], _where([conds[k] for k in others])
            said, among = f" where {is_[h]}", f", among rows where {' and '.join(is_[k] for k in others)}"
        elif base == FILLED:
            k = e.dims[pick[0][0]].col
            part, among, outer = conds[0], f", among rows where {k} is filled in", f" WHERE {q(k)} IS NOT NULL"
        else:
            part, among, outer = " AND ".join(conds), "", ""
        top = f"sum(CASE WHEN {part} THEN {c or 1} ELSE 0 END)"
        sql = f"SELECT 100.0 * {top} / {f'sum({c})' if c else 'count(*)'} {src}{outer}"
        says = f"{what}{said}{among}"
    elif a in (GROWTH, CHANGE):
        kind, percent = ("growth", True) if a == GROWTH else ("change", False)
        d, v = pick[0]
        dim, how = e.dims[d], base % LAST_YEAR
        prev = period_before(dim, v, base)
        col = e.measures[m].col if how != G_COUNT else ""
        fn, x = {G_AVG: "avg", G_COUNT: "count"}.get(how, "sum"), e.measures[m].sql if col else "1"
        now, was = (f"{fn}(CASE WHEN {t.where(dim, k)} THEN {x} END)" for k in (v, prev))
        sql = f"SELECT 100.0 * {now} / {was} - 100 {src}" if a == GROWTH else f"SELECT {now} - {was} {src}"
        sql += _where(conds[1:])
        what = f"{'average' if how == G_AVG else 'total'} {col}" if col else "the number of rows"
        says = f"Change in {what} from {t.label(dim, prev)} to {t.label(dim, v)}" + (f" where {is_[1]}" if is_[1:] else "")
        rows = f"SELECT * {src}{_where([f'({t.where(dim, v)} OR {t.where(dim, prev)})', *conds[1:]])}"
    elif a in (RATIO, GAP):
        kind = "ratio" if a == RATIO else "gap"
        (x, over), (y, under) = _side(e, m), _side(e, base)
        col, over = e.measures[m].col if 0 <= m < len(e.measures) else "", over[0].upper() + over[1:]
        if a == RATIO:
            sql = f"SELECT {100.0 if percent else 1.0} * {x} / {y} {src}{where}"
            says = f"{over} as a share of {under}{said}" if percent else f"{over} divided by {under}{said}"
        else:
            sql = f"SELECT 100.0 * {x} / {y} - 100 {src}{where}" if percent else f"SELECT {x} - {y} {src}{where}"
            says = f"{over} compared with {under}{said}" if percent else f"{over} minus {under}{said}"
    elif a == TOP:
        kind, d, many = "top", e.dims[base], int(p.v1[i])
        x, what = (f"sum({e.measures[m].sql})", f"total {e.measures[m].col}") if m >= 0 else ("count(*)", "rows")
        col, filled = e.measures[m].col if m >= 0 else "", f"WHERE {q(d.col)} IS NOT NULL"
        best = f"(SELECT {q(d.col)}, {x} AS v {src} {filled} GROUP BY {q(d.col)} ORDER BY v DESC NULLS LAST LIMIT {many}) AS best"
        whole = f"(SELECT {x} {src}{' ' + filled if p.v2[i] == 1 else ''})"
        sql = f"SELECT 100.0 * sum(v) / {whole} FROM {best}" if percent else f"SELECT sum(v) FROM {best}"
        says = f"The {many:,} largest values of {d.col}: " + (f"their share of {what}" if percent else f"{what}")
        says += f", among rows where {d.col} is filled in" if p.v2[i] == 1 else ""
        rows = f"SELECT * {src} WHERE {q(d.col)} IN (SELECT {q(d.col)} FROM {best})"
    else:
        col, c = e.measures[m].col, e.measures[m].sql
        kind = "value" if a == VALUE else NAMES[a]
        hundred = ""
        if percent and a in IN_HUNDREDTHS and e.measures[m].fraction:  # stored as 0.125, written as 12.5%
            hundred, value = "100 * ", 100 * value
        if a == VALUE:
            sql, says = f"SELECT {hundred}{c} {src}{_where([*conds, f'{c} IS NOT NULL'])}", f"{col}{said}"
        else:
            sql, says = f"SELECT {hundred}{NAMES[a]}({c}) {src}{where}", f"{SAY[a]} {col}{said}"
        if a in (MIN, MAX):
            rows = f"SELECT * {src}{where} ORDER BY {c}{' DESC' if a == MAX else ''} NULLS LAST LIMIT 1"
    return Query(sql, says, value, int(p.rows[i]), rows, kind=kind, column=col, filters=names,
                 percent=percent and (a in (PERCENT, SHARE, GROWTH, RATIO, GAP, TOP) or a in IN_HUNDREDTHS and e.measures[m].fraction))


def same_rows(e: Engine, p: Pool, i: int) -> bytes:
    """Two queries that do the same thing to the same rows are one answer, however they are written."""
    a, base, m = int(p.agg[i]), int(p.base[i]), int(p.measure[i])
    masks = [e.dims[d].codes == v for d, v in p.filters(i)]
    everything = np.ones(e.t.n, bool)
    if a in (GROWTH, CHANGE):
        return repr((a, base, m, int(p.d1[i]), int(p.v1[i]))).encode() + np.packbits(masks[1] if masks[1:] else everything).tobytes()
    if a == TOP:
        return repr((a, base, m, int(p.v1[i]), int(p.v2[i]))).encode()
    mask = np.logical_and.reduce(masks) if masks else everything
    if a in (RATIO, GAP):
        return repr((a, base, m)).encode() + np.packbits(mask).tobytes()
    if a == COUNT and m >= 0:
        return b"0" + repr(m).encode()
    if m >= 0 and a != DISTINCT:
        mask = mask & ~np.isnan(e.measures[m].data)
    if a == VALUE:
        a = SUM
    whole = b""
    if a in (PERCENT, SHARE):
        of = {OF_FIRST: lambda: masks[0], OF_SECOND: lambda: masks[1], OF_REST: lambda: masks[0] & masks[1],
              FILLED: lambda: e.dims[p.d1[i]].codes >= 0}.get(base, lambda: np.ones(1, bool))
        whole = np.packbits(of()).tobytes()
    return repr((a, m)).encode() + np.packbits(mask).tobytes() + whole
