"""find() one number, check() every number in a text, and explain the gap() between two totals."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import together
from .context import AR_MONTHS, MONTH_NUMBER, Context
from .numbers import DIGITS, Number, find_numbers, parse
from .query import Query, build, same_rows
from .rank import Evidence, features, pool, softmax, weights
from .search import COUNT, SUM, VALUE, Engine
from .table import THING, Table, q
from .verdict import LUCK, assumed, judge


@dataclass
class Answer:
    """What num2sql thinks about one number."""

    number: Number
    sentence: str
    queries: list[Query] = field(default_factory=list)  #: best first
    verdict: str = "none"  #: found, unsure, differs or none
    fits: float = 0.0  #: probability that some query on this data gives this number
    chance: float = 0.0  #: how many queries would give this number by luck alone; near 0 means it is no accident
    plain: Query | None = None  #: the plainest reading of the sentence that gives another number

    @property
    def best(self) -> Query | None:
        return self.queries[0] if self.queries else None

    def __str__(self) -> str:
        n, b = self.number.text, self.best
        if self.verdict == "found":
            return f"✓ {n} — {b.says} = {b.shown}\n    {b.sql}"
        if self.verdict == "differs":
            return f"✗ {n} — the closest query gives {b.shown}: {b.says}\n    {b.sql}"
        if self.verdict == "unsure":
            many = [x for x in self.queries if x.fits][:3]
            if many and many[0].assumes and self.chance < LUCK:
                b = many[0]
                return f"? {n} — {b.says} = {b.shown}\n    but the sentence does not say: {', '.join(b.assumes)}\n    {b.sql}"
            if not many:
                return f"? {n} — not certain. No query is a clear match. The closest one gives {b.shown}: {b.says}\n    {b.sql}"
            lines = [f"? {n} — not certain. It could be:"] + [f"    {x.probability:4.0%}  {x.says} = {x.shown}" for x in many]
            if self.plain:
                lines.append(f"    The words alone point at: {self.plain.says} = {self.plain.shown}")
            return "\n".join(lines)
        closest = f"\n    The closest reading gives {self.plain.shown}: {self.plain.says}" if self.plain else ""
        return f"✗ {n} — found no query that gives this number{closest}"

    def as_dict(self) -> dict:
        return {"number": self.number.text, "sentence": self.sentence, "verdict": self.verdict,
                "probability_fits": round(self.fits, 3), "expected_by_chance": float(f"{min(self.chance, 1e6):.2g}"), "queries": [x.as_dict() for x in self.queries[:5]]}


class Report(list):
    """The answers for every number in a text, in order."""

    def __str__(self) -> str:
        n = {v: sum(a.verdict == v for a in self) for v in ("found", "differs", "unsure", "none")}
        head = (f"{len(self)} number{'s' * (len(self) != 1)}: {n['found']} traced to a query, {n['differs'] + n['none']} without a match, "
                f"{n['unsure']} uncertain")
        return "\n".join([head, "", *map(str, self)])

    @property
    def unmatched(self) -> list[Answer]:
        """Numbers without a match, with or without another figure to put in their place. They may be wrong, or need a longer query."""
        return [a for a in self if a.verdict in ("differs", "none")]

    def as_dict(self) -> dict:
        return {"numbers": [a.as_dict() for a in self]}


SENTENCE = re.compile(r"(?<=[.!?؟])[\"”’)\]]*\s+(?=[\"“‘(\[]?[A-Z\d\u0600-\u06ff])|\n+")
ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|vs|[Nn]o|Inc|Ltd|Co|Jr|Sr|U\.S|e\.g|i\.e|approx|est)\.$")
MONTH = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|" + "|".join(AR_MONTHS)
YEAR = re.compile(r"(?:1[6-9]|20)\d\d")
YEAR_NAME = re.compile(r"(?i)(?<!\w)(?:years?|fy|date|season|since|سنة|السنة|عام|العام|تاريخ|التاريخ|موسم|الموسم)\W*$")
#: 2024-03-15, 15/3/2024, 15.03.24
DATE = re.compile(r"(?<![\d.,/-])(?:\d{4}([-./])\d{1,2}\1\d{1,2}|\d{1,2}([-./])\d{1,2}\2(?:\d{4}|\d\d))(?![\d/-]|[.,]\d)")


CODE = re.compile(r"(?i)(?:#|№|(?<!\w)(?:no|nr)\.|(?<!\w)رقم)\s?$")  # "invoice no. 536370"
NUMBERED = re.compile(r"(?i)\b(?:أكبر|أعلى|أول|أهم|الربع|صفحة|مرحلة|المرحلة|top|largest|q|quarter|page|step|version|v|chapter|figure|table|phase|week|day)\s?$")
BULLET = re.compile(r"(?:[-•*+·▪●–]|\d{1,2}[.)])\s+")


def _cells(line: str) -> list[str] | None:
    """The cells of a table row: in Markdown, or with tabs in between when it was copied from Excel, Word or a web page."""
    s = line.strip()
    if s.startswith("|") and s.count("|") > 2:
        return [" ".join(c.split()) for c in s.strip("|").split("|")]
    if "\t" in s and not BULLET.match(s):
        return [" ".join(c.split()) for c in line.strip(" \r\n").split("\t")]
    return None


def passages(text: str) -> list[tuple[str, str, int]]:
    """(sentence, what was read before it, where the table cell starts in it or 0) for running text, bullet lists and tables."""
    out, title, head, prev, first = [], "", "", "", ""
    columns: list[str] | None = None
    for line in text.splitlines():
        line = re.sub(r"[*_`]{1,3}(?=\S)|(?<=\S)[*_`]{1,3}", "", line)
        s, cells = " ".join(line.split()), _cells(line)
        if not s:
            prev = first = ""
            columns = None
            continue
        if cells:
            if columns is None:
                columns = cells
                if s.startswith("|") or not any(claims(c) for c in cells[1:]):
                    continue
                columns = [""] * len(cells)  # "Orders <tab> 1,942": figures without column names
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                for name, cell in zip(columns[1:], cells[1:]):
                    front = f"{columns[0]} {cells[0]}, {name}: " if name else f"{cells[0]}: "
                    out.append((front + cell, f"{title} . {head}", len(front)))
            continue
        columns = None
        if re.match(r"#{1,6}\s", s):
            s = s.lstrip("# ")
            title, head = (s, "") if not title else (title, s)
            prev = first = ""
            continue
        s = BULLET.sub("", s, count=1) if BULLET.match(s) else s
        parts: list[str] = []
        for part in SENTENCE.split(s):
            if parts and ABBREVIATION.search(parts[-1]):
                parts[-1] += " " + part
            elif part:
                parts.append(part)
        for x in parts:
            out.append((x, " . ".join(dict.fromkeys(y for y in (title, head, first, prev) if y)), 0))
            first = first or x
            prev = x
    return out


def claims(sentence: str, cell: int = 0) -> list[Number]:
    """The numbers of a sentence that say something about the data: not years, dates or list numbers.

    In a table row only the numbers from ``cell`` on are claims. What comes before is the name of the row and of the column.
    """
    out, t = [], sentence.translate(DIGITS)
    dates, months = [m.span() for m in DATE.finditer(t)], {m.end() for m in MONTH_NUMBER.finditer(t)}
    for n in find_numbers(sentence):
        if n.start < cell or any(a < n.end and n.start < b for a, b in dates):
            continue
        plain = n.unit == 1 and not n.percent and not n.currency
        if plain and YEAR.fullmatch(t[n.start : n.end]) and (not cell or YEAR_NAME.search(t[: n.start])):
            continue
        if plain and n.value < 100 and re.search(r"(?<!\d)(?:1[6-9]|20)\d\d\s?[-–—/]\s?$|(?<!\w)(?i:FY)\s?['’]?$", t[: n.start]):  # 2023-24, FY24
            continue
        if plain and (CODE.search(t[: n.start]) or THING.search(t[: n.start]) and re.fullmatch(r"\d{4,}", t[n.start : n.end])):  # "customer 14646"
            continue
        if n.word and n.value == 1 and not n.percent:  # "one of the", "no one"
            continue
        if not n.percent and re.search(r"\d[/:]\d", t[max(0, n.start - 2) : n.end + 2]):  # dates and times
            continue
        if plain and (NUMBERED.search(t[: n.start]) or n.end in months):
            continue
        if plain and n.value <= 31 and (re.search(rf"(?i)\b(?:{MONTH})\.?(?:\s|\s?[-'’]\s?)$", t[: n.start]) or re.match(rf"(?i)\s(?:{MONTH})\b", t[n.end :])):
            continue
        out.append(n)
    return out


class Checker:
    """One table, ready for many questions.

    >>> c = Checker("sales.csv")
    >>> c.find("Cairo sold 1.2 million last year")
    >>> print(c.check(open("report.md").read()))
    """

    def __init__(self, data, name: str | None = None, query: str | None = None):
        self.table = data if isinstance(data, Table) else Table.load(data, name, query)
        self.engine = Engine(self.table)

    # --------------------------------------------------------------- one number

    def find(self, text: str, number: str | float | None = None, before: str = "", top: int = 5) -> Answer:
        """Which query produced this number? ``text`` is the sentence it was written in."""
        sentence, n = locate(text, number)
        ev = Evidence(self.engine, Context(sentence, n.start, n.end, before, self.engine.noun))
        p = pool(ev, n)
        X = features(ev, p, n)
        return self._answer(sentence, n, ev, p, judge(ev, p, X, X @ weights("alone"), n), top)

    def _answer(self, sentence, n, ev, p, v, top) -> Answer:
        a = Answer(n, sentence, verdict=v.name, fits=v.fits, chance=v.chance)

        def query(j, probability):
            x = build(ev.e, p, j, n.percent)
            value = ev.seen(p, n)[j]
            x.probability, x.fits = probability, bool(n.matches(value) | n.roughly(value))
            x.assumes = [f"{c} is {value}" for c, value in (x.filters[i] for i in assumed(ev, p, j))]
            return x

        a.queries = [query(*r) for r in v.ranked[:top]]
        a.plain = query(*v.plain) if v.plain else None
        return a

    # -------------------------------------------------------------- a whole text

    def check(self, text: str, top: int = 5) -> Report:
        """Every number in a text: which query produced it, and which numbers have no match in the data?"""
        todo = []
        for sentence, before, cell in passages(text):
            for n in claims(sentence, cell):
                todo.append((sentence, n, before))
        return self.many(todo, top)

    def many(self, todo: list[tuple[str, Number, str]], top: int = 5) -> Report:
        seen = []
        for sentence, n, before in todo:
            ev = Evidence(self.engine, Context(sentence, n.start, n.end, before, self.engine.noun))
            p = pool(ev, n)
            seen.append((sentence, n, ev, p, features(ev, p, n), together.keys(p, ev)))
        scores = [X @ weights("alone") for *_, X, _ in seen]
        if len(seen) > 1:
            ks = [k for *_, k in seen]
            extra = together.features(ks, together.use(ks, [softmax(s) for s in scores]))
            scores = [np.hstack([X, d]) @ weights("together") for (*_, X, _), d in zip(seen, extra)]
        verdicts = [judge(ev, p, X, s, n) for (_, n, ev, p, X, _), s in zip(seen, scores)]
        # "753 people, 160 of them engineers": the data's number of engineers is no correction for the 753.
        taken: dict[str, set[bytes]] = {}
        for (sentence, _, ev, p, *_), v in zip(seen, verdicts):
            if v.name == "found":
                taken.setdefault(sentence, set()).add(same_rows(ev.e, p, v.ranked[0][0]))
        for i, ((sentence, n, ev, p, X, _), v) in enumerate(zip(seen, verdicts)):
            if v.name != "found" and v.plain and sentence in taken and same_rows(ev.e, p, v.plain[0]) in taken[sentence]:
                verdicts[i] = judge(ev, p, X, scores[i], n, frozenset(taken[sentence]))
        return Report(self._answer(s, n, ev, p, v, top) for (s, n, ev, p, *_), v in zip(seen, verdicts))

    # --------------------------------------------------- why don't they match?

    def gap(self, a: str | float, b: str | float, column: str | None = None, top: int = 5) -> list[Query]:
        """Two totals should be equal and are not. Which rows make up the difference?"""
        x, y = (parse(v) if isinstance(v, str) else exact(v) for v in (a, b))
        diff = abs(x.value - y.value)
        e, t = self.engine, self.table
        # Two whole numbers may be rounded amounts, but a number of rows or pieces is exact. The last one stands for the rows.
        unit = min(x.unit / 2 + y.unit / 2, 0.1 * diff)
        counts = [not (np.floor(m.data) != m.data)[~np.isnan(m.data)].any() for m in e.measures] + [True]
        slack = np.array([0.0 if whole and x.unit == y.unit == 1 else unit for whole in counts]) + 1e-9 * max(1.0, diff)

        def fits(v, j):
            return np.abs(np.abs(v) - diff) <= slack[j]

        only = [j for j, m in enumerate(e.measures) if m.col == column] if column else list(range(len(e.measures)))
        if column and not only:
            raise ValueError(f"no numeric column {column!r}; there is {', '.join(m.col for m in e.measures)}")
        out: list[tuple[float, Query]] = []

        def total(j):  # is one of the two numbers the total of the whole column?
            whole = t.n if j < 0 else float(np.nansum(e.measures[j].data))
            return min(abs(whole - x.value), abs(whole - y.value)) <= slack[j] + 1e-9 * abs(whole)

        rows = column is None
        if rows and any(whole := [total(j) for j in [*only, -1]]):  # then this is the column they are about
            only, rows = [j for j in only if whole[j]], whole[-1]
        p = e.one()
        ok = ((p.agg == SUM) & np.isin(p.measure, only)) | ((p.agg == COUNT) & (p.measure < 0) & rows)
        ok |= (p.agg == VALUE) & np.isin(p.measure, only)
        hit = np.nonzero(ok & (p.d1 >= 0) & fits(p.value, np.where(ok, p.measure, -1)))[0]
        for i in hit[:4000]:
            d = e.dims[p.d1[i]]
            s = LEAVES_OUT(t.label(d, int(p.v1[i]))) - np.log1p(d.n) / 3 - 0.7 * (d.part not in ("", "any", "empty"))
            out.append((s, build(e, p, i)))
        for i in np.nonzero((p.agg == SUM) & (p.d1 < 0) & fits(p.value, np.where(p.agg == SUM, p.measure, -1)))[0]:
            if column is None and not e.measures[p.measure[i]].label:  # postage or tax is part of one total and not of the other
                out.append((3.0, build(e, p, i)))
        for j in ([-1] if rows else []) + only:
            x = self._copies(j)
            if x and x.value and fits(x.value, j):
                out.append((2.5, x))
        first = [(k, i) for k, d in enumerate(e.dims) if d.n <= 60 and d.part in ("", "year", "any") for i in range(d.n)]
        if not out and len(first) <= 400:
            p = e.two(first, only[:6], [k for k, d in enumerate(e.dims) if d.n <= 60])
            ok = ((p.agg == SUM) & np.isin(p.measure, only)) | ((p.agg == COUNT) & rows)
            for i in np.nonzero(ok & (p.d1 < p.d2) & fits(p.value, np.where(ok, p.measure, -1)))[0][:4000]:
                words = LEAVES_OUT(t.label(e.dims[p.d1[i]], int(p.v1[i]))) + LEAVES_OUT(t.label(e.dims[p.d2[i]], int(p.v2[i])))
                s = words - np.log1p(e.dims[p.d1[i]].n * e.dims[p.d2[i]].n) / 3 - 1
                out.append((s, build(e, p, i)))
        out.sort(key=lambda v: -v[0])
        best = [x for _, x in out[:top]]
        if best:
            for x, s in zip(best, softmax(np.array([s for s, _ in out[:200]]))):
                x.probability, x.fits = float(s), True
        return best

    def _copies(self, j: int) -> Query | None:
        """Rows that are there twice: the classic reason."""
        t = self.table
        c = self.engine.measures[j].sql if j >= 0 else ""
        value = f"sum({c})" if c else "count(*)"
        cols = ", ".join(q(x) for x in t.kinds)
        src = f"(SELECT *, row_number() OVER (PARTITION BY {cols}) AS copy FROM {q(t.name)})"
        v, k = t.con.execute(f"SELECT {value}, count(*) FROM {src} WHERE copy > 1").fetchone()
        if not k:
            return None
        where = f"FROM {src} WHERE copy > 1"
        return Query(f"SELECT {value} {where}", "Rows that are repeated: every extra copy", float(v or 0), k, f"SELECT * {where}", kind="copies")


_OUT = re.compile(r"(?i)cancel|refund|return|void|test|dummy|internal|deleted|inactive|duplicate|pending|draft|reject|unknown|"
                  r"n/?a|other|blank|empty|expired|failed|closed|ملغ|مرتجع|تجريب|معلق|مرفوض|غير معروف")


def LEAVES_OUT(label: str) -> float:
    """Reports usually leave out rows with names like these."""
    return 1.5 if _OUT.search(label) else 0.0


def exact(x: float) -> Number:
    """A plain Python number: as precise as it is written."""
    s = repr(x)
    unit = 10.0 ** -len(s.split(".")[1]) if "." in s and "e" not in s and not float(x).is_integer() else 1.0
    return Number(f"{x:,}", float(x), unit)


def locate(text: str, number: str | float | None) -> tuple[str, Number]:
    """The sentence, and the number inside it."""
    found = find_numbers(text)
    if number is None:
        left = claims(text) or found
        if len(left) != 1:
            what = ", ".join(n.text for n in left) or "none"
            raise ValueError(f"say which number you mean. Numbers in the text: {what}")
        return text, left[0]
    n = parse(number) if isinstance(number, str) else exact(number)
    for m in found:
        if m.text == n.text or (m.value == n.value and m.percent == n.percent):
            return text, m
    for m in found:
        if m.value == n.value:
            return text, m
    n.start = n.end = len(text)
    return text, n


def find(text: str, data, number: str | float | None = None, *, table: str | None = None, query: str | None = None,
         before: str = "") -> Answer:
    """Which query produced this number?

    >>> num2sql.find("Obama has spoken in 17 states", "speeches.csv").best.sql
    """
    return Checker(data, table, query).find(text, number, before)


def check(text: str, data, *, table: str | None = None, query: str | None = None) -> Report:
    """Trace every number in a text back to a query, and point out the ones without a match."""
    return Checker(data, table, query).check(text)


def gap(a: str | float, b: str | float, data, column: str | None = None, *, table: str | None = None,
        query: str | None = None) -> list[Query]:
    """Which rows explain the difference between two totals?"""
    return Checker(data, table, query).gap(a, b, column)
