"""Load a table and describe each column: what can be added up, what can be filtered on."""

from __future__ import annotations

import atexit
import contextlib
import os
import re
import sqlite3
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import quote

import duckdb
import numpy as np

NULLS = ("", "NA", "N/A", "n/a", "NULL", "null", "NaN", "nan", "#N/A")
DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y", "%m/%d/%y",
                "%d/%m/%y", "%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M", "%d.%m.%Y", "%d-%m-%Y", "%d-%b-%Y", "%d-%b-%y",
                "%B %d, %Y", "%b %d, %Y", "%d %B %Y")
YEAR = re.compile(r"(?i)year|(?:^|[\W_])(?:yr|fy|season)(?:$|[\W_\d])|سنة|السنة|عام|العام|موسم|الموسم")
NOT_ADDABLE = re.compile(r"(?i)(?:^|[\W_])(id|ids|no|year|yr|rank|age|rate|ratio|pct|percent|percentage|score|rating|lat|"
                         r"latitude|lon|lng|longitude|zip|postcode|code|phone|median|avg|average|mean|index|"
                         r"رقم|كود|معرف|سنة|السنة|عام|العام|ترتيب|الترتيب|عمر|العمر|السن|نسبة|النسبة|معدل|المعدل|متوسط|المتوسط|تقييم|التقييم)(?:$|[\W_])|%")
ID = re.compile(r"(?i)(^|[\W_])(id|ids|key|code|zip|zipcode|postcode|phone|index)$|(?<=[a-z])(ID|Id)$|"
                r"(invoice|order|customer|client|product|item|account|ticket|receipt|phone|transaction|booking|employee|serial)[\W_]*(no|num|number|nr|#)\.?$|"
                r"(^|[\W_])(رقم(?!\s*(?:ال)?(?:مبيعات|[أا]عمال|[إا]يراد))|كود|معرف)($|[\W_])")
THING = re.compile(r"(?i)(?:^|[\W_])(?:customer|client|user|member|employee|product|item|sku|invoice|order|account|ticket|store|shop|branch|vendor|supplier|"
                   r"patient|student|transaction|booking|receipt|(?:ال)?(?:عميل|زبون|منتج|صنف|فاتورة|طلب|موظف|فرع|مورد|حساب|تذكرة))\s?$")
MONTHS = ("January February March April May June July August September October November December").split()
WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def numbered(name: str, u: np.ndarray) -> bool:
    """Whole numbers that name something: a customer number, or 12583 in a column called "Customer"."""
    return bool(ID.search(name) or THING.search(name) and len(u) and u[0] >= 1000 and u[-1] < min(1e15, 10.0 ** len(str(int(u[0])))))


def q(name: str) -> str:
    """Quote an identifier."""
    return '"' + name.replace('"', '""') + '"'


def lit(v) -> str:
    """Quote a value."""
    if v is None:
        return "NULL"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return repr(v.item() if hasattr(v, "item") else v)
    return "'" + str(v).replace("'", "''") + "'"


def plain(x: float) -> str:
    """1234567.0 -> 1234567"""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _encoding(raw: bytes) -> str:
    """Which one is it, when it is not UTF-8? Arabic letters come in rows of three and more, accents in "café" do not."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    high = len(re.findall(rb"[\xc0-\xff]", raw))
    return "cp1256" if 2 * sum(map(len, re.findall(rb"[\xc0-\xff]{3,}", raw))) > high else "cp1252"


@dataclass
class Dim:
    """Something to filter on: a column, or a part of a date column."""

    col: str  #: column in the table
    part: str = ""  #: "", "year", "quarter", "month", "weekday", "year-month", "day", "any" (more than 0), "empty" or "range"
    codes: np.ndarray = None  #: row -> index in values, -1 when empty
    values: list = field(default_factory=list)
    counts: np.ndarray = None
    filled: int = 0  #: rows where the column is not empty

    @property
    def n(self) -> int:
        return len(self.values)


@dataclass
class Range:
    """A comparison written in the sentence itself: "since 2015", "in the 1990s", "over 65"."""

    lo: float | None
    hi: float | None
    closed: bool = True

    def __str__(self) -> str:
        if self.lo is not None and self.hi is not None:
            return f"{plain(self.lo)} to {plain(self.hi)}"
        x = self.lo if self.hi is None else self.hi
        word = ("at least " if self.closed else "over ") if self.hi is None else ("at most " if self.closed else "under ")
        return f"{word}{plain(x)}"

    def rows(self, x: np.ndarray) -> np.ndarray:
        ok = ~np.isnan(x)
        if self.lo is not None:
            ok &= (x >= self.lo) if self.closed else (x > self.lo)
        if self.hi is not None:
            ok &= (x <= self.hi) if self.closed else (x < self.hi)
        return ok


@dataclass
class Measure:
    """A numeric column."""

    col: str
    data: np.ndarray = None  #: float64, NaN when empty
    integer: bool = False
    addable: bool = True  #: False for years, ids, rates and other numbers whose sum means nothing
    label: bool = False  #: an id, a code or a year: never added up or averaged
    fraction: bool = False  #: every value lies between -1 and 1, so 0.125 may be written as 12.5%
    expr: str = ""  #: SQL for the number when the column also holds text, such as a repeated header

    @property
    def sql(self) -> str:
        return self.expr or q(self.col)


class Table:
    """One table in memory, coded so that many filters can be tried quickly.

    ``Table.load("sales.csv")`` reads CSV, TSV, Parquet, JSON, Excel, a DuckDB or
    SQLite file, a pandas or polars frame, or a SELECT on an open connection.
    """

    max_dim_values = 50_000

    def __init__(self, con: duckdb.DuckDBPyConnection, name: str, mixed: Iterable[str] = ()):
        self.con, self.name = con, name
        self.dims: list[Dim] = []
        self.measures: list[Measure] = []
        self.kinds: dict[str, str] = {}  #: column -> number, date or text
        self.mixed: set[str] = set(mixed)  #: text columns that are mostly numbers
        self.n = con.execute(f"SELECT count(*) FROM {q(name)}").fetchone()[0]
        self._profile()

    # ---------------------------------------------------------------- reading

    @classmethod
    def load(cls, source, name: str | None = None, query: str | None = None) -> Table:
        con = duckdb.connect(config={"autoinstall_known_extensions": "false"})  # never go online for anything
        if not isinstance(source, (str, os.PathLike)):
            con.register("_src", source)
            return cls._clean(con, "SELECT * FROM _src", name or "data")
        path = os.fspath(source)
        if not os.path.exists(path):
            raise FileNotFoundError(f"no such file: {path}")
        stem = re.sub(r"\W+", "_", os.path.splitext(os.path.basename(path))[0]).strip("_") or "data"
        ext = os.path.splitext(path)[1].lower()
        if ext in (".parquet", ".pq"):
            sql = f"SELECT * FROM read_parquet({lit(path)})"
        elif ext in (".json", ".jsonl", ".ndjson"):
            sql = f"SELECT * FROM read_json_auto({lit(path)})"
        elif ext in (".xlsx", ".xlsm"):
            return cls._excel(con, path, name or stem)
        elif ext in (".duckdb", ".db", ".sqlite", ".sqlite3"):
            with open(path, "rb") as f:
                if f.read(15) == b"SQLite format 3":
                    return cls._sqlite(con, path, name, query)
            con.execute(f"ATTACH {lit(path)} AS src (READ_ONLY)")
            tables = [r[0] for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_catalog = 'src'").fetchall()]
            name = cls._which(tables, name, query)
            con.execute("USE src")
            return cls._clean(con, query or f"SELECT * FROM {q(name)}", name, "memory.main")
        else:
            sql = cls._csv(con, path)
        return cls._clean(con, sql, name or stem)

    @staticmethod
    def _csv(con, path: str) -> str:
        with open(path, "rb") as f:
            raw = f.read()
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:  # exports from Excel are often in an older encoding
            text = raw.decode(_encoding(raw), errors="replace")
            tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", encoding="utf-8", newline="", delete=False)
            with tmp:
                tmp.write(text)
            atexit.register(lambda: os.path.exists(tmp.name) and os.unlink(tmp.name))
            path = tmp.name
        err = None
        for extra in ("", ", strict_mode = false", ", strict_mode = false, parallel = false"):
            sql = (f"SELECT * FROM read_csv({lit(path)}, all_varchar = true, header = true, null_padding = true, "
                   f"max_line_size = 20000000{extra})")
            try:
                con.execute(f"SELECT count(COLUMNS(*)) FROM ({sql})").fetchone()
                return sql
            except duckdb.Error as e:
                err = e
        raise ValueError(f"could not read {path}: {err}")

    @staticmethod
    def _which(tables: list[str], name: str | None, query: str | None) -> str:
        if query is None and name not in tables:
            if len(tables) != 1:
                raise ValueError(f"say which table to read: {', '.join(tables)}")
            return tables[0]
        return name or "data"

    @classmethod
    def _sqlite(cls, con, path, name, query):
        """With Python's own reader, because the one of DuckDB has to be downloaded first."""
        with contextlib.closing(sqlite3.connect(f"file:{quote(os.path.abspath(path))}?mode=ro", uri=True)) as db:
            db.text_factory = lambda b: b.decode("utf-8", "replace")
            tables = "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite~_%' ESCAPE '~'"
            name = cls._which([r[0] for r in db.execute(tables)], name, query)
            got = db.execute(query or f"SELECT * FROM {q(name)}")
            return cls._rows(con, [c[0] for c in got.description], got.fetchall(), name, typed=True)

    @classmethod
    def _rows(cls, con, head: list[str], rows: list[tuple], name: str, typed: bool = False) -> Table:
        """Rows that Python has read. ``typed`` keeps the numbers of a database as they are, otherwise all is text."""
        names: list[str] = []
        for h in head:
            new, k = h, 1
            while new.lower() in map(str.lower, names):
                new, k = f"{h}_{k}", k + 1
            names.append(new)
        data, kinds = {}, []
        for i, h in enumerate(names):
            col = [r[i] for r in rows]
            types = {type(x) for x in col if x is not None} if typed else {str}
            small = types == {int} and all(x is None or abs(x) < 2**63 for x in col)
            kinds.append("BIGINT" if small else "DOUBLE" if types and types <= {int, float} else "VARCHAR")
            data[h] = np.array([None if x is None else str(x) for x in col], dtype=object)
        con.register("_rows", data)
        return cls._clean(con, f"SELECT {', '.join(f'CAST({q(h)} AS {k}) AS {q(h)}' for h, k in zip(names, kinds))} FROM _rows", name)

    @classmethod
    def _excel(cls, con, path, name):
        try:
            import openpyxl
        except ImportError as e:  # pragma: no cover
            raise ImportError("reading Excel files needs: pip install 'num2sql[excel]'") from e
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
        rows = [r for r in ws.iter_rows(values_only=True) if any(c is not None for c in r)]
        head = [str(c) if c is not None else f"column{i + 1}" for i, c in enumerate(rows[0])]
        return cls._rows(con, head, rows[1:], name)

    @classmethod
    def _clean(cls, con, sql: str, name: str, schema: str = "") -> Table:
        """Give text columns that hold numbers or dates their real type, and drop empty markers."""
        con.execute(f"CREATE OR REPLACE TEMP TABLE _raw AS {sql}")
        cols = con.execute("DESCRIBE _raw").fetchall()
        text = [c for c, t, *_ in cols if t.startswith("VARCHAR")]
        nulls = "(" + ", ".join(map(lit, NULLS)) + ")"

        def val(c):
            return f"CASE WHEN trim({q(c)}) IN {nulls} THEN NULL ELSE trim({q(c)}) END"

        def number(c):
            blank = f"count(CASE WHEN trim({q(c)}) IN ('-', '–', '—', '.', '..', '*') THEN 1 END)"
            return [f"count({cls._num(val(c))}) + {blank}", f"count(CASE WHEN regexp_matches({val(c)}, '^0[0-9]') THEN 1 END)"]

        def dates(c, formats=DATE_FORMATS):
            return [f"count(try_strptime({val(c)}, {lit(f)}))" for f in formats]

        def count(exprs, source):
            got = []
            for i in range(0, len(exprs), 800):
                got += con.execute(f"SELECT {', '.join(exprs[i : i + 800])} FROM {source}").fetchone()
            return got

        # A sample says what a column could be. Only those guesses are tested on every row.
        guess: dict[str, tuple] = {}
        if text:
            con.execute("CREATE OR REPLACE TEMP TABLE _few AS SELECT * FROM _raw USING SAMPLE reservoir(500 ROWS) REPEATABLE (7)")
            k = 3 + len(DATE_FORMATS)
            seen = count([e for c in text for e in (f"count({val(c)})", *number(c), *dates(c))], "_few")
            rare = [i for i in range(len(text)) if not seen[i * k]]  # nothing of it in the sample: look at every row
            every = count([e for i in rare for e in (f"count({val(text[i])})", *number(text[i]), *dates(text[i]))], "_raw")
            for j, i in enumerate(rare):
                seen[i * k : (i + 1) * k] = every[j * k : (j + 1) * k]
            for i, c in enumerate(text):
                full, num, zeros, *d = seen[i * k : (i + 1) * k]
                best = max(range(len(d)), key=lambda j: d[j])
                if num >= 0.4 * full and zeros <= 0.1 * full:
                    guess[c] = ("number",)
                if d[best] >= 0.9 * full:
                    guess[c] = (*guess.get(c, ()), DATE_FORMATS[best])
            con.execute("DROP TABLE _few")
        sql_of = {c: f"{val(c)} AS {q(c)}" for c in text}
        mixed = []
        if guess:
            exprs = [e for c in guess for e in (f"count({val(c)})", *number(c), *dates(c, [guess[c][-1]]))]
            seen = count(exprs, "_raw")
            for i, c in enumerate(guess):
                full, num, zeros, date = seen[i * 4 : i * 4 + 4]
                if full and "number" in guess[c] and num >= 0.98 * full and zeros < 0.05 * full:
                    sql_of[c] = f"{cls._num(val(c))} AS {q(c)}"
                elif full and guess[c][-1] != "number" and date >= 0.98 * full:
                    sql_of[c] = f"try_strptime({val(c)}, {lit(guess[c][-1])}) AS {q(c)}"
                elif full and "number" in guess[c] and num >= 0.5 * full and zeros < 0.05 * full:
                    mixed.append(c)
        out = [sql_of.get(c, q(c)) for c, *_ in cols]
        if schema:
            con.execute("USE memory.main")
            con.execute("DETACH src")  # everything is in memory now, so let go of the file
        con.execute(f"CREATE OR REPLACE TABLE {q(name)} AS SELECT {', '.join(out)} FROM _raw")
        con.execute("DROP TABLE _raw")
        return cls(con, name, mixed)

    @staticmethod
    def _num(v: str) -> str:
        """Text such as "$1,234.50", "45%" or "(300)" as a number."""
        s = f"regexp_replace(replace({v}, '−', '-'), '^\\((.*)\\)$', '-\\1')"
        return f"TRY_CAST(regexp_replace({s}, '[$€£¥,%\\s]', '', 'g') AS DOUBLE)"

    # -------------------------------------------------------------- profiling

    def _profile(self) -> None:
        for c, t, *_ in self.con.execute(f"DESCRIBE {q(self.name)}").fetchall():
            if re.match(r"DATE|TIMESTAMP", t):
                self.kinds[c] = "date"
                self._date(c)
            elif re.match(r"(U?(BIG|SMALL|TINY|HUGE)?INT|INTEGER|UINTEGER|DOUBLE|FLOAT|DECIMAL|REAL)", t):
                self.kinds[c] = "number"
                x = np.ma.filled(self._fetch(f"CAST({q(c)} AS DOUBLE)").astype(float), np.nan)
                x[~np.isfinite(x)] = np.nan
                whole = bool(np.all(np.isnan(x) | (x == np.floor(x))))
                u = np.unique(x[~np.isnan(x)])
                flag = set(u) == {0.0, 1.0}
                if not flag:
                    self._measure(c, x, whole, u)
                few = len(u) <= max(60, min(400, 0.05 * self.n))
                few = few or whole and numbered(c, u) and len(u) < min(0.98 * self.n, self.max_dim_values)  # customer numbers
                if whole and few and (len(u) == 0 or np.abs(u).max() < 2**53):
                    codes = np.where(np.isnan(x), -1, np.searchsorted(u, np.nan_to_num(x)))
                    self._add(Dim(c, "", codes.astype(np.int32), [int(v) for v in u]))
                    listed = True
                else:
                    listed = False
                if len(u) > 2 and u[0] == 0:
                    codes = np.where(x > 0, 0, -1 if listed else np.where(x == 0, 1, -1)).astype(np.int32)
                    self._add(Dim(c, "any", codes, ["> 0"] if listed else ["> 0", "0"], filled=int((~np.isnan(x)).sum())))
                self._empty(c, np.isnan(x))
            else:
                self.kinds[c] = "text"
                self._text(c)
                if c in self.mixed:
                    expr = f"TRY_CAST(replace({q(c)}, ',', '') AS DOUBLE)"
                    x = np.ma.filled(self._fetch(self._num(q(c))).astype(float), np.nan)
                    plain = np.ma.filled(self._fetch(expr).astype(float), np.nan)
                    u = np.unique(x[np.isfinite(x)])
                    self._measure(c, x, bool(np.all(u == np.floor(u))), u, expr if np.array_equal(x, plain, equal_nan=True) else self._num(q(c)))

    def _measure(self, c: str, x: np.ndarray, whole: bool, u: np.ndarray, expr: str = "") -> None:
        year = whole and len(u) and u[0] >= 1500 and u[-1] <= 2200
        key = whole and len(u) == self.n > 60
        self.measures.append(Measure(c, x, whole, not (year or key or NOT_ADDABLE.search(c)), bool(whole and numbered(c, u) or year and YEAR.search(c)),
                                     bool(not whole and u[0] >= -1 and u[-1] <= 1), expr))

    def _fetch(self, expr: str) -> np.ndarray:
        return self.con.execute(f"SELECT {expr} AS v FROM {q(self.name)}").fetchnumpy()["v"]

    def _text(self, c: str) -> None:
        raw = self._fetch(f"CAST({q(c)} AS VARCHAR)")
        seen: dict = {}
        mask = np.ma.getmaskarray(raw)
        codes = np.fromiter((-1 if m else seen.setdefault(v, len(seen)) for v, m in zip(np.ma.getdata(raw), mask)),
                            np.int32, len(raw))
        if len(seen) <= self.max_dim_values:
            self._add(Dim(c, "", codes, list(seen)))
        self._empty(c, codes < 0)

    def _date(self, c: str) -> None:
        raw = self._fetch(f"CAST({q(c)} AS TIMESTAMP)")
        d = np.ma.filled(raw, np.datetime64("NaT", "us")).astype("datetime64[D]")
        bad = np.isnat(d) | (d < np.datetime64("1000-01-01")) | (d > np.datetime64("9999-12-31"))
        ym = d.astype("datetime64[M]").astype(np.int64)
        ym[bad] = 0
        year, month = ym // 12 + 1970, ym % 12
        parts = {
            "year": (year, lambda v: int(v)),
            "quarter": (month // 3 + 1, lambda v: int(v)),
            "month": (month + 1, lambda v: int(v)),
            "year-month": (ym, lambda v: f"{v // 12 + 1970}-{v % 12 + 1:02d}"),
            "weekday": ((np.where(bad, 0, d.astype(np.int64)) + 3) % 7 + 1, lambda v: int(v)),
            "day": (np.where(bad, 0, d.astype(np.int64)), lambda v: str(np.datetime64(int(v), "D"))),
        }
        for part, (x, name) in parts.items():
            u, codes = np.unique(x[~bad], return_inverse=True)
            if part in ("year-month", "day") and len(u) > 5000:
                continue
            full = np.full(self.n, -1, np.int32)
            full[~bad] = codes
            self._add(Dim(c, part, full, [name(v) for v in u]))
        self._empty(c, bad)

    def _empty(self, c: str, missing: np.ndarray) -> None:
        """Rows without a value: "15% of sales have no customer number"."""
        self._add(Dim(c, "empty", np.where(missing, 0, -1).astype(np.int32), ["empty"], filled=self.n))

    def _add(self, d: Dim) -> None:
        d.counts = np.bincount(d.codes[d.codes >= 0], minlength=d.n)
        d.filled = d.filled or int((d.codes >= 0).sum())
        if d.n and 0 < d.counts.max(initial=0) < self.n:  # the same value on every row filters nothing
            self.dims.append(d)

    # ------------------------------------------------------------------- SQL

    def where(self, d: Dim, i: int) -> str:
        """SQL condition for value ``i`` of ``d``."""
        c, v = q(d.col), d.values[i]
        if d.part == "range":
            c = f"year({c})" if self.kinds[d.col] == "date" else next((m.sql for m in self.measures if m.col == d.col), c)
            lo, hi = v.lo, v.hi
            if lo is not None and hi is not None:
                return f"{c} BETWEEN {plain(lo)} AND {plain(hi)}"
            return f"{c} {'>=' if v.closed else '>'} {plain(lo)}" if hi is None else f"{c} {'<=' if v.closed else '<'} {plain(hi)}"
        if d.part == "any":
            return f"{c} > 0" if i == 0 else f"{c} = 0"
        if d.part == "empty":
            return f"{c} IS NULL"
        return {
            "": f"{c} = {lit(v)}",
            "year": f"year({c}) = {v}",
            "quarter": f"quarter({c}) = {v}",
            "month": f"month({c}) = {v}",
            "weekday": f"isodow({c}) = {v}",
            "year-month": f"strftime({c}, '%Y-%m') = {lit(v)}",
            "day": f"CAST({c} AS DATE) = {lit(v)}",
        }[d.part]

    def label(self, d: Dim, i: int) -> str:
        """The same condition for people: month 6 -> June."""
        v = d.values[i]
        if d.part == "any":
            return "more than 0" if i == 0 else "0"
        if d.part == "month":
            return MONTHS[v - 1]
        if d.part == "weekday":
            return WEEKDAYS[v - 1]
        if d.part == "quarter":
            return f"Q{v}"
        if d.part == "year-month":
            return f"{MONTHS[int(v[5:]) - 1]} {v[:4]}"
        return str(v)
