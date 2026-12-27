"""100 statements about Wikipedia tables, 34 of them wrong (TabFact, Chen et al. 2020, as released with CEDAR).

We ask num2sql which ones are wrong.  python tabfact.py [-v]
"""

import csv
import os
import re
import sys
import tempfile

import claims
import openpyxl
from articles import spotting

from num2sql import Checker, Number, parse
from num2sql.report import exact


def statement(r) -> tuple[str, Number]:
    """The sentence, with the number that is marked in it."""
    s, m = str(r[2]), re.search(r"@(.*?)@", str(r[2]))
    text, start = (m[1], m.start()) if m else (str(r[3]), len(s))
    s = s[:start] + text + (s[m.end():] if m else "")
    try:
        x = float(text.replace(",", "").replace(" ", ""))
        n = Number(text, x, exact(x).unit)
    except ValueError:
        n = parse(text)
    n.start, n.end = start, start + len(text)
    n.percent = bool(re.match(r"\s*(%|percent)", s[n.end:]))
    return s, n


def load(path: str) -> Checker:
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    rows = [x.split("#") for x in lines] if lines[0].count("#") > lines[0].count(",") else list(csv.reader(lines))
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "data.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        return Checker(out)


if __name__ == "__main__":
    folder, got = os.path.join(claims.DATA, "CEDAR", "data", "TabFact"), []
    sheet = openpyxl.load_workbook(os.path.join(folder, "Claims.xlsx"), read_only=True).active
    for r in list(sheet.iter_rows(values_only=True))[1:]:
        if r[0]:
            sentence, n = statement(r)
            a = load(os.path.join(folder, r[0])).many([(sentence, n, str(r[1]))])[0]
            got.append((str(r[5]).lower() == "wrong", a, r[4]))
    print(f"{len(got)} statements, {sum(w for w, *_ in got)} of them wrong")
    spotting([(w, a.verdict) for w, a, _ in got])
    for v in ("found", "unsure", "differs", "none"):
        xs = [w for w, a, _ in got if a.verdict == v]
        print(f"  says {v:8}{len(xs):4} times, {sum(xs)} of them wrong statements")
    if "-v" in sys.argv:
        for w, a, query in got:
            print("wrong  " if w else "correct", a.verdict, round(a.fits, 2), "|", a.sentence[:150], "|",
                  f"{a.best.says[:120]} = {a.best.shown}" if a.best else "", "| published", query)
