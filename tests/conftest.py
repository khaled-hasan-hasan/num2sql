import csv
import datetime as dt
import random
from pathlib import Path

import pytest

from num2sql import Checker

ORDERS = Path(__file__).parent.parent / "examples" / "orders.csv"


def checker(file):
    c = Checker(file)
    c.file = file
    return c


@pytest.fixture(scope="session")
def orders():
    return Checker(ORDERS)


@pytest.fixture(scope="session")
def budget(tmp_path_factory):
    """Two columns to compare: what was planned and what was spent."""
    f = tmp_path_factory.mktemp("d") / "budget.csv"
    r = random.Random(8)
    with open(f, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["Department", "Fiscal year", "Kind", "Budget", "Spent"])
        for d in ("Police", "Fire", "Library", "Parks"):
            for y in (2022, 2023, 2024):
                for k in ("Salaries", "Overtime", "Benefits"):
                    b = r.randrange(200_000, 900_000)
                    w.writerow([d, y, k, b, round(b * r.uniform(1.2, 1.9) if k == "Overtime" else b * r.uniform(0.9, 1.05))])
    return checker(f)


@pytest.fixture(scope="session")
def messy(tmp_path_factory):
    """Awkward names, empty cells, text among numbers, flags, months and Arabic."""
    f = tmp_path_factory.mktemp("d") / "messy data.csv"
    r = random.Random(4)
    with open(f, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(['Say "hi"', "Paid on", "المدينة", "Score", "Is member", "Year", "Fee ($)", "Visits"])
        for i in range(400):
            w.writerow([r.choice(["it's", "b", "c;d", ""]), "" if i % 9 == 0 else (dt.date(2022, 1, 1) + dt.timedelta(days=r.randrange(900))).strftime("%d/%m/%Y"),
                        r.choice(["القاهرة", "الجيزة", "أسوان"]), "Score" if i % 30 == 7 else "n/a" if i % 40 == 0 else r.randrange(100) / 4,
                        r.randrange(2), r.randrange(2015, 2024), f"${r.randrange(1000, 9000):,}.50", r.choice([0, 0, 1, 2, 7])])
    return checker(f)
