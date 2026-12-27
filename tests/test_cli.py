import json

import pytest

from num2sql.cli import main

from .conftest import ORDERS


def test_find(capsys):
    assert main(["find", "Giza placed 663 orders", str(ORDERS), "--json"]) == 0
    assert "queries" in json.loads(capsys.readouterr().out)


def test_check_strict(tmp_path, capsys):
    f = tmp_path / "r.md"
    f.write_text("About 12% of orders were cancelled.", encoding="utf-8")
    assert main(["check", str(f), str(ORDERS), "--strict"]) == 1
    assert "1 without a match" in capsys.readouterr().out
    assert main(["check", str(f), str(ORDERS)]) == 0


def test_gap_and_dialect(capsys):
    pytest.importorskip("sqlglot")
    assert main(["gap", "3017", "3000", str(ORDERS), "--dialect", "tsql"]) == 0
    out = capsys.readouterr().out
    assert "repeated" in out and "ROW_NUMBER() OVER" in out


def test_errors_are_short(capsys):
    assert main(["find", "7 rows", "nowhere.csv"]) == 2
    assert capsys.readouterr().err == "num2sql: no such file: nowhere.csv\n"
