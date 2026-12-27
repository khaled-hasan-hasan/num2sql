import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import num2sql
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


@pytest.mark.skipif(os.name == "nt", reason="Windows has no broken pipes")
def test_the_reader_may_stop_early(tmp_path):
    f = tmp_path / "r.md"
    f.write_text("About 12% of orders were cancelled.\n\n" + "Giza placed 663 orders.\n\n" * 3, encoding="utf-8")
    env = os.environ | {"PYTHONPATH": str(Path(num2sql.__file__).parents[1])}
    command = [sys.executable, "-m", "num2sql.cli", "check", str(f), str(ORDERS), "--strict"]
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    p.stdout.close()
    assert (p.stderr.read(), p.wait()) == (b"", 1)
    p.stderr.close()


def test_errors_are_short(capsys):
    assert main(["find", "7 rows", "nowhere.csv"]) == 2
    assert capsys.readouterr().err == "num2sql: no such file: nowhere.csv\n"
