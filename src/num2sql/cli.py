"""The num2sql command."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .report import Checker


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="num2sql", description="Text-to-SQL, backwards: from a number to the query that produced it.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, help):
        c = sub.add_parser(name, help=help, description=help)
        return c

    def data(c):
        c.add_argument("data", help="CSV, TSV, Parquet, JSON, Excel, DuckDB or SQLite file")
        c.add_argument("--table", help="table to read from a database file")
        c.add_argument("--query", help="SELECT to run on a database file instead of reading one table")
        c.add_argument("--dialect", help="also print the SQL for another database: tsql, postgres, snowflake, bigquery, mysql")
        c.add_argument("--json", action="store_true", help="print JSON")

    c = command("find", "Which query produced this number?")
    c.add_argument("text", help='the sentence with the number, such as "Obama has spoken in 17 states"')
    data(c)
    c.add_argument("-n", "--number", help="which number of the sentence, when there is more than one")
    c = command("check", "Trace every number in a text and point out the ones without a match.")
    c.add_argument("text", help="a text or Markdown file, or - to read standard input")
    data(c)
    c.add_argument("--strict", action="store_true", help="exit with 1 when a number has no match, for use in scripts")
    c = command("gap", "Two totals should be equal and are not: which rows explain the difference?")
    c.add_argument("a", help="one total")
    c.add_argument("b", help="the other total")
    data(c)
    c.add_argument("--column", help="the column that was added up")
    c = command("mcp", "Run as an MCP server, so that Claude, Cursor and other assistants can check their own numbers.")
    c.add_argument("folder", nargs="*", default=["."], help="folders the server may read (default: this one)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    code = 0
    try:
        if a.command == "mcp":
            from .mcp import serve

            serve(a.folder)
            return 0
        c = Checker(a.data, a.table, a.query)
        if a.command == "find":
            out = c.find(a.text, a.number)
            queries = out.queries[:1] if out.verdict in ("found", "differs") else [x for x in out.queries if x.fits][:3]
        elif a.command == "check":
            text = sys.stdin.read() if a.text == "-" else open(a.text, encoding="utf-8").read()
            out = c.check(text)
            queries = [x.best for x in out if x.verdict in ("found", "differs")]
            code = int(a.strict and bool(out.unmatched))
        else:
            queries = c.gap(a.a, a.b, a.column)
            out = queries
        if a.json:
            print(json.dumps([x.as_dict() for x in out] if a.command == "gap" else out.as_dict(), ensure_ascii=False, indent=2))
        elif a.command == "gap":
            if not queries:
                print("No single group of rows, and no pair of groups, explains this difference.")
            for x in queries:
                print(f"{x.says} = {x.shown}  ({x.rows:,} rows)\n    {x.sql}")
        else:
            print(out)
        if a.dialect and not a.json:
            print(f"\nFor {a.dialect}:")
            for x in queries:
                print(f"    {x.to(a.dialect)}")
        sys.stdout.flush()
        return code
    except BrokenPipeError:  # num2sql ... | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return code
    except (ValueError, FileNotFoundError, ImportError) as e:
        print(f"num2sql: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
