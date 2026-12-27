"""MCP server: an assistant can prove the numbers it is about to write, or check a report it was given.

It only reads files inside the folders it was started with, never writes, and never goes online.
"""

from __future__ import annotations

import os
from functools import wraps
from pathlib import Path

from . import __version__
from .report import Checker


def serve(folders: list[str]) -> None:  # pragma: no cover
    server(folders).run()


def server(folders: list[str]):
    about = {}
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError

        about = {"version": __version__, "website_url": "https://smartdatavisions.online/num2sql/"}
    except ImportError:  # the 1.x versions of the library
        try:
            from mcp.server.fastmcp import FastMCP as MCPServer
            from mcp.server.fastmcp.exceptions import ToolError
        except ImportError as e:
            raise ImportError("the MCP server needs: pip install 'num2sql[mcp]'") from e

    roots = [Path(f).expanduser().resolve() for f in folders]
    kept: dict[tuple, Checker] = {}

    def checker(path: str, table: str | None) -> Checker:
        p = Path(path).expanduser()
        p = (p if p.is_absolute() else roots[0] / p).resolve()
        if not any(p.is_relative_to(r) for r in roots):
            raise ValueError(f"{path} is outside the folders this server may read: {', '.join(map(str, roots))}")
        key = (str(p), table, os.path.getmtime(p) if p.exists() else 0)
        if key not in kept:
            while len(kept) >= 4:
                kept.pop(next(iter(kept)))
            kept[key] = Checker(str(p), table)
        return kept[key]

    m = MCPServer("num2sql", **about, instructions=(
        "Checks numbers against a data file. Use check_numbers on any text with figures before you give it to the user: "
        "'found' numbers are traced to a query, 'differs' means the data says something else, 'none' that no query was found for the number, 'unsure' needs a person. "
        "'differs' and 'none' are no proof of a mistake: the number may need a longer query than the ones that were tried. "
        "Use find_query to explain where one number comes from and explain_gap when two totals disagree."))

    def tool(f):
        """Register a tool. The assistant gets to read what went wrong, so that it can try again."""
        @wraps(f)
        def run(*args, **kwargs):
            try:
                return f(*args, **kwargs)
            except (ValueError, OSError, ImportError) as e:
                raise ToolError(str(e)) from e
        return m.tool()(run)

    @tool
    def check_numbers(text: str, data_path: str, table: str | None = None) -> dict:
        """Trace every number in a text back to a SQL query on the data file, and flag the numbers without a match."""
        return checker(data_path, table).check(text).as_dict()

    @tool
    def find_query(sentence: str, data_path: str, number: str | None = None, table: str | None = None) -> dict:
        """Find the SQL query that produced one number. Give the sentence the number was written in, and the number if there are several."""
        return checker(data_path, table).find(sentence, number).as_dict()

    @tool
    def explain_gap(total_a: str, total_b: str, data_path: str, column: str | None = None, table: str | None = None) -> dict:
        """Two totals should be equal and are not. Find the group of rows that makes up the difference."""
        return {"explanations": [x.as_dict() for x in checker(data_path, table).gap(total_a, total_b, column)]}

    @tool
    def describe_data(data_path: str, table: str | None = None) -> dict:
        """Columns of a data file, with their kind and some values."""
        t = checker(data_path, table).table
        some = {d.col: [t.label(d, i) for i in range(min(8, d.n))] for d in t.dims if d.part == ""}
        return {"table": t.name, "rows": t.n, "columns": [{"name": c, "kind": k, "values": some.get(c, [])} for c, k in t.kinds.items()]}

    return m
