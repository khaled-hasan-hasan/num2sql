"""num2sql: text-to-SQL, backwards. Give it a number and your data, get the query that produced it."""

from .numbers import Number, find_numbers, parse
from .query import Query
from .report import Answer, Checker, Report, check, find, gap
from .table import Table

__version__ = "0.1.0"
__all__ = ["Answer", "Checker", "Number", "Query", "Report", "Table", "check", "find", "find_numbers", "gap", "parse"]
