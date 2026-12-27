import sqlite3

import duckdb
import pytest

from num2sql import Checker, Table


def test_types_are_guessed_and_empty_markers_are_empty(messy):
    t = messy.table
    assert t.kinds == {'Say "hi"': "text", "Paid on": "date", "المدينة": "text", "Score": "text", "Is member": "number",
                       "Year": "number", "Fee ($)": "number", "Visits": "number"}
    assert "Score" in {m.col for m in t.measures}, "one repeated header must not hide a column of numbers"
    assert t.n == 400


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_encodings(tmp_path, encoding):
    f = tmp_path / "x.csv"
    f.write_bytes("café;n\ncrème;1\nthé;2\n".encode(encoding))
    t = Table.load(f)
    assert list(t.kinds) == ["café", "n"] and t.n == 2


def test_arabic_windows_file(tmp_path):
    f = tmp_path / "x.csv"
    f.write_bytes("المدينة,المبيعات\nالقاهرة,5\nالجيزة,7\n".encode("cp1256"))
    t = Table.load(f)
    assert list(t.kinds) == ["المدينة", "المبيعات"] and t.dims[0].values == ["القاهرة", "الجيزة"]


def test_other_sources(tmp_path):
    con = duckdb.connect(str(tmp_path / "d.duckdb"))
    con.execute("CREATE TABLE sales AS SELECT i AS n, i % 3 AS k FROM range(10) r(i)")
    con.execute("CREATE TABLE other AS SELECT 1 AS x")
    con.execute(f"COPY sales TO '{tmp_path / 's.parquet'}'")
    con.execute(f"COPY sales TO '{tmp_path / 's.json'}'")
    con.close()
    lite = sqlite3.connect(tmp_path / "s.db")
    lite.execute("CREATE TABLE sales (n INTEGER, k INTEGER)")
    lite.executemany("INSERT INTO sales VALUES (?, ?)", [(i, i % 3) for i in range(10)])
    lite.commit()
    lite.close()
    for c in (Checker(tmp_path / "d.duckdb", "sales"), Checker(tmp_path / "s.parquet"), Checker(tmp_path / "s.json"), Checker(tmp_path / "s.db"),
              Checker(tmp_path / "d.duckdb", query="SELECT n FROM sales")):
        assert c.find("The total is 45").best.value == 45
    with pytest.raises(ValueError, match="say which table"):
        Table.load(tmp_path / "d.duckdb")


def test_the_database_file_is_free_again(tmp_path):
    file = str(tmp_path / "d.duckdb")
    with duckdb.connect(file) as con:
        con.execute("CREATE TABLE sales AS SELECT i AS n FROM range(10) r(i)")
    kept = [Checker(file), Checker(file, query="SELECT n * 2 AS n FROM sales")]
    with duckdb.connect(file) as con:  # somebody else can write to it
        con.execute("INSERT INTO sales VALUES (100)")
    assert [c.table.n for c in kept] == [10, 10]
    assert Checker(file).table.n == 11


def test_sqlite(tmp_path):
    """Read by Python itself: nothing has to be downloaded, and the query is in the language of SQLite."""
    lite = sqlite3.connect(tmp_path / "shop.db")
    lite.execute("CREATE TABLE sales (day TEXT, city TEXT, amount REAL, pieces INTEGER)")
    lite.executemany("INSERT INTO sales VALUES (?, ?, ?, ?)", [("2024-01-05", "Cairo", 10.5, 1), ("2024-02-05", "Giza", 1e-05, None), (None, "Cairo", None, 3)])
    lite.execute("CREATE TABLE notes (x)")
    lite.commit()
    lite.close()
    t = Table.load(tmp_path / "shop.db", "sales")
    assert t.kinds == {"day": "date", "city": "text", "amount": "number", "pieces": "number"}
    assert t.con.execute("SELECT sum(amount), sum(pieces), count(amount) FROM sales").fetchone() == (10.50001, 4, 2)
    assert not t.con.execute("SELECT loaded FROM duckdb_extensions() WHERE extension_name = 'sqlite_scanner'").fetchone()[0]
    assert Table.load(tmp_path / "shop.db", query="SELECT ifnull(pieces, 0) AS p FROM sales").n == 3
    with pytest.raises(ValueError, match="say which table to read: sales, notes"):
        Table.load(tmp_path / "shop.db")
    con = duckdb.connect(str(tmp_path / "duck.db"))  # the same ending, another kind of file
    con.execute("CREATE TABLE sales AS SELECT 5 AS n")
    con.close()
    assert Table.load(tmp_path / "duck.db").n == 1


def test_excel_with_the_same_name_twice(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    for row in (["City", "Sales", "sales", None], ["Cairo", 10, 1, "x"], ["Giza", 20.5, 2, None]):
        book.active.append(row)
    book.save(tmp_path / "two.xlsx")
    t = Table.load(tmp_path / "two.xlsx")
    assert list(t.kinds) == ["City", "Sales", "sales_1", "column4"]
    assert t.con.execute("SELECT sum(Sales), sum(sales_1) FROM two").fetchone() == (30.5, 3)


def test_excel_and_pandas(tmp_path):
    pytest.importorskip("openpyxl")
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"city": ["Cairo", "Giza", "Cairo"], "sales": [10.5, 20, 30]})
    df.to_excel(tmp_path / "s.xlsx", index=False)
    for source in (df, tmp_path / "s.xlsx"):
        assert Checker(source).find("Cairo sales were 40.5").best.filters == [("city", "Cairo")]


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        Table.load("nowhere.csv")


def test_empty_and_tiny_files(tmp_path):
    f = tmp_path / "one.csv"
    f.write_text("a,b\n1,x\n", encoding="utf-8")
    assert Checker(f).find("There is 1 row").verdict in ("found", "unsure")
    f.write_text("a,b\n", encoding="utf-8")
    assert Checker(f).find("There are 7 rows").verdict == "none"


def almost_empty(path):
    """3,000 rows. Three columns hold a few values, one holds nothing."""
    paid, off, code = {7: "03.02.2024", 1001: "17.02.2024", 1504: "28.11.2024", 2009: "30.11.2024"}, {8: "5", 1003: "7.5", 2011: "10"}, {9: "x"}
    rows = [f"{i},{paid.get(i, '')},{off.get(i, '')},{code.get(i, 'NA')}," for i in range(3000)]
    path.write_text("Order,Paid on,Discount,Code,Nothing\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_almost_empty_columns(tmp_path):
    """A sample of the rows has none of their values. They still are dates and numbers."""
    t = Table.load(almost_empty(tmp_path / "few.csv"))
    assert t.kinds == {"Order": "number", "Paid on": "date", "Discount": "number", "Code": "text", "Nothing": "text"}
    c = Checker(t)
    assert c.find("Discounts came to 22.5").best.value == 22.5
    assert c.find("2 orders were paid in November 2024").best.value == 2
