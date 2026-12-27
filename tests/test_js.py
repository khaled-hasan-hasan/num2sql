"""The JavaScript version must say what the Python version says."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from num2sql import Checker

from .test_table import almost_empty

ROOT = Path(__file__).parent.parent
TEXTS = {
    "orders": (ROOT / "examples" / "report.md").read_text(encoding="utf-8") + """
Sales fell 5% in March 2024. The top 2 products make 71% of sales. We take in $1,891 per day, or about 4 orders per day.
More than half of the orders in Giza were paid by card. المبيعات زادت 31٪ في 2024. حوالي 12٪ من الطلبات اتلغت.
في ٢٠٢٤ وصل عدد طلبات القاهرة إلى ٦٦٢، ومبيعاتها ٣١٢٬٨٨٠. From 2023-01-01 to 31/12/2024 there are 5 products. Phones sold online in Cairo in 2024 brought in $60,000. Between 2023 and 2024 we had 3,017 orders.

City\tOrders\tTotal  amount
Cairo\t1,204\t$543,714
Giza\t700\t

Cancelled orders\t168
•\tRefunds cost  us **$43,382**.""",
    "tables": """| Year | Sales | Orders |
|---|---|---|
| 2023 | $598,634 | 1,345 |
| 2024 | $783,887 | 1672 |

| الشهر | المبيعات |
|---|---|
| 2024-03 | 71,706 |
| مايو 2024 | 71,706 |
| Mar-24 | ٧١٬٧٠٦ |

القاهرة باعت بـ543,714 جنيهًا، و45% منها أونلاين فقط. المبيعات وصلت إلى 1.38 مليوناً، يعني حوالي نصف مليون في السنة. العميل رقم 14646 اشترى خمسة وعشرين طلبًا في شهر 3.
Cairo sold for $66,516 in Q4 2024. Sales in May 2024 were $71,706. نسبة الإلغاءات %5 أو 25 ألفا.""",
    "budget": "Overtime ended 48% over budget. Police spent 1,151,295 on overtime in 2024. Overtime was 1,286,512 over budget. "
              "The Library spent 2% less than its budget. Salaries were 33% of the rows. Fire has 9 rows. Benefits ended 3% under. "
              "Police, 2023-24: $1,500,000. In FY24 Fire spent $1.2 million. Parks had 3 rows in 2022/23. الشرطة تجاوزت ميزانيتها بنسبة 12%.",
    "messy": "11.4% of visits have no paid date. In July 2022, 14 people came from الجيزة. The highest score was 24.75. "
             "There were over 100 members since 2018. 45 rows have no paid date. The average fee was $4,961.",
}


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("which", TEXTS)
def test_same_answers(which, request, tmp_path):
    c = request.getfixturevalue("orders" if which == "tables" else which)
    text = tmp_path / "text.md"
    text.write_text(TEXTS[which], encoding="utf-8")
    data = ROOT / "examples" / "orders.csv" if which in ("orders", "tables") else c.file
    out = subprocess.run(["node", str(ROOT / "js" / "check.mjs"), str(text), str(data)], capture_output=True, text=True, encoding="utf-8")
    assert not out.returncode, out.stderr
    mine, theirs = c.check(TEXTS[which]), json.loads(out.stdout)
    assert [a.number.text for a in mine] == [b["number"] for b in theirs]
    for a, b in zip(mine, theirs):
        assert (a.verdict, a.best.sql) == (b["verdict"], b["sql"]), a.sentence
        assert b["fits"] == pytest.approx(a.fits, abs=2e-3)
        assert b["value"] == pytest.approx(a.best.value, rel=1e-9)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("pair", [("1,382,521.19", "1,339,139.10"), ("1,382,521", "1,377,701"), ("3,017", "2,451"), ("$1.38 million", "$0.84 million"), ("3,017", "3,000")])
def test_same_gaps(pair, orders):
    data = ROOT / "examples" / "orders.csv"
    out = subprocess.run(["node", str(ROOT / "js" / "check.mjs"), "--gap", *pair, str(data)], capture_output=True, text=True, encoding="utf-8")
    assert not out.returncode, out.stderr
    mine, theirs = orders.gap(*pair), json.loads(out.stdout)
    assert [(a.sql, round(a.value, 4)) for a in mine] == [(b["sql"], round(b["value"], 4)) for b in theirs]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_almost_empty_columns(tmp_path):
    words = "Discounts came to 22.5. 2 orders were paid in November 2024. There are 3,000 orders and 1 of them has the code x."
    data, text = almost_empty(tmp_path / "few.csv"), tmp_path / "text.md"
    text.write_text(words, encoding="utf-8")
    out = subprocess.run(["node", str(ROOT / "js" / "check.mjs"), str(text), str(data)], capture_output=True, text=True, encoding="utf-8")
    assert not out.returncode, out.stderr
    assert [(a.verdict, a.best.sql) for a in Checker(data).check(words)] == [(b["verdict"], b["sql"]) for b in json.loads(out.stdout)]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_another_figure_needs_a_sentence_about_it(tmp_path):
    words = "We lost 7,777 clients in March. Giza had 81 orders. Giza accounts for 40% of revenue. The office in Cairo has 45 employees. Total revenue was 99,900."
    data, text = tmp_path / "sales.csv", tmp_path / "text.md"
    data.write_text("City,Orders,Revenue,Month\nCairo,120,25000,January\nGiza,80,12500,March\nCairo,40,12700,March\nTanta,70,60000,May\n", encoding="utf-8")
    text.write_text(words, encoding="utf-8")
    out = subprocess.run(["node", str(ROOT / "js" / "check.mjs"), str(text), str(data)], capture_output=True, text=True, encoding="utf-8")
    assert not out.returncode, out.stderr
    mine = [a.verdict for a in Checker(data).check(words)]
    assert mine == [b["verdict"] for b in json.loads(out.stdout)] and mine[:2] == ["none", "differs"]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_layout_of_a_table(tmp_path):
    """The page shows the report line by line. The dashes under the names of a Markdown table are not a line."""
    run = tmp_path / "run.mjs"
    run.write_text(f"""import {{ readFileSync }} from "node:fs";
import {{ layout, setup }} from "{(ROOT / "js" / "num2sql.js").as_uri()}";
const b = readFileSync("{(ROOT / "js" / "words.bin").as_posix()}");
setup(JSON.parse(readFileSync("{(ROOT / "js" / "tables.json").as_posix()}", "utf8")), b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
console.log(JSON.stringify(layout("# Sales\\n\\n| City | Orders |\\n|---|---:|\\n| Giza | 80 |\\n| Cairo | 160 |").map((l) => [l.what, l.cells ?? l.text, l.marks.length])));""", encoding="utf-8")
    out = subprocess.run(["node", str(run)], capture_output=True, text=True, encoding="utf-8")
    assert not out.returncode, out.stderr
    assert [x for x in json.loads(out.stdout) if x[0] == "row"] == [["row", ["City", "Orders"], 0], ["row", ["Giza", "80"], 1], ["row", ["Cairo", "160"], 1]]
