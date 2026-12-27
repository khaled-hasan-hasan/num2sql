import pytest

import num2sql
from num2sql import Checker
from num2sql.report import claims, passages


def q(c, sql):
    return c.table.con.execute(sql).fetchone()[0]


def test_finds_a_total(orders):
    a = orders.find(f"Total sales reached ${q(orders, 'SELECT sum(amount) FROM orders') / 1e6:.2f} million")
    assert a.verdict == "found" and a.best.sql == 'SELECT sum("amount") FROM "orders"'


def test_finds_two_filters(orders):
    v = q(orders, "SELECT sum(amount) FROM orders WHERE city = 'Cairo' AND channel = 'Online'")
    a = orders.find(f"Online sales in Cairo were {v:,.0f}")
    assert a.verdict == "found" and {("city", "Cairo"), ("channel", "Online")} == set(a.best.filters)


def test_finds_growth(orders):
    v = q(orders, "SELECT 100 * (sum(amount) FILTER (year(order_date) = 2024) / sum(amount) FILTER (year(order_date) = 2023) - 1) FROM orders")
    a = orders.find(f"Revenue {'grew' if v > 0 else 'fell'} {abs(v):.1f}% in 2024")
    assert a.verdict == "found" and a.best.kind == "growth"


def test_three_filters(budget):
    v = q(budget, "SELECT sum(Spent) FROM budget WHERE Department = 'Police' AND Kind = 'Overtime' AND \"Fiscal year\" = 2024")
    a = budget.find(f"Police spent {v:,} on overtime in 2024")
    assert a.verdict == "found" and len(a.best.filters) == 3 and a.best.column == "Spent"


def test_two_columns(budget):
    where = "FROM budget WHERE Kind = 'Overtime'"
    over = q(budget, f"SELECT 100.0 * sum(Spent) / sum(Budget) - 100 {where}")
    a = budget.find(f"Overtime ended {over:.0f}% over budget")
    assert a.best.sql == 'SELECT 100.0 * sum("Spent") / sum("Budget") - 100 FROM "budget" WHERE "Kind" = \'Overtime\''
    gap = q(budget, f"SELECT sum(Spent) - sum(Budget) {where}")
    a = budget.find(f"Overtime cost {gap:,} more than its budget")
    assert a.best.kind == "gap" and a.best.filters == [("Kind", "Overtime")] and a.best.value == gap


def test_the_year_is_missing_from_the_sentence(budget):
    """The number is right for one year only, and the sentence forgot to say which."""
    v = q(budget, "SELECT sum(Spent) - sum(Budget) FROM budget WHERE Kind = 'Overtime' AND \"Fiscal year\" = 2023")
    a = budget.find(f"Overtime was {v:,} over budget")
    assert a.verdict == "unsure" and a.best.value == v and a.best.assumes == ["Fiscal year is 2023"]


def test_rows_without_a_value(messy):
    v = q(messy, "SELECT 100.0 * sum(CASE WHEN \"Paid on\" IS NULL THEN Visits END) / sum(Visits) FROM messy_data")
    a = messy.find(f"{v:.1f}% of visits have no paid date")
    assert a.best.sql == 'SELECT 100.0 * sum(CASE WHEN "Paid on" IS NULL THEN "Visits" ELSE 0 END) / sum("Visits") FROM "messy_data"'


def test_another_number_altogether(orders):
    """No query comes near: do not offer one that is a thousand times smaller as the right number."""
    assert orders.find("Cairo sold 77,123,456,789 of phones online").verdict == "none"


def test_per_unit(orders):
    v = q(orders, "SELECT sum(amount) / count(DISTINCT CAST(order_date AS DATE)) FROM orders")
    a = orders.find(f"We take in ${v:,.0f} per day")
    assert a.best.sql == 'SELECT 1.0 * sum("amount") / count(DISTINCT CAST("order_date" AS DATE)) FROM "orders"'


def test_the_largest_groups(orders):
    v = q(orders, "SELECT 100 * sum(v) / (SELECT sum(amount) FROM orders) FROM "
                  "(SELECT sum(amount) AS v FROM orders GROUP BY product ORDER BY v DESC LIMIT 2)")
    a = orders.find(f"The top 2 products make {v:.0f}% of sales")
    assert a.verdict == "found" and a.best.kind == "top" and "largest values of product" in a.best.says


def test_a_wrong_number_is_not_accepted(orders):
    a = orders.find("About 12% of orders were cancelled")
    assert a.verdict == "differs"
    assert a.best.filters == [("status", "Cancelled")] and 3 < a.best.value < 8


def test_an_unmentioned_filter_never_gets_a_tick(orders):
    v = q(orders, "SELECT sum(amount) FROM orders WHERE city = 'Aswan'")
    a = orders.find(f"The amount was {v:,.2f}")
    assert a.verdict == "unsure" and a.chance < 0.05
    assert next(x for x in a.queries if x.fits).assumes == ["city is Aswan"]
    assert "the sentence does not say: city is Aswan" in str(a)


def test_a_lucky_match_does_not_hide_a_wrong_number(orders):
    # Tanta happens to have 11.9% of the cancelled orders. Nobody said Tanta.
    a = orders.find("About 12% of orders were cancelled")
    assert any(x.fits for x in a.queries) and a.verdict == "differs"


def test_a_filter_that_changes_nothing_is_left_out(orders):
    r = orders.check("Online sales did well. We sell 5 products.")
    assert [a.verdict for a in r] == ["found"] and r[0].best.filters == []


def test_another_figure_needs_a_sentence_about_it(orders, tmp_path):
    f = tmp_path / "sales.csv"
    f.write_text("City,Orders,Revenue,Month\nCairo,120,25000.25,January\nGiza,80,12500.5,March\nCairo,40,12700,March\nTanta,70,60000,May\n", encoding="utf-8")
    c = Checker(f)
    a = c.find("We lost 7,777 clients in March.")  # nothing here is about clients
    assert a.verdict == "none" and "nothing in this data gives this number" in str(a)
    assert orders.find("The office in Cairo has 45 employees.").verdict == "none"
    a = c.find("Giza had 81 orders.")
    assert a.verdict == "differs" and a.best.value == 80
    a = c.find("Giza paid $13,500 for its orders.")  # an amount of money, so nothing about the orders is left out
    assert a.verdict == "differs" and a.best.value == 12500.5
    a = c.find("Giza accounts for 40% of revenue.")  # not the share of the rows, which leaves out the revenue
    assert a.verdict != "differs" or a.best.kind == "share"


def test_check_reads_a_report(orders):
    total = q(orders, "SELECT sum(amount) FROM orders")
    giza = q(orders, "SELECT count(*) FROM orders WHERE city = 'Giza'")
    text = f"# Sales in 2024\n\nTotal sales reached ${total / 1e6:.2f} million.\n\n- Giza placed {giza} orders\n- About 12% of orders were cancelled\n"
    r = orders.check(text)
    assert [a.verdict for a in r] == ["found", "found", "differs"]
    assert len(r.wrong) == 1 and "3 numbers: 2 traced" in str(r)
    assert r.as_dict()["numbers"][0]["queries"][0]["sql"].startswith("SELECT sum")


def test_check_reads_markdown_tables(orders):
    rows = orders.table.con.execute("SELECT city, count(*) FROM orders GROUP BY 1").fetchall()
    text = "| city | orders |\n|---|---|\n" + "\n".join(f"| {c} | {n} |" for c, n in rows)
    r = orders.check(text)
    assert len(r) == len(rows) and all(a.verdict == "found" for a in r)


def test_arabic(messy):
    v = q(messy, "SELECT count(*) FROM \"messy_data\" WHERE \"المدينة\" = 'القاهرة'")
    a = messy.find(f"عدد الزيارات في القاهرة {v}")
    assert a.best.filters == [("المدينة", "القاهرة")] and a.best.fits


def test_arabic_report_on_english_data(orders):
    """The usual case: the report is in Arabic, the column names and values are not."""
    v = q(orders, "SELECT sum(amount) FROM orders WHERE city = 'Cairo' AND channel = 'Online'")
    a = orders.find(f"وصلت مبيعات الأونلاين في القاهرة إلى {v:,.0f} جنيه")
    assert a.verdict == "found" and {("city", "Cairo"), ("channel", "Online")} == set(a.best.filters)
    r = orders.check("المبيعات زادت 31٪ في 2024. حوالي 12٪ من الطلبات اتلغت.")
    assert [x.verdict for x in r] == ["found", "differs"] and r[1].best.filters == [("status", "Cancelled")]


def test_what_counts_as_a_claim():
    got = lambda s: [n.text for n in claims(s)]
    assert got("In 2024 we had 12 shops, one of them new, by 3 May 2024 at 10:30") == ["12"]
    assert got("Q3 revenue was 1.2 million") == ["1.2 million"]
    assert got("The top 10 shops made 40%") == ["40%"]


def test_passages_keep_the_headline():
    p = passages("# Title\n\n## Part\nFirst one. Second with 3.5 million. Third")
    assert [x[0] for x in p] == ["First one.", "Second with 3.5 million.", "Third"]
    assert "Title" in p[1][1] and "Part" in p[1][1] and "First one." in p[1][1]


def test_which_number(orders):
    with pytest.raises(ValueError, match="which number"):
        orders.find("12 of 40 shops")


def test_gap_finds_the_group_that_was_left_out(orders):
    total = round(q(orders, "SELECT sum(amount) FROM orders"), 2)
    less = round(total - q(orders, "SELECT sum(amount) FROM orders WHERE status = 'Refunded'"), 2)
    best = orders.gap(total, less)[0]
    assert best.filters == [("status", "Refunded")] and best.column == "amount"


def test_gap_finds_repeated_rows(orders):
    total = round(q(orders, "SELECT sum(amount) FROM orders"), 2)
    once = round(q(orders, "SELECT sum(amount) FROM (SELECT DISTINCT * FROM orders)"), 2)
    assert orders.gap(total, once)[0].kind == "copies"
    assert orders.gap(3017, 3000)[0].kind == "copies"


def test_gap_says_nothing_rather_than_guess(orders):
    assert orders.gap(1_000_000.11, 999_876.98) == []


def test_one_line(tmp_path):
    f = tmp_path / "cities.csv"
    f.write_text("city,people\nCairo,10\nGiza,20\n", encoding="utf-8")
    assert num2sql.find("30 people live here", f).best.sql == 'SELECT sum("people") FROM "cities"'


def test_tables_with_tabs(orders):
    """Tables copied from Excel, Word or a chat window arrive with tabs between the cells."""
    got = passages("Sales\n\nCity\tOrders\tTotal  amount\nCairo\t1,204\t$543,714\n\nCancelled orders\t168\n•\tRefunds cost  us 5.")
    assert [x[0] for x in got] == ["Sales", "City Cairo, Orders: 1,204", "City Cairo, Total amount: $543,714", "Cancelled orders: 168", "Refunds cost us 5."]


def test_the_wrong_direction_is_a_mistake(orders):
    """Sales grew 31% in 2024. Whoever writes that they fell 31% is wrong."""
    assert orders.find("Sales grew 31% in 2024.").verdict == "found"
    a = orders.find("Sales fell 31% in 2024.")
    assert a.verdict == "differs" and a.best.kind == "growth" and a.best.value == pytest.approx(30.946, abs=1e-3)


@pytest.mark.parametrize("text", ["Sales were down 31% on 2023.", "Compared with 2023, sales fell by 31%.", "Sales fell 31% last year.",
                                  "Sales fell 31%.", "In 2024 sales were 31% lower than in 2023.", "انخفضت المبيعات بنسبة 31% في 2024."])
def test_the_wrong_direction_in_other_words(orders, text):
    a = orders.find(text, "31%")
    assert a.verdict == "differs" and a.best.kind == "growth" and a.best.value == pytest.approx(30.946, abs=1e-3)


@pytest.mark.parametrize("text", ["Sales went from $598,600 in 2023 to $783,900 in 2024, a rise of 31%.",
                                  "ارتفعت المبيعات من 598,600 في 2023 إلى 783,900 في 2024، بزيادة 31%."])
def test_from_one_level_to_another(orders, text):
    """The number after "from" and "to" is a total of its own. Only "a rise of 31%" is a change."""
    got = orders.check(text)
    assert [a.best.kind for a in got] == ["sum", "sum", "growth"] and all(a.fits > 0.5 for a in got)


def test_the_growth_itself_came_to(orders):
    assert orders.find("Sales growth came to 31% in 2024.").best.kind == "growth"


def test_a_fall_is_no_share(orders):
    """5% of the orders came in March 2024, but that is not what "fell 5%" says."""
    assert orders.find("Sales fell 5% in March 2024.").best.kind == "growth"


def test_refunds_are_stored_with_a_minus(tmp_path):
    f = tmp_path / "sales.csv"
    f.write_text("day,kind,amount\n" + "".join(f"2024-01-{1 + i % 28:02},{'Refund' if i % 5 == 0 else 'Sale'},{-10 - i / 4 if i % 5 == 0 else 100 + i / 4}\n" for i in range(200)))
    c = num2sql.Checker(f)
    a = c.find("Refunds cost us $1,375.")
    assert a.verdict == "found" and a.best.value == pytest.approx(-1375)
    assert c.find("Sales brought in $1,375.").verdict != "found"


def test_an_order_number_is_no_money(orders):
    assert not any(q.column == "order_id" and q.kind != "distinct" for q in orders.find("An order was worth $1,500.").queries)


def test_gap_between_rounded_totals(orders):
    """The repeated rows are worth 4,820.22. Both totals were rounded to whole pounds."""
    best = orders.gap("1,382,521", "1,377,701")[0]
    assert best.kind == "copies" and best.value == pytest.approx(4820.22)


def test_gap_is_another_column(tmp_path):
    f = tmp_path / "sales.csv"
    f.write_text("day,net,postage\n" + "".join(f"2024-01-{1 + i % 28:02},{100 + i / 4},{3 + i % 7 / 10}\n" for i in range(200)))
    c = num2sql.Checker(f)
    net, postage = c.table.con.execute(f"SELECT sum(net), sum(postage) FROM \"{c.table.name}\"").fetchone()
    best = c.gap(f"{net + postage:,.2f}", f"{net:,.2f}")[0]
    assert best.says == "Total postage" and best.value == pytest.approx(postage)


def test_gap_in_a_number_of_rows_is_exact(orders):
    assert orders.gap("3,017", "3,000")[0].kind == "copies", "17 rows are there twice"
    for other in ("2,995", "2,900", "2,451"):
        assert all(abs(x.value) == 3017 - int(other.replace(",", "")) for x in orders.gap("3,017", other))


def test_fractions_written_as_percentages(tmp_path):
    """A discount of 0.125 in the data is 12.5% in the report."""
    f = tmp_path / "deals.csv"
    f.write_text("rep,discount,revenue\n" + "".join(f"{'ABC'[i % 3]},{(i % 7) / 40},{100 + i}\n" for i in range(300)))
    c = num2sql.Checker(f)
    v = c.table.con.execute('SELECT 100 * avg(discount) FROM "deals"').fetchone()[0]
    a = c.find(f"The average discount was {v:.1f}%.")
    assert a.verdict == "found" and a.best.value == pytest.approx(v) and "100 * avg" in a.best.sql and a.best.shown.endswith("%")
    assert c.find("The average discount was 9.9%.").verdict == "differs"


def test_what_the_highest_is_about(orders):
    """The number is wrong, but the sentence says which figure it should have been."""
    top = orders.table.con.execute('SELECT max(amount), median(amount) FROM "orders"').fetchone()
    a = orders.find(f"The highest amount was ${top[0] * 1.2:,.0f}.")
    assert a.verdict == "differs" and a.best.kind == "max" and a.best.value == pytest.approx(top[0])
    a = orders.find(f"The median amount was ${top[1] * 1.3:,.0f}.")
    assert a.verdict == "differs" and a.best.kind == "median"


def test_two_numbers_of_one_sentence_are_two_figures(orders):
    """1,204 orders from Cairo explain the second number. They are no correction for the first."""
    a, b = orders.check("We had 5,120 orders, and 1,204 of them came from Cairo.")
    assert b.verdict == "found"
    assert a.verdict in ("differs", "none") and (a.best is None or a.best.sql != b.best.sql)
