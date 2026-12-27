# num2sql

**Text-to-SQL, backwards. Give it a number and your data, and it finds the query that produced it.**

AI writes the report now, and some of its numbers are wrong. num2sql reads the text, looks for the SQL behind every number in it, and marks the numbers it can't match. It uses no LLM and no API key, and your data stays on your machine. It reads English and Arabic.

[Try it in your browser](https://smartdatavisions.online/num2sql/) · [How well it works](#how-well-it-works) · [Use it from an AI assistant](#from-an-ai-assistant-mcp)

```console
$ num2sql check report.md orders.csv
11 numbers: 8 traced to a query, 1 without a match, 2 uncertain

✓ $1.38 million — Total amount = 1,382,521.19
    SELECT sum("amount") FROM "orders"
✓ $543,714 — Total amount where city is Cairo = 543,714.23
    SELECT sum("amount") FROM "orders" WHERE "city" = 'Cairo'
? 64% — not certain. It could be:
     75%  Share of rows where channel is Online, among rows where city is Cairo = 64.29%
      3%  Share of rows where channel is Online, among rows where order_date is May 2024 = 63.89%
✗ 612 — the closest query gives 566: Rows where city is Alexandria
    SELECT count(*) FROM "orders" WHERE "city" = 'Alexandria'
```

The report and the data are in [`examples/`](https://github.com/khaled-hasan-hasan/num2sql/tree/main/examples). They are invented: `make_orders.py` makes them. Some answers are left out above.

## Install

```bash
pip install "num2sql[all] @ git+https://github.com/khaled-hasan-hasan/num2sql"
```

It needs Python 3.10 or newer. `[all]` adds Excel files, SQL for other databases and the MCP server. Without it you only get DuckDB and NumPy.

## Use it

It reads CSV, TSV, Parquet, JSON and Excel files, and tables in DuckDB and SQLite files.

**Where does this number come from?**

```console
$ num2sql find 'Cairo brought in $543,714' orders.csv --dialect tsql
✓ $543,714 — Total amount where city is Cairo = 543,714.23
    SELECT sum("amount") FROM "orders" WHERE "city" = 'Cairo'

For tsql:
    SELECT SUM([amount]) FROM [orders] WHERE [city] = 'Cairo'
```

**Which numbers in this report are wrong?**

```bash
num2sql check report.md orders.csv --strict
```

With `--strict` the command fails when a number has no match, so a script can stop a report before anybody reads it. `--json` gives you everything as JSON.

**Two totals should be equal and are not. Which rows make the difference?**

```console
$ num2sql gap 1,382,521.19 1,339,139.10 orders.csv
Total amount where status is Refunded = 43,382.09  (85 rows)
    SELECT sum("amount") FROM "orders" WHERE "status" = 'Refunded'
```

**From Python**

```python
from num2sql import Checker

data = Checker("orders.csv")  # or a pandas DataFrame
report = data.check(open("report.md").read())

for answer in report.unmatched:
    print(answer)

data.find("Cairo brought in $543,714").best.sql
```

### From an AI assistant (MCP)

An assistant can check its own numbers before it gives you the text. Add this to the settings of Claude Desktop, Cursor or another MCP client:

```json
{
  "mcpServers": {
    "num2sql": { "command": "num2sql", "args": ["mcp", "/path/to/your/data"] }
  }
}
```

It gets four tools: `check_numbers`, `find_query`, `explain_gap` and `describe_data`. The server reads files in the folders you name and nowhere else. It never writes and never goes online.

## What the answers mean

| | |
|---|---|
| `found` ✓ | One query gives this number, and the words around the number point at it. |
| `unsure` ? | Several queries give this number, or the words are not clear enough. Somebody has to look. |
| `differs` ✗ | The sentence is clear, and the data gives another number for it. |
| `none` ✗ | No query was found for this number. It may be wrong, or need a longer query than the ones that were tried. |

## How it works

1. **Read the number the way it was written.** "$1.38 million" is anything between 1.375 and 1.385 million. "Nearly 60%" is a little less than 60%.
2. **Work out all the queries at once.** Counts, shares, totals, averages, the highest and the lowest, medians, distinct values, growth between two periods, ratios and top-k, with up to three filters. For a small file that is thousands of numbers, worked out in well under a second.
3. **Read the words around the number.** Column names and values that appear in the sentence, in its heading or in the lines above it count for a query. Words for the same thing count too: 2 MB of word vectors know that "revenue" is close to "sales".
4. **Weigh it all.** 78 weights, most of them learned from published examples, turn the evidence into a probability for each query. The numbers of one report also help each other: if ten of them are about 2024, the next one probably is too.

You can run every answer yourself, because every answer is a query.

## How well it works

The test is 392 numbers from 53 published articles, by the New York Times, FiveThirtyEight and others. Researchers wrote the right query for each of them by hand, and found that 48 of the numbers were wrong. Each article was judged by weights that had not learned from it.

| | Right query first | In the top 10 | Wrong numbers found | Warnings that were right |
|---|---:|---:|---:|---:|
| **num2sql** | **72.7%** | **87.8%** | 39.6% | **90.5%** |
| [AggChecker](https://arxiv.org/abs/1804.07686) (2019) | 58.4% | 68.9% | 70.8% | 36.2% |
| [CEDAR](https://github.com/TharushiJay/CEDAR) (2025, a team of large language models) | not published | not published | **89.6%** | 59.7% |

- When num2sql says `found`, the number is right in 177 of 180 cases, and the query is the right one in 170.
- It does not see every mistake. Of the 48 wrong numbers it pointed out 19, and 26 more came back as `unsure`. It gave 3 a tick.
- It is careful. 165 of the 344 right numbers came back as `unsure`, and 2 got a ✗.
- The other figure it gives with `differs` is only a suggestion. It made 8 on these articles, and 2 were right.

I looked at the mistakes on these articles while I built it, so your own text may do worse. For a test without that problem I kept 1,000 questions from [WikiSQL](https://github.com/salesforce/WikiSQL) out of the work completely. num2sql gets the question and the answer, and has to find the query. The right one came first in 87.9% of them. It said `found` 715 times and was right 708 times.

Reports in a company are shorter than newspaper articles. For those I wrote 64 sentences about five invented tables, in English and Arabic. That proves less, because I wrote them myself. All 64 ticks were right, 4 of the 68 numbers came back as `unsure`, and no right number got a ✗. Then I changed one number at a time, 192 in all. It pointed out 164 of them, gave 2 a tick, and suggested another figure 134 times, 124 of them right.

My own portfolio is a harder test, because many of its figures need a longer query, such as "customers who ordered more than once". I gave num2sql 85 sentences from it, all with right figures. It traced 32, was unsure about 26 and found no match for 27. So a ✗ is a question, not proof.

[`bench/`](https://github.com/khaled-hasan-hasan/num2sql/tree/main/bench) has the scripts, the result of each of the 392 numbers, and how to run it all again.

## What it can't do

- **More than one table.** Join them first, or give it a query with `--query`.
- **Numbers without words.** "Things went well: 42" does not say what was counted.
- **Judge the question.** A number can match the data and still leave out something important, such as refunds. That takes somebody who knows the business.
- **Every kind of query.** "Customers who ordered more than once", running totals, moving averages, "or" filters and comparisons between two groups of rows are not in there yet. A right number that needs one of them gets a ✗ or a ?.

## In the browser

[`js/`](https://github.com/khaled-hasan-hasan/num2sql/tree/main/js) has the same engine in JavaScript, without dependencies. The [web page](https://smartdatavisions.online/num2sql/) runs it, so files stay on your computer there as well. The tests compare the two versions: the same numbers have to get the same queries and the same answers.

## Help make it better

The most useful thing you can send is a sentence, a small table and the query it should have found. Please [open an issue](https://github.com/khaled-hasan-hasan/num2sql/issues) and leave out anything private.

```bash
git clone https://github.com/khaled-hasan-hasan/num2sql && cd num2sql
pip install -e ".[all]" pytest pandas ruff
pytest
```

## Licence

MIT. The word vectors come from [potion-base-2M](https://huggingface.co/minishlab/potion-base-2M), also MIT. [`NOTICE`](https://github.com/khaled-hasan-hasan/num2sql/blob/main/NOTICE) says what the weights were learned from.

Made by [Khaled Hasan](https://smartdatavisions.online/), a data analyst in Cairo.

<!-- mcp-name: io.github.khaled-hasan-hasan/num2sql -->
