# The tests, and how to run them again

Every figure in the [README](../README.md) comes from here. You need about 500 MB of space, four processor cores and ten minutes.

```bash
pip install -e "..[all]" scipy
sh get_data.sh                       # the articles and WikiSQL, from their publishers

python articles.py build             # all candidates for the 392 numbers
python wikisql.py lessons            # 3,000 training questions
python articles.py save              # learn, and write src/num2sql/weights.json
python articles.py folds             # learn 8 times, each time without some of the articles
python articles.py test              # judge each number by weights that never saw its article

python tabfact.py                    # 100 statements about Wikipedia tables
python wikisql.py dev                # 600 questions, for looking at mistakes
python wikisql.py test 1000          # the 1,000 questions I kept aside
python business.py                   # invented business tables, already in this folder
```

## Published articles

392 numbers from 53 articles, with the right query for each, written by the authors of [AggChecker](https://arxiv.org/abs/1804.07686) (SIGMOD 2019) and released with [CEDAR](https://github.com/TharushiJay/CEDAR) (VLDB 2025). 48 of the numbers are wrong. [`results/articles.csv`](results/articles.csv) has the answer to each number, so you can count for yourself.

| | Top 1 | Top 3 | Top 5 | Top 10 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| One number at a time | 70.9% | 82.9% | 85.5% | 88.8% | 67.6% | 52.1% | 58.8% |
| With the rest of the article | 73.0% | 82.1% | 84.4% | 87.8% | 64.9% | 50.0% | 56.5% |
| AggChecker | 58.4% | | 68.4% | 68.9% | 36.2% | 70.8% | 47.9% |
| CEDAR | | | | | 59.7% | 89.6% | 71.7% |

Top 1 to 10 is the place of the right query. Precision and recall are about the wrong numbers: how many of the warnings were right, and how many of the wrong numbers got one.

How I counted:

- A query is right when it uses the same rows and the same column and gives the same value.
- For 13 of the 392 numbers the right query is not among the candidates at all. They count as misses.
- An article can have several parts. They always stay together, so the weights never saw any part of it.
- `differs` and `none` both count as a warning. `unsure` does not.
- I chose the features while looking at mistakes on these same articles. Only the weights are new to an article, the design is not. That makes these figures a little too good.

## Questions kept aside

[WikiSQL](https://github.com/salesforce/WikiSQL) has questions about Wikipedia tables with the right SQL. num2sql gets the question and its answer, and has to find the query. I looked at mistakes on the 600 development questions. The 1,000 test questions were kept aside and scored when the engine was finished.

| | Top 1 | Top 3 | Top 5 | Says `found` | Right when it does |
|---|---:|---:|---:|---:|---:|
| 600 development questions | 89.3% | 94.5% | 95.3% | 414 | 98.8% |
| 1,000 questions kept aside | 86.5% | 92.0% | 93.0% | 664 | 99.1% |

## Statements about Wikipedia tables

100 statements from TabFact, as released with CEDAR, 34 of them wrong. Precision 64.7%, recall 32.4%, F1 43.1%. It gave 39 ticks, and 2 of them were on a wrong statement. Many of these statements compare two rows, and num2sql can't do that yet.

## Invented business tables

`business/` has five tables and 64 sentences with 68 numbers. I made them up, so this proves less than the articles.

| | `found` | `unsure` | `differs` | `none` |
|---|---:|---:|---:|---:|
| 68 right numbers | 62 | 6 | 0 | 0 |
| 192 wrong numbers | 2 | 32 | 122 | 36 |

All 62 ticks on right numbers had the right query. 115 of the 122 suggested figures were the right ones.
