"""64 sentences about five invented business tables, and the same sentences with a wrong number in them.

I wrote the tables and the sentences myself and looked at the mistakes while finishing the engine. So this shows what
to expect of short business sentences, but it proves less than the published articles.  python business.py [rounds]
"""

import collections
import json
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from num2sql import Checker

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "business")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def written(sentence: str, value: float) -> re.Match | None:
    """The place where the sentence gives this value, in thousands or millions perhaps."""
    for m in NUMBER.finditer(sentence):
        x, unit = float(m[0].replace(",", "")), 10.0 ** -len(m[0].partition(".")[2])
        if any(abs(x * k - value) <= 0.6 * unit * k for k in (1, 1e3, 1e6)):
            return m
    return None


def changed(m: re.Match, rnd: random.Random) -> str:
    """The same number, 3 to 60% higher or lower, written the same way."""
    x, digits = float(m[0].replace(",", "")), len(m[0].partition(".")[2])
    while True:
        new = f"{x * (1 + rnd.choice((-1, 1)) * rnd.uniform(0.03, 0.6)):{',' if ',' in m[0] or x >= 10000 else ''}.{digits}f}"
        if new != m[0]:
            return new


def test(job: tuple[str, list[dict], int]) -> tuple[collections.Counter, collections.Counter]:
    name, sentences, rounds = job
    data, rnd = Checker(os.path.join(HERE, name + ".csv")), random.Random(1)
    text = [x["sentence"] for x in sentences]
    right = collections.Counter()
    seen = data.check("\n\n".join(text))
    for one in sentences:
        for value in one["numbers"]:
            m = written(one["sentence"], value)
            a = next(a for a in seen if a.sentence.strip() == one["sentence"].strip() and a.number.start <= m.start() < a.number.end)
            right[a.verdict] += 1
            right["found, and the right query"] += a.verdict == "found" and abs(abs(a.best.value) - abs(value)) < 1e-4
    wrong = collections.Counter()
    for _ in range(rounds):
        for i, one in enumerate(sentences):
            value = one["numbers"][0]
            m = written(one["sentence"], value)
            s = one["sentence"][: m.start()] + changed(m, rnd) + one["sentence"][m.end() :]
            seen = data.check("\n\n".join([*text[:i], s, *text[i + 1 :]]))
            a = next(a for a in seen if a.sentence.strip() == s.strip() and a.number.start <= m.start() < a.number.end)
            wrong[a.verdict] += 1
            wrong["differs, with the right figure"] += a.verdict == "differs" and abs(abs(a.best.value) - abs(value)) < 1e-4
    return right, wrong


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with open(os.path.join(HERE, "sentences.json"), encoding="utf-8") as f:
        jobs = [(k, v, rounds) for k, v in json.load(f).items()]
    with ProcessPoolExecutor() as ex:
        got = list(ex.map(test, jobs))
    for title, k in (("right numbers", 0), ("wrong numbers", 1)):
        total = sum((x[k] for x in got), collections.Counter())
        print(f"{title}: {sum(total[v] for v in ('found', 'unsure', 'differs', 'none'))}")
        for v in ("found", "found, and the right query", "unsure", "differs", "differs, with the right figure", "none"):
            if v in total:
                print(f"  {v:32}{total[v]:4}")
