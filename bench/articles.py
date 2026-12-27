"""Learn from the 392 claims, and test on articles the weights have never seen.

python articles.py build    candidates and features for every claim, kept in work/
python articles.py save     learn from all claims and write src/num2sql/weights.json
python articles.py folds    learn 8 times, each time without a different eighth of the articles
python articles.py test     judge every claim with the weights that never saw its article
"""

import collections
import csv
import os
import pickle
import re
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import claims  # noqa: E402
import learn  # noqa: E402
import numpy as np  # noqa: E402

from num2sql import search as S  # noqa: E402
from num2sql import together  # noqa: E402
from num2sql.context import Context  # noqa: E402
from num2sql.query import same_rows  # noqa: E402
from num2sql.rank import Evidence, features, pool, softmax  # noqa: E402
from num2sql.verdict import judge, ranking  # noqa: E402

CPUS = int(os.environ.get("CPUS", os.cpu_count() or 1))


def work(name: str, data=None):
    path = os.path.join(claims.WORK, name)
    if data is None:
        with open(path, "rb") as f:
            return pickle.load(f)
    os.makedirs(claims.WORK, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)


def look(k: int, r: dict):
    """What num2sql considers for one claim."""
    t = claims.table(r["Folder"])
    e = t.engine = getattr(t, "engine", None) or S.Engine(t)
    sentence, n, before = claims.claim(r)
    if n is None:
        return None
    ev = Evidence(e, Context(sentence, n.start, n.end, before, e.noun))
    return ev, pool(ev, n), n


def sentences() -> dict[tuple[str, str], list[int]]:
    """Claims by article and sentence. One sentence may have several numbers."""
    by = collections.defaultdict(list)
    for k, r in enumerate(claims.rows()):
        by[r["Folder"], claims.claim(r)[0]].append(k)
    return by


def tasks() -> list[list[int]]:
    """Claims in groups that take about the same time. The large surveys are split, but never a sentence."""
    by = collections.defaultdict(list)
    for (f, _), ks in sentences().items():
        by[f].append(ks)
    cost = {f: sum(map(len, ks)) * (3e6 + os.path.getsize(claims.file(f, ".csv"))) for f, ks in by.items()}
    share, out = sum(cost.values()) / (3 * CPUS), []
    for f, ks in by.items():
        parts = min(len(ks), int(np.ceil(cost[f] / share)))
        out += [(cost[f] / parts, sum(ks[i::parts], [])) for i in range(parts)]
    return [ks for _, ks in sorted(out, reverse=True)]


def spread(f, extra=()):
    """Run ``f`` on every group of claims, on all processors."""
    with ProcessPoolExecutor(CPUS) as ex:
        jobs = [ex.submit(f, ks, *extra) for ks in tasks()]
        return sorted((x for j in jobs for x in j.result()), key=lambda x: x["id"])


# ------------------------------------------------------------------- the steps


def build_some(ks: list[int]) -> list[dict]:
    out, rows = [], claims.rows()
    for k in ks:
        r = rows[k]
        item = {"id": k, "folder": r["Folder"], "correct": r["GroundTruth"] == "correct", "agg": r["AggFunction"]}
        got = look(k, r)
        if got:
            ev, p, n = got
            item |= {"X": features(ev, p, n), "y": claims.right(r["Folder"], ev.e, p, claims.truth(r)), "keys": together.keys(p, ev)}
        out.append(item)
    return out


def whole(folder: str) -> str:
    """Two of the 53 articles come in several parts, such as "Economy_of_the_European_Union-1"."""
    return re.sub(r"-\d$", "", folder)


def folds(data: list[dict], n: int = 8) -> list[set[str]]:
    """Articles in ``n`` groups with about as many claims each."""
    size = collections.Counter(whole(x["folder"]) for x in data)
    assert len(size) == 53
    groups = [set() for _ in range(n)]
    for f, _ in sorted(size.items(), key=lambda x: (-x[1], x[0])):
        min(groups, key=lambda g: sum(size[k] for k in g)).add(f)
    return [{x["folder"] for x in data if whole(x["folder"]) in g} for g in groups]


def learn_without(group: set[str]) -> tuple[set[str], np.ndarray, np.ndarray]:
    seen = [x for x in work("claims.pkl") if x["folder"] not in group]
    return group, *learn.both(seen, work("questions.pkl"))


def test_some(ks: list[int]) -> list[dict]:
    """The engine, the features and the verdict are the ones in the package. Only the weights differ."""
    data, rows, out = {x["id"]: x for x in work("claims.pkl")}, claims.rows(), []
    weights = {f: w for group, *w in work("folds.pkl") for f in group}
    more, seen = {}, {}
    for k in ks:
        item, folder = data[k], rows[k]["Folder"]
        got = look(k, rows[k])
        one = {"id": k, "article": folder, "correct": item["correct"], "function": item["agg"]}
        if not got:
            out.append(one | {"found": False, "alone": (0, "none", 0), "together": (0, "none", 0)})
            continue
        ev, p, n = got
        assert len(p) == len(item["X"]), "run build again"
        if folder not in more:
            more[folder] = {x["id"]: x["X"] for x in learn.with_article([x for x in data.values() if x["folder"] == folder], weights[folder][0])}
        one["found"] = bool(item["y"].any())
        for name, X, w in (("alone", item["X"], weights[folder][0]), ("together", more[folder][k], weights[folder][1])):
            score = X @ w
            place = next((i + 1 for i, (j, _) in enumerate(ranking(ev, p, softmax(score))) if item["y"][j]), 0)
            v = judge(ev, p, X, score, n)
            one[name] = place, v.name, bool(item["y"][v.ranked[0][0]])
        seen[k] = ev, p, X, score, n, v, item["y"]
        out.append(one)
    for group in sentences().values():  # what Checker.check does with several numbers in one sentence
        inside = [k for k in group if k in seen]
        taken = frozenset(same_rows(ev.e, p, v.ranked[0][0]) for ev, p, _, _, _, v, _ in (seen[k] for k in inside) if v.name == "found")
        for one in (x for x in out if x["id"] in inside):
            ev, p, X, score, n, v, y = seen[one["id"]]
            if v.name != "found" and v.plain and same_rows(ev.e, p, v.plain[0]) in taken:
                v = judge(ev, p, X, score, n, taken)
                one["together"] = one["together"][0], v.name, bool(y[v.ranked[0][0]])
    return out


def report(got: list[dict]) -> None:
    print(f"{len(got)} claims, each judged by weights that never saw its article. "
          f"The right query is among the candidates for {sum(x['found'] for x in got)}.")
    for how, name in (("alone", "one number at a time"), ("together", "with the other numbers of the article")):
        print(f"\n{name}")
        groups = [("all claims", got), ("  correct claims", [x for x in got if x["correct"]]), ("  wrong claims", [x for x in got if not x["correct"]])]
        groups += [("  " + a.lower(), [x for x in got if x["function"] == a]) for a in sorted({x["function"] for x in got})]
        for label, xs in groups:
            line = "  ".join(f"top-{k} {100 * np.mean([0 < x[how][0] <= k for x in xs]):5.1f}%" for k in (1, 3, 5, 10))
            print(f"  {label:22}{len(xs):4}  {line}")
        for v in ("found", "unsure", "differs", "none"):
            xs = [x for x in got if x[how][1] == v]
            right = f", first query right in {100 * np.mean([x[how][2] for x in xs]):.1f}%" if v == "found" and xs else ""
            right = f", the other figure is the right one in {sum(x[how][2] for x in xs)}" if v == "differs" else right
            print(f"  says {v:8}{len(xs):4} times, {sum(not x['correct'] for x in xs)} of them wrong claims{right}")
        spotting([(not x["correct"], x[how][1]) for x in got])


def spotting(xs: list[tuple[bool, str]]) -> None:
    """How well do the verdicts "differs" and "none" point out wrong numbers?"""
    hit = sum(wrong and v in ("differs", "none") for wrong, v in xs)
    said, wrong = sum(v in ("differs", "none") for _, v in xs), sum(w for w, _ in xs)
    print(f"  wrong numbers pointed out: precision {100 * hit / max(1, said):.1f}%, recall {100 * hit / max(1, wrong):.1f}%, "
          f"F1 {200 * hit / max(1, said + wrong):.1f}%")


if __name__ == "__main__":
    t0, step = time.time(), sys.argv[1]
    if step == "build":
        data = spread(build_some)
        work("claims.pkl", data)
        print(len(data), "claims,", sum("y" in x and x["y"].any() for x in data), "with the right query among the candidates")
    elif step == "save":
        learn.save(*learn.both(work("claims.pkl"), work("questions.pkl")))
        print("saved")
    elif step == "folds":
        with ProcessPoolExecutor(CPUS) as ex:
            work("folds.pkl", list(ex.map(learn_without, folds(work("claims.pkl")))))
        print("done")
    elif step == "test":
        got = spread(test_some)
        report(got)
        with open(os.path.join(claims.HERE, "results", "articles.csv"), "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["claim", "article", "claim is", "function", "place alone", "verdict alone", "place", "verdict", "figure shown"])
            for x in got:
                out.writerow([x["id"], x["article"], "correct" if x["correct"] else "wrong", x["function"], *x["alone"][:2], *x["together"][:2],
                              "" if x["together"][1] != "differs" else "right" if x["together"][2] else "other"])
    print(f"{time.time() - t0:.0f} s", file=sys.stderr)
