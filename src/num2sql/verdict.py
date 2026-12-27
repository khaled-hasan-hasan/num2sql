"""From probabilities to one of four answers: found, unsure, differs or none."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .numbers import Number
from .query import same_rows
from .rank import FEATURES, Evidence, explained, softmax
from .search import AVG, CHANGE, COUNT, DISTINCT, GAP, GROWTH, MAX, MEDIAN, MIN, PERCENT, RATIO, SHARE, SUM, VALUE, Pool, period_before

#: "found" needs this much probability. On text the model never saw, such answers were right at least 19 times in 20.
SURE = 0.8
#: less probability than this on queries that give the number: the text and the data disagree
DOUBT = 0.25
#: a filter needs this much support in the words around the number, otherwise it is only an assumption
SAID = 0.4
#: a query that gives the number is no accident when fewer than this many would do so by luck
LUCK = 0.05
#: when queries that give the number have this much probability, the reading that speaks against them ...
RIVAL = 0.1
#: ... has to take in this much of the sentence
HEARD = 0.3
PERIODS = ("year", "quarter", "month", "year-month", "day", "weekday")


@dataclass
class Verdict:
    name: str = "none"  #: found, unsure, differs or none
    ranked: list[tuple[int, float]] = field(default_factory=list)  #: (position in the pool, probability), best first
    fits: float = 0.0  #: probability that some query on this data gives the number
    lucky: int = -1  #: best query that gives the number
    chance: float = 0.0  #: how many queries would give the number by luck alone
    plain: tuple[int, float] | None = None  #: the plainest reading of the sentence that gives another number


def judge(ev: Evidence, p: Pool, X: np.ndarray, score: np.ndarray, n: Number, taken: frozenset[bytes] = frozenset()) -> Verdict:
    """What to tell the reader about number ``n``, given a score for every candidate query.

    ``taken`` are queries that already explain another number of the same sentence."""
    if not len(p):
        return Verdict()
    prob = softmax(score)
    value = ev.seen(p, n)
    fit = n.matches(value) | n.roughly(value)
    ranked = ranking(ev, p, prob)
    out = Verdict(ranked=[r for r in ranked if not taken or same_rows(ev.e, p, r[0]) not in taken] or ranked, fits=float(prob[fit].sum()))
    place = dict(out.ranked)
    if fit.any():
        out.lucky = next((j for j in place if fit[j]), int(np.where(fit, score, -np.inf).argmax()))
        out.chance = by_chance(p, n, float(value[out.lucky]))
    # What the sentence plainly says: only filters it mentions, and at least one thing it names.
    f = {k: X[:, FEATURES.index(k)] for k in ("lonely", "v_lex", "m_lex", "m_lonely", "yn_col", "yn_no", "n_hit", "cover",
                                              "min_yes", "max_yes", "median_yes", "pct_bad", "pct_none")}
    named = (f["v_lex"] > 0.99) | (f["m_lex"] >= 0.5) | (f["yn_col"] >= 0.5) | (f["n_hit"] > 0)
    plain = ~fit & (f["lonely"] <= 0.3) & named & (f["yn_no"] == 0)
    plain &= ~np.isin(p.agg, (RATIO, GAP)) | (f["m_lonely"] <= 0.3)  # both columns have to be named
    for kind, cue in ((MIN, "min_yes"), (MAX, "max_yes"), (MEDIAN, "median_yes")):  # nobody means the lowest without saying so
        plain &= (p.agg != kind) | (f[cue] > 0)
    label = np.array([m.label for m in ev.e.measures] + [False])  # and order numbers have no average
    plain &= ~label[np.where(np.isin(p.agg, (SUM, AVG, MIN, MAX, MEDIAN, SHARE)), p.measure, -1)] & (f["pct_bad"] + f["pct_none"] == 0)
    # "The data says 130 thousand" is no help to somebody who wrote 126 million: that is another number altogether.
    near = (np.abs(value) >= 0.1 * abs(n.value)) & (np.abs(value) <= 10 * abs(n.value)) if n.value else np.ones(len(p), bool)
    while plain.any():
        i = int(np.where(plain & near if (plain & near).any() else plain, score, -np.inf).argmax())
        if not taken or same_rows(ev.e, p, i) not in taken:
            out.plain = i, float(prob[i])
            break
        plain[i] = False
    enough = out.plain[1] if out.plain else 0.0
    turned = other_way(ev, p, n, value, prob)
    if turned is not None:
        out.plain = turned, float(prob[turned])
        enough = max(enough, out.plain[1])

    best, sure = out.ranked[0]
    accident = out.lucky < 0 or out.chance >= LUCK
    if fit[best] and sure >= SURE:
        out.name = "unsure" if assumed(ev, p, best) else "found"
    elif out.plain and accident and (out.fits < RIVAL or turned is not None or f["cover"][out.plain[0]] >= HEARD) and (
        (out.fits < DOUBT and enough >= 0.05)
        # The plain reading gives another number, and what does fit needs a filter that nobody mentioned.
        or (out.lucky >= 0 and assumed(ev, p, out.lucky)
            and (f["cover"][out.plain[0]] >= 0.8 or enough >= 0.37 * place.get(out.lucky, 0.0)))
    ):
        i = out.plain[0]
        out.name = "differs" if near[i] and (turned is not None or clear(ev, p, X, i, n)) else "none"
        out.ranked = [out.plain] + [r for r in out.ranked if r[0] != out.plain[0]]
    elif out.fits >= 0.02 or not accident:
        out.name = "unsure"
        if out.lucky not in place:
            out.ranked.insert(1, (out.lucky, float(prob[out.lucky])))
    return out


def clear(ev: Evidence, p: Pool, X: np.ndarray, j: int, n: Number) -> bool:
    """May the result of query ``j`` stand next to the wrong number? Only when the query takes in all that the sentence says
    and the data knows. "We lost 7,777 clients in March" is no question about the average revenue in March.

    A query has one value for a column and one amount. In "Cairo had 120 orders and Giza had 81", Cairo belongs to the other number."""
    V, C = ev.v, ev.col
    x = dict(zip(FEATURES, X[j]))
    if x["m_lonely"] > 0.6 and not (x["money"] and not x["money_odd"]):  # a column that nobody named, not even by a currency sign
        return False
    known = np.bitwise_or.reduce(V["used"]) | np.bitwise_or.reduce(C["used"])
    if p.agg[j] in (COUNT, DISTINCT) and ev.c.counted & ~known:  # "45 employees", in a table of orders
        return False
    said = (V["lex"] >= 0.99) & ~V["yes_no"]
    for d, _ in p.filters(j):
        said[ev.off[d] : ev.off[d + 1]] = False
    words = list(V["used"][said])
    if p.measure[j] < 0:
        words += [C["used"][k] for m, k, whole in zip(ev.e.measures, ev.mea_col, ev.mea_whole)
                  if not m.label and C["lex"][k] >= 0.5 and not (n.currency and whole)]  # "goods worth £212,077" is not about pieces
    return not np.bitwise_or.reduce(np.array(words, np.uint64)) & ~explained(ev, p)[j]


def other_way(ev: Evidence, p: Pool, n: Number, value: np.ndarray, prob: np.ndarray) -> int | None:
    """ "Sales fell 31%" when they grew 31%: that is the mistake, whatever else went up or down."""
    if not ev.way:
        return None
    timed = [ev.support[a:b].max(initial=0) >= SAID for d, a, b in zip(ev.e.dims, ev.off, ev.off[1:]) if d.part in PERIODS]
    back = np.isin(p.agg, (GROWTH, CHANGE)) & (n.matches(-value) | n.roughly(-value)) & (prob >= 0.1 * prob.max())
    for i in sorted(np.nonzero(back)[0], key=lambda i: -prob[i]):
        i = int(i)
        (d, v), *rest = p.filters(i)
        last = period_before(ev.e.dims[d], v, int(p.base[i]))
        # The sentence names one of the two periods, or none at all, and every other filter.
        if (not any(timed) or max(ev.support[ev.off[d] + v], ev.support[ev.off[d] + last]) >= SAID) and all(
                ev.support[ev.off[k] + x] >= SAID for k, x in rest):
            return i
    return None


def ranking(ev: Evidence, p: Pool, prob: np.ndarray) -> list[tuple[int, float]]:
    """The best queries. Queries that do the same thing to the same rows count as one answer, told in the shortest way."""
    first: dict[bytes, int] = {}
    total: dict[int, float] = {}
    short: dict[int, int] = {}
    for i in np.argsort(-prob, kind="stable")[: 60 if ev.e.t.n < 200_000 else 20]:
        i = int(i)
        j = first.setdefault(same_rows(ev.e, p, i), i)
        total[j] = total.get(j, 0.0) + float(prob[i])
        if set(p.filters(i)) < set(p.filters(short.get(j, j))):
            short[j] = i
    total = {short.get(j, j): x for j, x in total.items()}
    for j in list(total):
        k = simpler(ev, p, j, total)
        if k is not None:
            total[k] += total.pop(j)
    return sorted(total.items(), key=lambda r: -r[1])


def simpler(ev: Evidence, p: Pool, j: int, others: dict[int, float]) -> int | None:
    """A filter that changes nothing and is not in the sentence is no part of the answer: the query without it."""
    if p.d1[j] < 0 or p.agg[j] in (PERCENT, SHARE) or p.agg[j] >= VALUE:
        return None
    mine = set(p.filters(j))
    silent = {(d, v) for d, v in mine if ev.v["lex"][ev.at(np.int64(d), v)] < 0.5}
    for k in others:
        if k != j and p.agg[k] == p.agg[j] and p.measure[k] == p.measure[j] and np.isclose(p.value[k], p.value[j], rtol=1e-12, atol=0):
            theirs = set(p.filters(k))
            if theirs < mine and mine - theirs <= silent:
                return k
    return None


def assumed(ev: Evidence, p: Pool, j: int) -> list[int]:
    """Which filters of query ``j`` (0, 1 or 2) does the sentence not mention?"""
    if p.agg[j] in (GROWTH, CHANGE):  # the period is always there, said or not
        return []
    return [i for i, (d, v) in enumerate(p.filters(j)) if ev.support[ev.at(np.int64(d), v)] < SAID]


def by_chance(p: Pool, n: Number, value: float) -> float:
    """How many of the queries tried would give this number by luck, judging by how crowded the values around it are."""
    x = abs(n.value)
    wide = max(n.unit, 2 * abs(abs(value) - x))
    return p.around * wide / (1.5 * x) if x else float("inf")
