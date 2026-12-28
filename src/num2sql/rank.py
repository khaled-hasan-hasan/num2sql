"""Order the candidate queries: does the value fit, and do the words agree?

The score is a plain weighted sum of the features below, turned into
probabilities with a softmax. The weights are in ``weights.json`` and come from
392 published claims (see bench/).
"""

from __future__ import annotations

import json
import re
from importlib import resources

import numpy as np

from .context import Context, columns, ranges
from .numbers import Number
from .search import (
    AVG,
    CHANGE,
    COLUMNS,
    COUNT,
    DISTINCT,
    FILLED,
    GAP,
    GROWTH,
    IN_HUNDREDTHS,
    MAX,
    MEDIAN,
    MIN,
    OF_FIRST,
    OF_REST,
    OF_SECOND,
    PERCENT,
    RATIO,
    SHARE,
    SUM,
    TOP,
    VALUE,
    Engine,
    Pool,
    join,
    period_before,
)

NO = {"no", "false", "n", "f", "0", "لا"}
PCT_NAME = re.compile(r"%|percent|pct|share|rate|proportion|نسبة", re.I)
CUES = {
    "avg": r" (average|averages|averaged|averaging|mean|typical|typically|متوسط|بمتوسط|المتوسط) ",
    "median": r" (median|الوسيط) ",
    "distinct": r" (different|unique|distinct|separate|individual|مختلف|مختلفة|فريد) ",
    "max": r" (highest|most|largest|biggest|record|maximum|max|peak|top|longest|oldest|أعلى|اعلى|أكبر|اكبر|أقصى) ",
    "min": r" (lowest|least|smallest|minimum|min|fewest|shortest|youngest|cheapest|أقل|اقل|أصغر|أدنى) ",
    "total": r" (total|totals|totaled|totalled|overall|combined|altogether|sum|إجمالي|اجمالي|مجموع|كل) ",
}
UP = (r" (up|grew|grow|grown|growth|rose|risen|rise|rises|increase|increased|increases|gained|gain|jumped|climbed|higher|"
      r"زاد|زادت|زيادة|ارتفع|ارتفعت|ارتفاع|نمو|نمت) ")
DOWN = (r" (down|fell|fall|fallen|falls|drop|dropped|drops|decline|declined|decrease|decreased|decreases|lost|lower|shrank|slid|"
        r"انخفض|انخفضت|انخفاض|تراجع|تراجعت|هبط|هبطت|قل|قلت) ")
#: "fell 5%" is a change and no share. But "fell to 5%" gives the new level, and "lost 5% of them" may well be a share.
TREND = " (" + "|".join(w for w in (UP[2:-2] + "|" + DOWN[2:-2]).split("|") if w not in ("lost", "gain", "gained")) + ") "
LEVEL = r"^[^|]* (to|at|from|إلى|الى|من|عند|بلغ|بلغت|وصل|وصلت) \|"
#: unless it is the growth itself that came to 5%
GREW_TO = (r"^[^|]* (growth|increase|rise|decrease|decline|drop|fall|change|النمو|نمو|الزيادة|زيادة|الارتفاع|ارتفاع|الانخفاض|انخفاض|التراجع|التغير)"
           r"( \S+)? (to|at|إلى|الى|عند|بلغ|بلغت|وصل|وصلت) \|")
#: words that compare two columns: spent and budget, sales and costs
ABOVE = r" (over|above|exceed|exceeds|exceeded|more|higher|overspent|overrun|surplus|تجاوز|تجاوزت|تخطى|فوق|أعلى|أكثر|زيادة) "
BELOW = (r" (under|below|short|shortfall|less|lower|lost|never|unused|unspent|underspent|remaining|left|"
         r"أقل|اقل|تحت|عجز|نقص|ضاع|ضاعت|متبقي) ")
BETWEEN = r" (gap|difference|variance|minus|net|margin|profit|deficit|versus|vs|compared|against|فرق|الفرق|هامش|صافي|مقابل|مقارنة) "
PER = (r" (per|each|every|average|averages|averaged|avg|mean|typical|typically|rate|ratio|daily|monthly|yearly|annual|"
       r"لكل|كل|متوسط|بمتوسط|المتوسط|معدل|يوميا|شهريا|سنويا) ")
EACH = r" (per|for each|for every|لكل|عن كل|على كل) "
#: the word after these says which column is meant: "highest salary"
LED = {SUM: "total", AVG: "avg", MIN: "min", MAX: "max", MEDIAN: "median"}
UNITS = {"day": r" (day|days|daily|يوم|اليوم|يوميا) ", "year-month": r" (month|months|monthly|شهر|الشهر|شهريا) ",
         "year": r" (year|years|yearly|annual|annually|سنة|السنة|سنويا) "}
FEATURES = (
    "v_lex v_near v_sem v_far n_hit c_lex c_near c_sem c_far yn_col yn_no lonely one two three family "
    "m_lex m_near m_sem m_far m_lonely m_next n_next cue_next per_ok odd "
    "a_percent a_sum a_avg a_min a_max a_median a_distinct a_share a_value a_growth a_ratio a_gap a_top "
    "b_filled b_first b_second b_rest "
    "pct_yes pct_col pct_bad pct_none trend_no level_no avg_yes avg_no median_yes distinct_yes max_yes min_yes total_yes money money_count money_odd said "
    "fits fits_digits fits_round cut near_miss far_off whole "
    "single rows cover cover_near missed"
).split()


class Evidence:
    """Evidence for every value of every column, laid end to end so it can be looked up in one step."""

    def __init__(self, e: Engine, c: Context):
        names, at = columns(e.t)
        found = c.score(names)
        e = e.extend(ranges(c, e.t, np.maximum(found["lex"], found["sem"])))
        self.e, self.c = e, c
        up, down = c.cue(UP), c.cue(DOWN)
        self.way = 0 if up == down else 1 if up else -1  #: does the sentence say up or down?
        sizes = [d.n for d in e.dims]
        self.off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        base = sum(d.n for d in e.t.dims)
        extra = [e.names.setdefault((d.col, str(d.values[0])), len(e.names)) for d in e.dims[len(e.t.dims):]]
        #: the same filter has the same number in every sentence of a report
        self.same = np.concatenate([np.arange(base), base + np.array(extra, int), [-1]]).astype(np.int64)
        got = [c.values(e.t, d) for d in e.dims]
        none = {"lex": 0.0, "near": 0.0, "sem": 0.0, "far": 0.0, "farsem": 0.0, "used": np.uint64(0), "yes_no": False, "number": 0.0}
        self.v = {k: np.concatenate([g[k] for g in got] + [np.array([z])]) if got else np.array([z])
                  for k, z in none.items()}
        self.no = np.concatenate([np.array([str(v).strip().lower() in NO for v in d.values], bool) for d in e.dims]
                                 + [np.array([False])])
        self.col = {k: np.concatenate([x, np.array([none[k]])]) for k, x in found.items()}

        def named(*places) -> np.ndarray:  # how well do two words, the first one above all, name each column?
            out = np.zeros(names.n + 1, np.float32)
            for w, k in [(w, k * r) for words in places for stems, r in zip(words, (1.0, 0.6)) for s in stems for w, k in names.find(s)]:
                i, much = names.index[w]
                out[i] = np.maximum(out[i], k * np.sqrt(much / np.maximum(names.total[i], 1e-6)))
            return out

        self.after = named(c.next)  # "17 states": the word after the number is often what was counted
        self.led = {k: named(*c.follow(CUES[k])) for k in LED.values()}  # "highest salary", "average order value"
        self.each = named(*c.follow(EACH))  # "cost per click"
        self.dim_col = np.array([at[d.col] for d in e.dims] + [len(at)])
        self.mea_col = np.array([at[m.col] for m in e.measures] + [len(at)])
        self.fraction = np.array([m.fraction for m in e.measures] + [False])
        self.mea_pct = np.array([bool(PCT_NAME.search(m.col)) for m in e.measures] + [False]) | self.fraction
        cents = any(m.addable and not m.integer and not m.fraction for m in e.measures)
        self.mea_whole = np.array([cents and m.integer for m in e.measures] + [False])  #: pieces, next to a column with real amounts
        self.mea_odd = np.array([not m.addable for m in e.measures] + [False])
        self.counts = np.concatenate([d.counts for d in e.dims] + [np.array([-1])])
        self.log_n = np.log1p(np.array(sizes + [0], float)) / 5
        ev = np.maximum.reduce([self.v["lex"], self.v["sem"], 0.6 * self.v["far"]])
        col = np.repeat(np.maximum(self.col["lex"], self.col["sem"])[self.dim_col[:-1]], sizes) if sizes else np.zeros(0)
        col = np.concatenate([col, np.zeros(1)])
        self.support = np.where(self.v["yes_no"], col, np.maximum(ev, self.v["number"] * col))
        self.strength = self.support + 0.3 * col + 0.3 * self.v["near"]

    def seen(self, p: Pool, n: Number) -> np.ndarray:
        """The results of ``p`` the way this sentence would write them."""
        v = p.seen(n.value, self.c.minus, self.way)
        if n.percent and self.fraction.any():  # "an average discount of 12.5%" is stored as 0.125
            v = np.where(self.fraction[np.where(np.isin(p.agg, IN_HUNDREDTHS), p.measure, -1)], 100 * v, v)
        return v

    def at(self, d, v):
        return np.where(d >= 0, self.off[d] + v, self.off[-1])

    def best_filters(self, n: int, least: float = 0.45) -> list[tuple[int, int]]:
        """The filters the words point at most, for building pairs."""
        s = self.strength[:-1]
        few = np.argpartition(-s, 4 * n)[: 4 * n] if len(s) > 4 * n else np.arange(len(s))
        top = few[np.lexsort((few, -s[few]))]
        out, per = [], {}
        for i in top:
            if self.support[i] < least or len(out) >= n:
                break
            k = int(np.searchsorted(self.off, i, side="right") - 1)
            per[k] = per.get(k, 0) + 1
            if per[k] <= 8:
                out.append((k, int(i - self.off[k])))
        return out


def counted(ev: Evidence, p: Pool) -> tuple[np.ndarray, np.ndarray]:
    """What is counted or added up: one column, given twice, or the two of a ratio, a gap or a top. The last position is "none"."""
    has, double = p.measure >= 0, np.isin(p.agg, (RATIO, GAP, TOP))
    distinct = (p.agg == DISTINCT) | ((p.agg == COUNT) & has)
    mea = ev.mea_col[np.where(has & ~distinct & ~double, p.measure, -1)]
    first = np.where(has & ~double, np.where(distinct, p.measure, mea), len(ev.col["lex"]) - 1)
    code = np.concatenate([ev.mea_col[:-1], ev.dim_col])
    under = code[np.where(double, p.base + (p.agg == TOP) * len(ev.e.measures), -1)]
    return np.where(double, np.where(has, code[np.where(double, p.measure, -1)], under), first), np.where(double, under, first)


def explained(ev: Evidence, p: Pool) -> np.ndarray:
    """Which words of the sentence does each query use? One bit for every word."""
    V, C = ev.v["used"], ev.col["used"]
    first, second = counted(ev, p)
    word = C[first] | C[second]
    for d, v in ((p.d1, p.v1), (p.d2, p.v2), (p.d3, p.v3)):
        word = word | V[ev.at(d, v)] | C[ev.dim_col[np.where(d >= 0, d, -1)]]
    for i in np.nonzero(np.isin(p.agg, (GROWTH, CHANGE)))[0]:  # "up 5% on June" names the month before as well
        word[i] |= V[ev.off[p.d1[i]] + period_before(ev.e.dims[p.d1[i]], int(p.v1[i]), int(p.base[i]))]
    return word


def features(ev: Evidence, p: Pool, num: Number) -> np.ndarray:
    c = ev.c
    X = dict.fromkeys(FEATURES)
    a, val = p.agg, ev.seen(p, num)
    dims = (p.d1, p.d2, p.d3)
    used = [d >= 0 for d in dims]  # does the query have a first, second and third filter?
    at = [ev.at(d, v) for d, v in zip(dims, (p.v1, p.v2, p.v3))]
    cols = [ev.dim_col[np.where(h, d, -1)] for h, d in zip(used, dims)]
    V, C = ev.v, ev.col

    def values(x):
        return x[at[0]] + x[at[1]] + x[at[2]]

    def names(x):
        return x[cols[0]] + x[cols[1]] + x[cols[2]]

    yn = V["yes_no"]
    X["v_lex"] = values(np.where(yn, 0, V["lex"]))
    X["v_near"] = values(np.where(yn, 0, V["near"]))
    X["v_sem"] = values(np.where(yn, 0, V["sem"] * (1 - V["lex"])))
    X["v_far"] = values(np.where(yn, 0, np.maximum(V["far"], 0.7 * V["farsem"]) * (1 - V["lex"])))
    csem = C["sem"] * (1 - C["lex"])
    cfar = np.maximum(C["far"], 0.7 * C["farsem"]) * (1 - C["lex"])
    X["c_lex"], X["c_near"], X["c_sem"], X["c_far"] = names(C["lex"]), names(C["near"]), names(csem), names(cfar)
    cbest = np.maximum(C["lex"], C["sem"])
    X["yn_col"] = sum(yn[i] * cbest[k] for i, k in zip(at, cols))
    X["n_hit"] = sum(V["number"][i] * cbest[k] for i, k in zip(at, cols))
    X["yn_no"] = values((ev.no & (not c.negated)).astype(float))
    X["lonely"] = sum(h * (1 - ev.support[i]) for h, i in zip(used, at))
    X["one"], X["two"], X["three"] = used[0] & ~used[1], used[1] & ~used[2], used[2]
    X["family"] = sum(ev.log_n[np.where(h, d, -1)] for h, d in zip(used, dims))

    # What is counted or added up: one column, or two for a ratio, a gap or a top.
    has = p.measure >= 0
    double = (a == RATIO) | (a == GAP) | (a == TOP)
    distinct = (a == DISTINCT) | ((a == COUNT) & has)
    single = has & ~distinct & ~double
    one = np.where(single, p.measure, -1)
    mc, mc2 = counted(ev, p)
    X["m_lex"], X["m_near"], X["m_sem"], X["m_far"] = ((x[mc] + x[mc2]) / 2 for x in (C["lex"], C["near"], csem, cfar))
    X["odd"] = ((a == SUM) | (a == SHARE)) & ev.mea_odd[one]
    X["m_lonely"] = (has | double) * (1 - (cbest[mc] + cbest[mc2]) / 2)
    X["m_next"], X["n_next"] = ev.after[mc] * ~distinct, ev.after[mc] * distinct
    X["cue_next"] = sum((a == k) * ev.led[name][mc] for k, name in LED.items())
    X["per_ok"] = (a == RATIO) * np.clip(ev.each[mc2] - ev.each[mc], -1, 1)
    for name, k in (("percent", PERCENT), ("sum", SUM), ("avg", AVG), ("min", MIN), ("max", MAX), ("median", MEDIAN),
                    ("distinct", DISTINCT), ("share", SHARE), ("value", VALUE), ("ratio", RATIO), ("gap", GAP), ("top", TOP)):
        X["a_" + name] = a == k
    X["a_growth"] = (a == GROWTH) | (a == CHANGE)
    part = (a == PERCENT) | (a == SHARE)
    for name, k in (("filled", FILLED), ("first", OF_FIRST), ("second", OF_SECOND), ("rest", OF_REST)):
        X["b_" + name] = part & (p.base == k)

    ratio = part | (a == GROWTH) | (double & num.percent)
    X["pct_yes"] = num.percent & ratio
    X["pct_col"] = num.percent & ~ratio & ev.mea_pct[one]
    X["pct_bad"] = num.percent & ~ratio & ~ev.mea_pct[one]
    X["pct_none"] = (not num.percent) & ratio
    level = bool(re.search(LEVEL, c.beside)) and not re.search(GREW_TO, c.beside)
    trend = num.percent and bool(re.search(TREND, c.beside)) and not level
    X["level_no"] = level & X["a_growth"]
    X["trend_no"] = trend & ~((a == GROWTH) | (a == CHANGE) | (a == GAP) | (a == RATIO))
    avg, mean = c.cue(CUES["avg"]), (a == AVG) | (a == RATIO)
    X["avg_yes"], X["avg_no"] = avg & mean, avg & ~mean
    X["median_yes"] = c.cue(CUES["median"]) & (a == MEDIAN)
    X["distinct_yes"] = c.cue(CUES["distinct"]) & (a == DISTINCT)
    X["max_yes"], X["min_yes"] = c.cue(CUES["max"]) & (a == MAX), c.cue(CUES["min"]) & (a == MIN)
    X["total_yes"] = c.cue(CUES["total"]) & ((a == SUM) | (a == COUNT)) & ~used[0]
    adds = single | (double & has & (p.measure < len(ev.e.measures)))
    X["money"], X["money_count"] = bool(num.currency) & adds, bool(num.currency) & ~adds

    X["money_odd"] = bool(num.currency) & ev.mea_whole[one]  # "$1,200" is no number of pieces

    tight, loose = num.matches(val), num.roughly(val)
    X["fits"], X["fits_round"] = tight, loose
    digits = np.log10(max(1.0, abs(num.value) / num.unit))
    X["fits_digits"] = tight * min(digits, 6.0)
    cut = ~tight & ~loose & (np.abs(val) >= abs(num.value) - 1e-9) & (np.abs(val) < abs(num.value) + num.unit - 1e-9)
    X["cut"] = cut
    X["near_miss"] = ~tight & ~loose & ~cut & (np.abs(np.abs(val) - abs(num.value)) <= 0.1 * abs(num.value) + num.unit)
    # How many zeros apart? A wrong number is mostly still of the right size.
    size, want = np.abs(val), abs(num.value)
    X["far_off"] = (~tight & ~loose & ~cut) * np.minimum(3, np.abs(np.log10(np.maximum(size, 1e-9) / max(want, 1e-9))))
    X["whole"] = tight & (num.unit >= 1) & (np.abs(val - np.round(val)) > 1e-6)
    X["said"] = (used[1] | (a == PERCENT)) & np.logical_or.reduce(
        [np.isin(ev.counts[i], list(c.said)) & (ev.counts[i] > 1) for i in at])
    X["single"], X["rows"] = p.rows == 1, np.log10(np.maximum(p.rows, 1)) / 6

    # Which words of the sentence does the query explain?
    word = explained(ev, p)
    w, near = c.weights, c.weights * c.near
    bits = ((word[:, None] >> np.arange(len(w), dtype=np.uint64)) & np.uint64(1)).astype(np.float32)
    X["cover"] = bits @ w / max(w.sum(), 1e-6) if len(w) else np.zeros(len(p))
    X["cover_near"] = bits @ near / max(near.sum(), 1e-6) if len(w) else np.zeros(len(p))
    full = V["used"][(V["lex"] >= 0.99) & ~yn & (V["used"] > 0)]
    named_tokens = np.bitwise_or.reduce(full) if len(full) else np.uint64(0)
    strong = ((named_tokens >> np.arange(len(w), dtype=np.uint64)) & np.uint64(1)).astype(np.float32)
    X["missed"] = ((1 - bits) @ (strong * near)) if len(w) else np.zeros(len(p))
    return np.column_stack([np.broadcast_to(np.asarray(X[f], np.float32), len(p)) for f in FEATURES])


def pool(ev: Evidence, num: Number, keep: int = 1500, pairs: int = 40) -> Pool:
    """Candidates worth ranking: everything that fits the number, and everything the words point at."""
    e = ev.e
    said = np.maximum(ev.col["lex"], ev.col["sem"])
    ms = [int(j) for j in np.argsort(-said[ev.mea_col[:-1]], kind="stable")[:12]]
    top = ev.best_filters(pairs)
    sure = [f for f in top if ev.support[ev.at(np.int64(f[0]), f[1])] >= 0.6][:7]
    blank = np.array([d.part == "empty" and not ev.c.missing for d in e.dims] + [False])
    small = [k for k, d in enumerate(e.dims) if d.n <= 400 and not blank[k]]
    if len(small) * len(top) * e.t.n > 4e8:  # wide table: only pair columns the words mention
        size = [float(ev.strength[ev.off[k] : ev.off[k + 1]].max(initial=0)) for k in small]
        small = [small[i] for i in np.argsort(-np.array(size), kind="stable")[: max(10, int(4e8 / (len(top) * e.t.n)))]]
    second = list(dict.fromkeys(small + [k for k, _ in top]))
    parts = [e.one()]
    if top and e.t.n > 1:
        parts.append(e.two(top, ms, second))
        count = np.maximum(said, ev.after)[:-1]
        parts.append(e.distinct(top, [int(i) for i in np.argsort(-count, kind="stable")[:10] if count[i] > 0.3]))
        parts.append(e.three(sure, ms))
    parts += asked(ev, num, top, sure, ms, said)
    out, around = [], 0
    for p in parts:
        if blank.any():
            p = p.take(~(blank[p.d1] | blank[p.d2]))
        if not len(p):
            continue
        if num.percent or num.currency:  # "12%" is not a count, and "$12" is neither a count nor a percentage
            odd = [COUNT, DISTINCT] + [PERCENT, SHARE, GROWTH] * bool(num.currency and not num.percent)
            label = np.array([m.label for m in e.measures] + [False])  # and an order number is no money
            of_one = np.isin(p.agg, [SUM, AVG, MIN, MAX, MEDIAN, SHARE, VALUE])
            p = p.take(~np.isin(p.agg, odd) & ~label[np.where(of_one, p.measure, -1)])
        value = ev.seen(p, num)
        hit = num.matches(value) | num.roughly(value)
        size = np.abs(value)
        around += int(((size > abs(num.value) / 2) & (size < abs(num.value) * 2) & ~hit).sum())
        has = (p.measure >= 0) & (p.agg != DISTINCT) & (p.agg != COUNT) & (p.agg < RATIO)
        i1, i2 = ev.at(p.d1, p.v1), ev.at(p.d2, p.v2)
        words = (ev.strength[i1] + ev.strength[i2] - 0.5 * ((p.d1 >= 0) & (ev.support[i1] < 0.4))
                 - 0.5 * ((p.d2 >= 0) & (ev.support[i2] < 0.4))
                 + np.where(has, said[ev.mea_col[np.where(has, p.measure, -1)]] - 0.4, 0))
        take = np.zeros(len(p), bool)
        take[best_of(words, keep)] = True
        fit = np.nonzero(hit)[0]
        take[fit[best_of(words[fit], 2 * keep)]] = True
        out.append(p.take(take))
    p = unique(join(out)) if out else Pool().done()
    p.around = around
    return p


def asked(ev: Evidence, num: Number, top, sure, ms: list[int], said: np.ndarray) -> list[Pool]:
    """Calculations that are only tried when the words ask for them."""
    e, c, out = ev.e, ev.c, []
    ms = [j for j in ms if not e.measures[j].label]
    if c.cue(UP) or c.cue(DOWN) or num.value < 0:
        out.append(e.growth(top[:12], ms[:6], num.percent))
    adds = [j for j in ms if e.measures[j].addable][:6]
    above, below, per = c.cue(ABOVE), c.cue(BELOW), c.cue(PER)
    gap = above or below or c.cue(BETWEEN)
    read = np.maximum(said, ev.col["far"]) if gap else said  # "Overtime was 68% over", after a sentence about the budget
    pairs = [(i, j) for i in adds for j in adds if i != j and max(read[ev.mea_col[i]], read[ev.mea_col[j]]) >= 0.4]
    if pairs and (gap or per or num.percent):
        out.append(e.compare(sure, pairs, num.percent, gap, 0 if above == below else 1 if above else -1))
    things = [k for k, d in enumerate(e.dims) if d.part == "" and d.n > 1 and said[ev.dim_col[k]] >= 0.4][:6]
    if per and not num.percent:
        units = things + [k for k, d in enumerate(e.dims) if d.part in UNITS and d.n > 1 and c.cue(UNITS[d.part])]
        out.append(e.per(sure, adds, things, units))
    if c.top:
        out.append(e.top(*c.top, ms[:6], num.percent))
    return out


def best_of(x: np.ndarray, n: int) -> np.ndarray:
    """Positions of the ``n`` largest values. Of equal ones the first are taken, so that every computer takes the same."""
    if len(x) <= n:
        return np.arange(len(x))
    edge = np.partition(x, len(x) - n)[len(x) - n]
    above = np.nonzero(x > edge)[0]
    return np.concatenate([above, np.nonzero(x == edge)[0][: n - len(above)]])


def unique(p: Pool) -> Pool:
    """A and B is the same pair as B and A."""
    swap = (p.d2 >= 0) & (p.d3 < 0) & (p.agg < GROWTH) & ((p.d1 > p.d2) | ((p.d1 == p.d2) & (p.v1 > p.v2)))
    d1, v1 = np.where(swap, p.d2, p.d1), np.where(swap, p.v2, p.v1)
    d2, v2 = np.where(swap, p.d1, p.d2), np.where(swap, p.v1, p.v2)
    base = np.where(swap & (p.base == OF_FIRST), OF_SECOND, np.where(swap & (p.base == OF_SECOND), OF_FIRST, p.base))
    p.d1, p.v1, p.d2, p.v2, p.base = d1, v1, d2, v2, base
    key = np.column_stack([getattr(p, c) for c in COLUMNS if c not in ("value", "rows")]).astype(np.int64)
    _, i = np.unique(key, axis=0, return_index=True)
    return p.take(np.sort(i))


_weights: dict[str, np.ndarray] = {}


def weights(which: str = "alone") -> np.ndarray:
    """``alone`` for one number, ``together`` when the rest of the report is known too."""
    if not _weights:
        saved = json.loads((resources.files("num2sql") / "weights.json").read_text())
        _weights.update({k: np.array(list(w.values())) for k, w in saved.items()})
        assert list(saved["alone"]) == FEATURES, "weights.json does not match this version"
    return _weights[which]


def softmax(s: np.ndarray) -> np.ndarray:
    s = np.exp(s - s.max())
    return s / s.sum()
