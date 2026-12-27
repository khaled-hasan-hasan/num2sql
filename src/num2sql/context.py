"""How strongly do the words around a number point at each column and each value?"""

from __future__ import annotations

import re
from bisect import bisect_left

import numpy as np

from .arabic import english
from .numbers import DIGITS
from .table import MONTHS, WEEKDAYS, Dim, Range, Table
from .words import SMALL, STOP, Model, split, stem, synonyms

YES_NO = {"yes", "no", "true", "false", "y", "n", "t", "f", "1", "0", "نعم", "لا"}
AR_MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "إبريل": 4, "مايو": 5, "يونيو": 6, "يونيه": 6,
             "يوليو": 7, "يوليه": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12}
MONTH_WORDS = {m.lower(): i + 1 for i, m in enumerate(MONTHS)} | {m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)} | AR_MONTHS
del MONTH_WORDS["may"], MONTH_WORDS["mar"]
_Y = r"((?:1[6-9]|20)\d\d)"
YEAR_RANGES = (  # what to look for, and which ends it gives
    (rf"(?:between|from|بين|من)\s+{_Y}\s+(?:and|to|until|through|till|و|إلى|الى|حتى)\s*{_Y}", "both"),
    (rf"(?<!\d){_Y}\s?(?:-|–|—|to)\s?{_Y}(?!\d)", "both"),
    (rf"{_Y}s\b", "decade"),
    (rf"(?:since|from|منذ|من)\s+{_Y}(?!\d|s\b)", "from"), (rf"(?:after|بعد)\s+{_Y}(?!\d|s\b)", "after"),
    (rf"(?:before|قبل)\s+{_Y}(?!\d|s\b)", "before"), (rf"(?:until|through|up to|حتى)\s+{_Y}(?!\d|s\b)", "to"),
)
#: "2023-24" is one year with two names, and tables keep it under either of them. "FY24" is 2024.
FISCAL = re.compile(r"(?<!\d)(20\d\d)\s?[-–/]\s?(\d\d)(?!\d|[-–/]\d)|(?<!\w)FY\s?['’]?(\d\d)(?!\d)", re.I)
#: "2011-03", "3/2011" and "شهر 3"
YEAR_MONTH = re.compile(r"(?<![\d.,/-])(?:((?:19|20)\d\d)[-/](0[1-9]|1[0-2])|(0?[1-9]|1[0-2])[-/]((?:19|20)\d\d))(?![\d/-]|[.,]\d)")
MONTH_NUMBER = re.compile(r"(?i)(?:(?:^|[,،:(]\s?|(?<!\w)(?:in|for|during)\s)(?:month|الشهر)[\s:]{1,2}|(?<!\w)(?<!كل )[وفبل]?شهر\s)(0?[1-9]|1[0-2])(?![\d/-]|[.,]\d)")
#: "may" is mostly a verb, so it needs a sign that it is the month: "May 2011", "May-11", "in May"
MAY = re.compile(r"(?<!\w)(?:(May|Mar)(?=\.?\s?[-'’/]?\s?\d|\s?[:|,;)]|$)|(?:[Ii]n|[Oo]f|[Dd]uring|[Ff]or|[Ss]ince|[Uu]ntil|[Bb]y|[Ff]rom|[Ll]ast|[Tt]hrough|[Ee]arly|[Ll]ate)\s"
                 r"(May|Mar)(?!\w)|(may|mar)(?=[\s-](?:19|20)\d\d))")
#: "Dec-10" is how Excel writes December 2010
MONTH_YEAR = re.compile(r"(?i)(?<!\w)(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}\s?[-'’]\s?(\d\d)(?![\d/-]|[.,]\d)")
COMPARE = (
    (r"(?:at least|no less than|ما لا يقل عن)\s+[$€£]?([\d,.]*\d)", "lo", True), (r"[$€£]?([\d,.]*\d)\s+(?:or more|or older|or over|\+)", "lo", True),
    (r"(?:over|above|more than|older than|greater than|أكثر من|اكتر من|فوق)\s+[$€£]?([\d,.]*\d)", "lo", False),
    (r"(?:at most|up to|no more than)\s+[$€£]?([\d,.]*\d)", "hi", True), (r"[$€£]?([\d,.]*\d)\s+(?:or less|or fewer|or younger|or under)", "hi", True),
    (r"(?:under|below|less than|fewer than|younger than|أقل من|اقل من|تحت)\s+[$€£]?([\d,.]*\d)", "hi", False),
)
_K = r"(\d+|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|fifty)\s*(%|percent\b)?"
LARGEST = r"(?:top|largest|biggest|best|highest|leading|main)"
#: "sales without a customer number"
MISSING = (r" (no|without|missing|blank|empty|unknown|null|lack|lacks|lacking|unspecified|undisclosed|incomplete|"
           r"not (?:recorded|given|known|specified|provided|filled|available)|بدون|بلا|فارغ|فارغة|ناقص|ناقصة|مفقود|مفقودة|مجهول|مجهولة|غير) ")
#: "had no", "didn't", "are not": then a column with yes and no may well mean the no
NEGATION = (r" (no|not|never|without|none|nobody|neither|nor|cannot|non|\w+n't|\w+n t|fail|failed|still|yet|remain|remained|"
            r"لم|لا|ليس|ليست|غير|بدون|دون|مش|لسه) ")
#: refunds and costs are often stored as negative amounts, and written without the minus
MINUS = (r" (loss|losses|lost|lose|cost|costs|costing|refund|refunds|refunded|return|returns|returned|cancelled|canceled|cancellation|"
         r"cancellations|credit|credits|credited|deficit|negative|minus|expense|expenses|discount|discounts|chargeback|chargebacks|debit|debits|"
         r"debt|withdrawal|withdrawals|outflow|outflows|خسارة|خسائر|خسرنا|تكلفة|كلفتنا|كلفت|مرتجع|مرتجعات|المرتجعات|استرداد|المستردة|ملغاة|الملغاة|"
         r"إلغاء|الغاء|الإلغاءات|الالغاءات|اتلغت|عجز|خصم|خصومات|سالب|مصروفات|المصروفات|ديون) ")
TOP_K = re.compile(rf"\b{LARGEST}\s+{_K}|(?<![\w.]){_K}\s+{LARGEST}\b|(?:أكبر|اكبر|أعلى|اعلى|أهم|اهم)\s+(\d+)\s*(%|٪)?", re.I)
DAY_WORDS = {d.lower(): i + 1 for i, d in enumerate(WEEKDAYS)} | {
    "الاثنين": 1, "الإثنين": 1, "الثلاثاء": 2, "الأربعاء": 3, "الاربعاء": 3, "الخميس": 4, "الجمعة": 5, "السبت": 6, "الأحد": 7, "الاحد": 7}
QUARTERS = ("first|الربع الأول|الربع الاول", "second|الربع الثاني|الربع التاني", "third|الربع الثالث|الربع التالت", "fourth|الربع الرابع")
_model: Model | None = None


def model() -> Model:
    global _model
    if _model is None:
        _model = Model.load()
    return _model


class Phrases:
    """Column names, or the values of one column, ready to be compared with any sentence."""

    def __init__(self, texts: list[str]):
        m = model()
        self.n = len(texts)
        index: dict[str, tuple[list, list]] = {}
        self.total = np.zeros(self.n, np.float32)
        self.vec = np.zeros((self.n, m.v.shape[1]), np.float32)
        self.yes_no = np.zeros(self.n, bool)
        for i, t in enumerate(texts):
            words = split(t[:400])[:40]
            keep = [w for w in words if w not in STOP] or words
            self.yes_no[i] = str(t).strip().lower() in YES_NO
            for w, k in {stem(w): weight(w) for w in keep}.items():
                self.total[i] += k
                ids, ks = index.setdefault(w, ([], []))
                ids.append(i)
                ks.append(k)
            v = m.phrase(keep)
            size = np.linalg.norm(v)
            if size > 0:
                self.vec[i] = v / size
        #: stem -> phrases that contain it, and its weight in each
        self.index = {w: (np.array(ids), np.array(ks, np.float32)) for w, (ids, ks) in index.items()}
        self.sorted = sorted(w for w in self.index if len(w) >= 4 and not w.isdigit())

    def find(self, s: str) -> list[tuple[str, float]]:
        """Stems like ``s`` in these phrases: itself, one that only differs in its ending, or another word for the same thing."""
        if s in self.index:
            return [(s, 1.0)]
        if s[-1:] == "ا" and len(s) > 3 and s[:-1] in self.index:  # "45 طلبا": the ending of a counted word
            return [(s[:-1], 1.0)]
        got, i = [], bisect_left(self.sorted, s[:4])
        while len(s) >= 5 and not s.isdigit() and i < len(self.sorted) and self.sorted[i].startswith(s[:4]):
            w, short = self.sorted[i], min(len(s), len(self.sorted[i]))
            same = next((k for k in range(short) if s[k] != w[k]), short)
            if same >= max(4, short - 1) and max(len(s), len(w)) - same <= 4 and same >= 0.6 * max(len(s), len(w)):
                got.append((w, 0.8))
            i += 1
        return got[:3] or [(t, 0.6) for t in synonyms().get(s, ()) if t in self.index]


def years(text: str) -> dict[int, set[str]]:
    """The years in a text, each with the words that name it."""
    out = {int(w): {str(int(w))} for w in re.findall(r"(?<!\d)(?:1[6-9]|20)\d\d(?!\d)", text)}
    for a, b, short in FISCAL.findall(text):
        if short:
            out.setdefault(2000 + int(short), set()).add(f"{int(short):02}")
        elif int(b) == (int(a) + 1) % 100:
            for y in (int(a), int(a) + 1):
                out.setdefault(y, set()).update((str(int(a)), f"{int(b):02}"))
    for short in MONTH_YEAR.findall(text):
        out.setdefault(2000 + int(short), set()).add(f"{int(short):02}")
    return out


def meanings(w: str) -> tuple[str, ...]:
    """Stems to look for: the word itself, and its English meanings when it is Arabic."""
    return tuple(dict.fromkeys([stem(w), *map(stem, english(w))]))


def weight(w: str) -> float:
    """Rare words say more than common ones. The length of a static vector already knows this."""
    if w.isdigit():
        return 1.0
    return float(np.clip(np.linalg.norm(model().word(w)) / 1.5, 0.3, 2.0)) if w not in STOP else 0.2


class Context:
    """The sentence around a number, and whatever else the reader saw before it."""

    def __init__(self, sentence: str = "", start: int = 0, end: int = 0, before: str = "", noun: str = ""):
        """``noun`` is what the rows are called: in a table of orders, the word "orders" names no column."""
        sentence, before = sentence.translate(DIGITS), before.translate(DIGITS)
        skip = STOP | {w for w in split(sentence + " " + before) if noun and stem(w) == noun}
        self.sentence, self.before, self.skip = sentence, before, skip
        left, right = split(sentence[:start]), split(sentence[end:])
        self.tokens = left + right
        dist = [len(left) - i for i in range(len(left))] + [i + 1 for i in range(len(right))]
        keep = [(w, d) for w, d in zip(self.tokens, dist) if w not in skip][:63]
        self.words = [next(iter(english(w)), w) for w, _ in keep]
        self.dist = np.array([d for _, d in keep], np.float32)
        self.stems = [meanings(w) for w, _ in keep]
        self.weights = np.array([weight(w) for w in self.words], np.float32)
        self.near = np.exp(-self.dist / 8) if len(keep) else np.zeros(0, np.float32)
        far = [w for w in split(before) if w not in skip]
        self.far = list(dict.fromkeys(s for w in far for s in meanings(w)))
        self.windows = self._windows(self.words, (1, 2, 3, 4, 6, 9, 14))
        self.far_windows = self._windows([next(iter(english(w)), w) for w in far[:200]], (2, 4, 8))
        # Arabic writes "and", "with", "for" and "so" as one letter in front of the word: "بزيادة" is "with an increase"
        self.bare = [w[1:] if len(w) > 4 and w[0] in "وبفل" and w[1] >= "\u0600" else w for w in self.tokens]
        self.text = f" {' '.join([*self.tokens, '|', *(b for w, b in zip(self.tokens, self.bare) if b != w)])} "
        self.numbers = {SMALL.get(w, w) for w in self.tokens}
        rest = sentence[:start] + " " * (end - start) + sentence[end:]
        self.months = {MONTH_WORDS[w] for w in self.tokens if w in MONTH_WORDS}
        #: months written as numbers, "may" and "mar", each with the words that name it
        self.month_names: dict[int, set[str]] = {}
        for x in [*MONTH_NUMBER.findall(rest), *(a or b for _, a, b, _ in YEAR_MONTH.findall(rest))]:
            self.month_names.setdefault(int(x), set()).add(x)
        for m in MAY.finditer(rest):
            word = m[m.lastindex].lower()
            self.month_names.setdefault(5 if word == "may" else 3, set()).add(word)
        self.months |= set(self.month_names)
        self.days = {DAY_WORDS[w.rstrip("s")] for w in self.tokens if w.rstrip("s") in DAY_WORDS}
        self.years = years(sentence)
        self.said = {int(w.replace(",", "")) for w in re.findall(r"(?<![\d.,])\d[\d,]*(?![\d.])", sentence[:start] + " " + sentence[end:]) if w.replace(",", "").isdigit()}
        self.said |= {int(SMALL[w]) for w in self.tokens if w in SMALL}
        self.far_years = years(before)
        #: the words right next to the number: "grew 12%", "a 5% drop"
        self.beside = f" {' '.join([*left[-3:], '|', *right[:3], '|', *[w[1:] for w in left[-3:] if len(w) > 4 and w[0] in 'وبفل']])} "
        self.next = [meanings(w) for w in right if w not in skip][:2]
        #: "45 employees" counts employees: the word after the number, as one bit. 0 without one, and when the rows are called that
        after, k = next((w for w in right if w not in STOP), None), sum(w not in skip for w in left)
        self.counted = np.uint64(1 << k if after and after not in skip and k < 63 else 0)
        self.none = self.cue(r" (no|none|zero|never|without|nobody|بدون|صفر|لا) ")
        self.negated = self.cue(NEGATION)
        self.missing = self.cue(MISSING)
        self.minus = self.cue(MINUS)
        self._kept = [w for w, _ in keep]
        #: year ranges, and comparisons with other numbers than the one we are looking for
        self.year_ranges: list[Range] = []
        #: "the top 10 customers" gives (10, False), "the top 10% of customers" (10, True)
        self.top: tuple[int, bool] | None = None
        for m in TOP_K.finditer(rest):
            k, share = next((m[i], m[i + 1]) for i in (1, 3, 5) if m[i])
            self.top = int(SMALL.get(k.lower(), k)), bool(share)
        low, taken = rest.lower(), set()
        for pattern, kind in YEAR_RANGES:
            for m in re.finditer(pattern, low):
                y = [int(g) for g in m.groups()]
                if taken & set(range(*m.span())) or (kind == "both" and y[1] < y[0]):
                    continue
                taken |= set(range(*m.span()))
                self.year_ranges.append({"both": lambda: Range(y[0], y[1]), "decade": lambda: Range(y[0], y[0] + 9),
                                         "from": lambda: Range(y[0], None), "after": lambda: Range(y[0], None, False),
                                         "before": lambda: Range(None, y[0], False), "to": lambda: Range(None, y[0])}[kind]())
        #: years that only appear as the end of a range are weaker as "that year"
        self.edge_years = {int(x) for r in self.year_ranges for x in (r.lo, r.hi) if x is not None}
        self.compares: list[Range] = []
        for pattern, side, closed in COMPARE:
            for m in re.finditer(pattern, low):
                x = float(m[1].replace(",", "")) if re.fullmatch(r"[\d,]*\d(?:\.\d+)?", m[1]) else None
                if x is not None and x not in self.years and not taken & set(range(*m.span())):
                    self.compares.append(Range(x if side == "lo" else None, x if side == "hi" else None, closed))

    def cue(self, pattern: str) -> bool:
        return bool(re.search(pattern, self.text))

    def follow(self, pattern: str) -> list[list[tuple[str, ...]]]:
        """The two words after each place with ``pattern``. After "highest" and "per" they say what is meant."""
        out = []
        for words in (self.tokens, self.bare):
            text = f" {' '.join(words)} "
            for m in re.finditer(pattern, text):
                k = text.count(" ", 0, m.end()) - 1
                got = [meanings(w) for w in self.tokens[k : k + 6] if w not in self.skip][:2]
                if got and got not in out:
                    out.append(got)
        return out

    def where(self, test) -> int:
        """The places of some words in the sentence, one bit each."""
        return sum(1 << j for j, w in enumerate(self._kept) if test(w))

    def _dates(self) -> tuple[dict, dict, dict]:
        got = getattr(self, "_seen_dates", None)
        if got is None:
            got = self._seen_dates = (
                {y: self.where(names.__contains__) for y, names in self.years.items()},
                {m: self.where(lambda w: MONTH_WORDS.get(w) == m or w in self.month_names.get(m, ())) for m in self.months},
                {d: self.where(lambda w: DAY_WORDS.get(w.rstrip("s")) == d) for d in self.days})
        return got

    @staticmethod
    def _windows(words: list[str], sizes) -> np.ndarray:
        m = model()
        if not words:
            return np.zeros((0, m.v.shape[1]), np.float32)
        v = np.cumsum(np.vstack([np.zeros(m.v.shape[1])] + [m.word(w) for w in words]), axis=0)
        out = [v[i + n] - v[i] for n in sizes if n < len(words) for i in range(len(words) - n + 1)] + [v[-1]]
        w = np.array(out, np.float32)
        return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)

    def score(self, p: Phrases) -> dict[str, np.ndarray]:
        """Evidence for every phrase: shared words, meaning, closeness, and which words were used."""
        lex, near, far = np.zeros(p.n, np.float32), np.zeros(p.n, np.float32), np.zeros(p.n, np.float32)
        used = np.zeros(p.n, np.uint64)
        best: dict[str, float] = {}
        for j, (stems, k) in enumerate(zip(self.stems, self.near)):
            for s in stems:
                best[s] = max(best.get(s, 0.0), float(k))
                for w, _ in p.find(s):
                    used[p.index[w][0]] |= np.uint64(1 << j)
        credit: dict[str, tuple[float, float]] = {}  # a word of the phrase counts once, by its best match
        for s, k in best.items():
            for w, c in p.find(s):
                a, b = credit.get(w, (0.0, 0.0))
                credit[w] = (max(a, c), max(b, c * k))
        for w, (a, b) in credit.items():
            i, k = p.index[w]
            lex[i] += k * a
            near[i] += k * b
        for s in self.far:
            for w, c in p.find(s):
                i, k = p.index[w]
                far[i] += k * c
        far = np.minimum(far, p.total)
        total = np.maximum(p.total, 1e-6)
        sem = (p.vec @ self.windows.T).max(1) if len(self.windows) else np.zeros(p.n, np.float32)
        farsem = (p.vec @ self.far_windows.T).max(1) if len(self.far_windows) else np.zeros(p.n, np.float32)
        clip = lambda x: np.clip((x - 0.35) / 0.65, 0, 1)
        return {"lex": lex / total, "near": near / total, "sem": clip(sem), "far": far / total,
                "farsem": clip(farsem), "used": used, "yes_no": p.yes_no, "number": np.zeros(p.n, np.float32)}

    def values(self, t: Table, d: Dim) -> dict[str, np.ndarray]:
        """Evidence for each value of a column or date part."""
        if d.part == "" and t.kinds[d.col] == "text":
            return self.score(phrases(d))
        zero = np.zeros(d.n, np.float32)
        used = np.zeros(d.n, np.uint64)
        if d.part == "range":
            sure = np.full(d.n, 1.0 if d.values[0] in self.year_ranges else 0.0, np.float32)
            ends = {f"{x:.15g}" for x in (d.values[0].lo, d.values[0].hi) if x is not None}
            used[0] = self.where(ends.__contains__)
            return {"lex": sure, "near": sure * 0.5, "sem": zero, "far": zero, "farsem": zero,
                    "used": used, "yes_no": np.zeros(d.n, bool), "number": 1 - sure}
        if d.part in ("any", "empty"):
            return {"lex": zero, "near": zero, "sem": zero, "far": zero, "farsem": zero,
                    "used": used, "yes_no": np.full(d.n, d.part == "any" or self.missing), "number": zero}
        hit, late = np.zeros(d.n, np.float32), np.zeros(d.n, np.float32)
        plain = d.part == "" and not (d.n and d.values[0] >= 1500 and d.values[-1] <= 2200)
        in_year, in_month, in_day = self._dates()
        for i, v in enumerate(d.values):
            if d.part == "month":
                hit[i], used[i] = v in self.months, in_month.get(v, 0)
            elif d.part == "weekday":
                hit[i], used[i] = v in self.days, in_day.get(v, 0)
            elif d.part == "quarter":
                words = QUARTERS[v - 1].replace("|", " quarter|", 1)
                hit[i] = bool(re.search(rf" (q ?{v}|{words}) ", self.text))
                if hit[i]:
                    used[i] = self.where({f"q{v}", "q", str(v), "quarter", *QUARTERS[v - 1].replace("|", " ").split()}.__contains__)
            elif d.part == "year" or not plain and d.part == "":
                hit[i], late[i] = (v in self.years) * (0.6 if v in self.edge_years else 1.0), v in self.far_years
                used[i] = in_year.get(v, 0)
            elif d.part in ("year-month", "day"):
                y, m = int(v[:4]), int(v[5:7])
                hit[i] = m in self.months and (y in self.years or (not self.years and y in self.far_years))
                if hit[i]:
                    used[i] = in_month.get(m, 0) | in_year.get(y, 0)
                if d.part == "day":
                    hit[i] *= 1.0 if str(int(v[8:])) in self.numbers else 0.5
                    if hit[i] == 1:
                        used[i] |= np.uint64(self.where(lambda w: SMALL.get(w, w) == str(int(v[8:]))))
            elif str(v) in self.numbers:
                hit[i], used[i] = 1, self.where(lambda w: SMALL.get(w, w) == str(v))
        flag = plain and set(map(str, d.values)) == {"0", "1"}
        return {"lex": zero if plain else hit, "near": zero if plain else hit * 0.5, "sem": zero, "far": late,
                "farsem": zero, "used": used, "yes_no": np.full(d.n, flag),
                "number": hit if plain and not flag else zero}


def ranges(c: Context, t: Table, column: np.ndarray) -> list[Dim]:
    """Filters for the comparisons in the sentence. ``column`` says how strongly each column is mentioned."""
    out, at = [], {name: i for i, name in enumerate(t.kinds)}

    def add(col, x, r):
        hit = r.rows(x)
        if 0 < hit.sum() < len(x):
            d = Dim(col, "range", np.where(hit, 0, -1).astype(np.int32), [r], filled=int((~np.isnan(x)).sum()))
            d.counts = np.array([int(hit.sum())])
            out.append(d)

    if c.year_ranges:
        for d in t.dims:
            if d.part == "year" or d.part == "" and t.kinds[d.col] == "number" and d.n and d.values[0] >= 1500 and d.values[-1] <= 2200:
                x = np.where(d.codes >= 0, np.array(d.values, float)[d.codes], np.nan)
                for r in c.year_ranges:
                    add(d.col, x, r)
    for r in c.compares:
        for m in t.measures:
            if column[at[m.col]] >= 0.4:
                add(m.col, m.data, r)
    return out[:12]


def phrases(d: Dim) -> Phrases:
    got = getattr(d, "_phrases", None)
    if got is None:
        got = d._phrases = Phrases([str(v) for v in d.values])
    return got


def columns(t: Table) -> tuple[Phrases, dict[str, int]]:
    got = getattr(t, "_columns", None)
    if got is None:
        names = list(t.kinds)
        got = t._columns = (Phrases(names), {c: i for i, c in enumerate(names)})
    return got
