"""Read numbers the way people write them, in English and in Arabic.

``parse("$9.69 million")`` gives the value, plus the interval of exact values
that somebody could honestly have rounded to those words. Everything else in
num2sql compares query results with that interval.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬٪", "01234567890123456789.,%")

SCALES = {
    "k": 1e3, "thousand": 1e3, "thousands": 1e3, "ألف": 1e3, "الف": 1e3, "آلاف": 1e3, "الاف": 1e3,
    "m": 1e6, "mn": 1e6, "mio": 1e6, "million": 1e6, "millions": 1e6, "مليون": 1e6, "ملايين": 1e6,
    "b": 1e9, "bn": 1e9, "billion": 1e9, "billions": 1e9, "مليار": 1e9, "مليارات": 1e9, "بليون": 1e9,
    "t": 1e12, "tn": 1e12, "trillion": 1e12, "trillions": 1e12, "تريليون": 1e12,
}
PERCENT = {"%", "percent", "per cent", "pct", "بالمئة", "بالمائة", "بالمية", "في المئة", "في المائة", "في المية"}

UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
AR_WORDS = {
    "واحد": 1, "واحدة": 1, "اثنان": 2, "اثنين": 2, "اتنين": 2, "ثلاثة": 3, "ثلاث": 3, "تلاتة": 3, "تلات": 3,
    "أربعة": 4, "اربعة": 4, "أربع": 4, "اربع": 4, "خمسة": 5, "خمس": 5, "ستة": 6, "ست": 6, "سبعة": 7, "سبع": 7,
    "ثمانية": 8, "تمانية": 8, "ثمان": 8, "تمن": 8, "تسعة": 9, "تسع": 9, "عشرة": 10, "عشر": 10,
    "عشرين": 20, "عشرون": 20, "ثلاثين": 30, "ثلاثون": 30, "تلاتين": 30, "أربعين": 40, "أربعون": 40, "اربعين": 40,
    "خمسين": 50, "خمسون": 50, "ستين": 60, "ستون": 60, "سبعين": 70, "سبعون": 70, "ثمانين": 80, "ثمانون": 80,
    "تمانين": 80, "تسعين": 90, "تسعون": 90, "مئة": 100, "مائة": 100, "مية": 100, "ميه": 100,
}
AR_TEENS = {"أحد": 1, "احد": 1, "إحدى": 1, "احدى": 1, "اثنا": 2, "اثنى": 2, "اثني": 2, "اثنتا": 2, "اثنتي": 2}
FRACTIONS = {
    "half": 50.0, "one-half": 50.0, "a third": 100 / 3, "one third": 100 / 3, "one-third": 100 / 3,
    "two thirds": 200 / 3, "two-thirds": 200 / 3, "a quarter": 25.0, "one quarter": 25.0, "one-quarter": 25.0,
    "three quarters": 75.0, "three-quarters": 75.0, "a fifth": 20.0, "one-fifth": 20.0, "one fifth": 20.0,
    "two-fifths": 40.0, "three-fifths": 60.0, "a tenth": 10.0, "one-tenth": 10.0,
    "نصف": 50.0, "نص": 50.0, "ثلث": 100 / 3, "تلت": 100 / 3, "ثلثي": 200 / 3, "تلتين": 200 / 3, "ثلثين": 200 / 3,
    "ربع": 25.0, "ثلاثة أرباع": 75.0, "تلات تربع": 75.0, "خمس الـ": 20.0,
}
ABOUT = {"about", "around", "roughly", "approximately", "some", "circa", "حوالي", "تقريبا", "تقريبًا", "نحو"}
NEARLY = {"nearly", "almost", "close to", "just under", "just shy of", "قرابة", "يقارب", "ما يقارب"}
OVER = {"over", "more than", "above", "at least", "upwards of", "أكثر من", "اكتر من", "أكتر من", "فوق", "ما يزيد عن"}
UNDER = {"under", "less than", "below", "fewer than", "at most", "أقل من", "اقل من", "تحت"}

_words = "|".join(sorted(map(re.escape, list(UNITS) + list(TENS)), key=len, reverse=True))
_scale = "|".join(sorted(map(re.escape, SCALES), key=len, reverse=True))
_pct = "|".join(sorted(map(re.escape, PERCENT), key=len, reverse=True))
_frac = "|".join(sorted(map(re.escape, FRACTIONS), key=len, reverse=True))
_ar = "|".join(sorted(map(re.escape, AR_WORDS), key=len, reverse=True))
_one, _teen, _ten, _hundred = ("|".join(sorted(ws, key=len, reverse=True)) for ws in (
    [w for w, v in AR_WORDS.items() if v < 10], [*AR_TEENS, *(w for w, v in AR_WORDS.items() if 2 < v < 10)],
    [w for w, v in AR_WORDS.items() if 10 < v < 100], [w for w, v in AR_WORDS.items() if v == 100]))
_small = rf"(?:{_teen})\sعشرة?|(?:{_one})\sو\s?(?:{_ten})"  # خمسة عشر, خمسة وعشرون
_end = "(?:ًا|اً|ا|ً)?"  # the ending of a counted word: 25 ألفًا, 30 مليونا
_money = (r"(?:(?=\s?(?P<aft>[$€£](?!\s?[\d.])|(?:US\s)?dollars?(?!\w)|euros?(?!\w)|riyals?(?!\w)|dirhams?(?!\w)|(?:EGP|USD|EUR|GBP|SAR|AED|LE)(?!\w)|"
          r"جنيه|دولار|ريال|درهم|دراهم|دينار|دنانير|يورو|ج\.م|ر\.س|د\.إ))|)")  # 5,000 EGP, 5,000 جنيه
NUMBER = re.compile(
    rf"""
    (?:(?<![\w.])|(?<=(?<!\w)[وبلفك])|(?<=(?<!\w)[بلك]ـ))(?P<lead>%\s?)?(?P<cur>[$€£¥]|US\$|EGP\s?|USD\s?|SAR\s?|AED\s?|EUR\s?|GBP\s?)?\s?
    (?P<sign>[-−–](?=\d|\.\d))?
    (?P<num>\d{{1,3}}(?:[,،]\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)
    (?:\s?-?(?P<scale>{_scale}){_end}(?![\w]))?
    (?:\s?-?(?P<pct>{_pct})(?![\w]))?
    (?P<ord>st|nd|rd|th)?(?![\w]){_money}
    |
    (?<![\w-])(?P<frac>{_frac})(?![\w-])(?:\s(?:(?:of\s)?an?\s)?(?P<fscale>thousand|million|billion|trillion|ألف|الف|مليون|مليار)(?!\w))?
    |
    (?<![\w-])(?P<word>(?:{_words})(?:[\s-](?:and\s)?(?:{_words}|hundred|dozen|thousand))*
        |a\s(?:hundred|dozen|thousand))(?![\w-])
    (?:\s(?P<wscale>million|billion|thousand|trillion)(?!\w))?
    (?:\s?(?P<wpct>percent|per\scent)(?!\w))?
    |
    (?<!\w)(?P<ar>(?:{_hundred})\sو\s?(?:{_small}|{_ar})|{_small}|{_ar}){_end}(?!\w)
    (?:\s(?P<arscale>ألف|الف|آلاف|الاف|مليون|ملايين|مليار|مليارات){_end}(?!\w))?(?:\s?(?P<arpct>{_pct})(?!\w))?
    """,
    re.VERBOSE | re.IGNORECASE,
)


@dataclass
class Number:
    """A number as somebody wrote it."""

    text: str
    value: float
    unit: float  #: size of the last digit written, 10,000 for "9.69 million"
    percent: bool = False
    currency: str = ""
    hedge: str = ""  #: "about", "nearly", "over", "under" or nothing
    start: int = 0
    end: int = 0
    word: bool = False  #: written as a word or a fraction, not in digits

    @property
    def lo(self) -> float:
        """Smallest exact value that is honestly written this way."""
        return self.value - self.unit / 2

    @property
    def hi(self) -> float:
        return self.value + self.unit / 2

    @property
    def round_unit(self) -> float:
        """Unit if the trailing zeros were rounding too: 110,000 may mean 107,300."""
        if self.unit != 1 or self.value == 0 or self.value != int(self.value):
            return self.unit
        v, u = int(abs(self.value)), 1
        while v % 10 == 0:
            v //= 10
            u *= 10
        return float(u if u < abs(self.value) else u / 10)

    def matches(self, x):
        """Would an honest writer round ``x`` to these digits? Works on arrays too."""
        eps = 1e-9 * np.maximum(1.0, np.abs(x))
        return (x >= self.lo - eps) & (x <= self.hi + eps)

    def roughly(self, x):
        """The same, but allowing for words such as "nearly half", "over 300" and for round numbers."""
        off = np.asarray(x, float) - self.value
        wide = max(self.round_unit, self.unit)
        near = self.round_unit / 2 if self.round_unit > self.unit else 0.0
        if self.word and self.percent:  # "half", "a third"
            near = 1.1 * self.unit
        if self.hedge in ("about", "nearly"):
            near = max(near, wide / 2, 0.03 * abs(self.value))
        ok = np.abs(off) <= near * (1 + 1e-9)
        far = max(wide, 0.1 * abs(self.value))
        if self.hedge == "over":
            ok = (off > 0) & (off <= far)
        elif self.hedge == "under":
            ok = (off < 0) & (off >= -far)
        elif self.hedge == "nearly":
            ok |= (off < 0) & (off >= -far)
        return ok & ~self.matches(x)


def _word_value(s: str) -> float:
    total, part = 0.0, 0.0
    for w in re.split(r"[\s-]+", s.lower()):
        if w in UNITS:
            part += UNITS[w]
        elif w in TENS:
            part += TENS[w]
        elif w == "hundred":
            part = max(part, 1) * 100
        elif w == "dozen":
            part = max(part, 1) * 12
        elif w == "thousand":
            total += max(part, 1) * 1000
            part = 0
        elif w == "a":
            part = 0
    return total + part


def _ar_value(s: str) -> int:
    """خمسة وعشرون is five and twenty."""
    known = AR_TEENS | AR_WORDS
    return sum(known.get(w) or known.get(w[1:], 0) for w in s.split())


def _hedge(before: str) -> str:
    b = " ".join(before.lower().split())[-24:]
    for kind, words in (("nearly", NEARLY), ("over", OVER), ("under", UNDER), ("about", ABOUT)):
        if any(re.search(rf"(?:^|\s){re.escape(w)}(?:\sa|\sthe)?$", b) for w in words):
            return kind
    return ""


def find_numbers(text: str) -> list[Number]:
    """Every number written in ``text``, in digits or in words, left to right."""
    t = text.translate(DIGITS)
    out = []
    for m in NUMBER.finditer(t):
        if m["ord"]:
            continue
        if m["num"]:
            raw = re.sub("[,،]", "", m["num"])
            scale = SCALES.get((m["scale"] or "").lower(), 1.0)
            decimals = len(raw.split(".")[1]) if "." in raw else 0
            value, unit = float(raw) * scale, 10.0**-decimals * scale
            if m["sign"]:
                value = -value
            percent = bool(m["pct"] or m["lead"])
            n = Number(m[0].strip(), value, unit, percent, (m["cur"] or not percent and m["aft"] or "").strip())
        elif m["fscale"]:  # half a million
            scale = SCALES[m["fscale"].lower()]
            n = Number(m[0], FRACTIONS[m["frac"].lower()] / 100 * scale, scale / 10, word=True)
        elif m["frac"]:
            n = Number(m[0], FRACTIONS[m["frac"].lower()], 5.0, True, word=True)
        elif m["word"]:
            scale = SCALES.get((m["wscale"] or "").lower(), 1.0)
            n = Number(m[0], _word_value(m["word"]) * scale, scale, bool(m["wpct"]), word=True)
        else:
            scale = SCALES.get(m["arscale"] or "", 1.0)
            n = Number(m[0], _ar_value(m["ar"]) * scale, scale, bool(m["arpct"]), word=True)
        lead = len(m[0]) - len(m[0].lstrip())
        n.start, n.end = m.start() + lead, m.end()
        n.text = text[n.start : n.end]
        n.hedge = _hedge(t[: n.start])
        out.append(n)
    return out


def parse(text: str) -> Number:
    """The first number in ``text``. Raises ValueError when there is none."""
    alone = {"quarter": 25.0, "third": 100 / 3, "fifth": 20.0, "tenth": 10.0}.get(str(text).strip().lower())
    if alone:
        return Number(str(text), alone, 5.0, True, word=True)
    found = find_numbers(str(text))
    if not found:
        raise ValueError(f"no number in {text!r}")
    return found[0]


def show(x: float, percent: bool = False) -> str:
    """Format a query result for people: 14631715548 -> 14,631,715,548."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nothing"
    if float(x) == int(x) and abs(x) < 1e15:
        s = f"{int(x):,}"
    else:
        s = f"{x:,.2f}" if abs(x) >= 1 else f"{x:.4g}"
    return s + ("%" if percent else "")
