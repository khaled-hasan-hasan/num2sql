"""Match the words around a number with column names and values.

A small static language model (2 MB, inside the package) says that "flights" and
"trips" are close. It runs on the processor in microseconds and never goes online.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from importlib import resources

import numpy as np

STOP = set(
    "a an the of in on at to for from by with and or but as is are was were be been being it its this that these those "
    "there their they he she his her we our you your i my who whom which what when where while than then so such not no "
    "do does did done has have had having will would can could should may might must just only also very more most much "
    "many some any each every all both either neither about around over under between into out up down off per via if "
    "because during after before since until against among across through said says say according s t re ve ll d m".split()
)
_AR = (
    "في من على إلى الى عن مع هذا هذه ذلك تلك التي الذي الذين اللي ما لا لم لن ليس ليست قد كان كانت كانوا كنا يكون تكون هو هي هم نحن أنا انا "
    "أن ان إن أو او ثم كل بعد قبل بين عند فقط بس مجرد أيضا ايضا كذلك كمان جدا أكثر اكثر اكتر أكتر كثير كثيرة بعض أي اي جميع كلا كلتا حوالي نحو تقريبا قرابة "
    "فوق تحت خلال منذ حتى ضمن عبر ضد لأن لان إذا اذا حسب بحسب وفقا كما مثل حيث بينما لكن لكنها إلا الا أما اما لذلك هنا هناك دون بدون بلا تم تمت يتم سوف "
    "جنيه جنيها جنيهات دولار دولارا دولارات ريال ريالا ريالات درهم درهما دراهم دينار دينارا دنانير يورو إسترليني استرليني إسترلينيا استرلينيا "
    "به بها منه منها منهم له لها لهم لنا فيه فيها عليه عليها عنه عنها إليه إليها لدى لدينا عندنا ده دا دي مش احنا"
).split()
STOP |= set("dollar dollars usd egp euro euros eur gbp sar aed riyals dirhams".split())
STOP |= {*"وبلفك", *_AR, *("و" + w for w in _AR), *"فقد فلا فما فهو فهي فإن فكان فكانت ففي فمن".split()}

#: words that business reports and databases use for the same thing. A match counts for 60%.
SAME = """
sales revenue turnover amount income takings
spend spending spent cost expense expenses expenditure amount
amount value total sum
earnings profit margin
customer customers client clients buyer buyers shopper shoppers
employee employees staff worker workers headcount
supplier suppliers vendor vendors
product products item items article goods sku merchandise
order orders purchase purchases transaction transactions
invoice invoices bill bills
quantity units pieces qty volume
category type kind segment class
department division dept
region area territory zone
country nation market
city town
shop store branch outlet
price rate fee
budget plan planned target
salary salaries wage wages pay payroll
visit visits session sessions
delivery shipping postage freight shipment
refund refunds refunded return returns returned
cancelled canceled cancellation cancellations cancel
"""

TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+(?:\.\d+)?", re.UNICODE)
MARKS = re.compile("[\u0640\u064b-\u065f\u0670]")  # "طلبًا", "مُلغاة", "مـبيعات"
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
SMALL = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split())}
SMALL |= {"first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "twenty": "20", "thirty": "30",
          "forty": "40", "fifty": "50", "sixty": "60"}


def split(text: str) -> list[str]:
    """Words of a sentence or of a column name: "fatal_accidentsPerYear" -> fatal accidents per year."""
    text = MARKS.sub("", unicodedata.normalize("NFKC", str(text))).replace("’", "'")
    return [w.lower().removesuffix("'s") for w in TOKEN.findall(CAMEL.sub(" ", text).replace("_", " "))]


@lru_cache(100_000)
def stem(w: str) -> str:
    """Cut common endings, so "airlines" meets "airline" and "المبيعات" meets "مبيعات"."""
    if w.isdigit() or len(w) < 4:
        return w
    if "\u0600" <= w[0] <= "\u06ff":
        w = re.sub("[إأآ]", "ا", w).replace("ى", "ي").replace("ة", "ه")
        for p in ("وال", "بال", "كال", "فال", "لل", "ال"):
            if w.startswith(p) and len(w) - len(p) >= 3:
                return w[len(p):]
        return w
    for a, b in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ied", "y"), ("ed", ""), ("ly", ""), ("es", "e"), ("s", "")):
        if w.endswith(a) and len(w) - len(a) >= 3 and not w.endswith("ss"):
            w = w[: -len(a)] + b
            break
    return w[:-1] if w.endswith("e") and len(w) > 4 else w


@lru_cache(1)
def synonyms() -> dict[str, tuple[str, ...]]:
    """Stem -> stems of the other words for the same thing."""
    out: dict[str, dict[str, None]] = {}
    for line in SAME.strip().splitlines():
        stems = dict.fromkeys(map(stem, line.split()))
        for s in stems:
            out.setdefault(s, {}).update((t, None) for t in stems if t != s)
    return {s: tuple(ts) for s, ts in out.items()}


class Model:
    """Static word vectors: a phrase is the sum of its word pieces."""

    def __init__(self, vocab: list[str], vectors: np.ndarray):
        self.ids = {w: i for i, w in enumerate(vocab)}
        self.v = vectors.astype(np.float32)
        self._cache: dict[str, np.ndarray] = {}

    @classmethod
    def load(cls) -> Model:
        with resources.as_file(resources.files("num2sql") / "words.npz") as p:
            z = np.load(p)
            return cls(str(z["vocab"]).split("\n"), z["vectors"] * z["scale"][:, None])

    def pieces(self, w: str) -> list[int]:
        out, i = [], 0
        while i < len(w):
            for j in range(len(w), i, -1):
                k = self.ids.get(("##" if i else "") + w[i:j])
                if k is not None:
                    out.append(k)
                    i = j
                    break
            else:
                return []
        return out

    def word(self, w: str) -> np.ndarray:
        got = self._cache.get(w)
        if got is None:
            plain = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
            p = self.pieces(plain)
            got = self._cache[w] = self.v[p].sum(0) if p else np.zeros(self.v.shape[1], np.float32)
        return got

    def phrase(self, words: list[str]) -> np.ndarray:
        """Sum of the word vectors; common words carry little weight by themselves."""
        return np.sum([self.word(w) for w in words], axis=0) if words else np.zeros(self.v.shape[1], np.float32)
