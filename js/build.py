"""Writes tables.json and words.bin: word lists, weights and word vectors for the JavaScript version.

They come straight from the Python package, so the two versions cannot drift apart.  python js/build.py
"""

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from num2sql import arabic, context, numbers, rank, report, table, together, words  # noqa: E402


def verbose(p: str) -> str:
    """A pattern without the spaces that re.VERBOSE ignores, and without escapes that JavaScript refuses."""
    return re.sub(r"(?<!\\)\s+", "", p).replace("\\ ", " ").replace("\\-", "-")


out = {
    "features": rank.FEATURES,
    "more": together.FEATURES,
    "weights": {k: list(v.values()) for k, v in json.loads((HERE.parent / "src/num2sql/weights.json").read_text()).items()},
    "stop": sorted(words.STOP), "small": words.SMALL, "arabic": arabic._table(), "same": words.synonyms(),
    "number": verbose(numbers.NUMBER.pattern), "scales": numbers.SCALES, "units": numbers.UNITS, "tens": numbers.TENS,
    "arWords": numbers.AR_TEENS | numbers.AR_WORDS, "fractions": numbers.FRACTIONS,
    "hedges": [["nearly", sorted(numbers.NEARLY)], ["over", sorted(numbers.OVER)], ["under", sorted(numbers.UNDER)], ["about", sorted(numbers.ABOUT)]],
    "nulls": table.NULLS, "dates": table.DATE_FORMATS, "notAddable": table.NOT_ADDABLE.pattern, "id": table.ID.pattern, "thing": table.THING.pattern, "year": table.YEAR.pattern, "fiscal": context.FISCAL.pattern, "yearMonth": context.YEAR_MONTH.pattern, "may": context.MAY.pattern, "monthYear": context.MONTH_YEAR.pattern, "monthNumber": context.MONTH_NUMBER.pattern, "numbered": report.NUMBERED.pattern, "yearName": report.YEAR_NAME.pattern,
    "months": table.MONTHS, "weekdays": table.WEEKDAYS,
    "yesNo": sorted(context.YES_NO), "monthWords": context.MONTH_WORDS, "dayWords": context.DAY_WORDS, "quarters": context.QUARTERS,
    "yearRanges": context.YEAR_RANGES, "compare": context.COMPARE, "topK": context.TOP_K.pattern, "missing": context.MISSING, "minus": context.MINUS, "negation": context.NEGATION,
    "no": sorted(rank.NO), "pctName": rank.PCT_NAME.pattern, "cues": rank.CUES, "up": rank.UP, "down": rank.DOWN, "trend": rank.TREND, "level": rank.LEVEL, "grewTo": rank.GREW_TO, "above": rank.ABOVE,
    "each": rank.EACH, "led": list(rank.LED.values()), "below": rank.BELOW, "between": rank.BETWEEN, "per": rank.PER, "perUnits": rank.UNITS,
    "sentence": report.SENTENCE.pattern, "abbreviation": report.ABBREVIATION.pattern, "month": report.MONTH, "date": report.DATE.pattern, "code": report.CODE.pattern, "leavesOut": report._OUT.pattern,
}
(HERE / "tables.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

z = np.load(HERE.parent / "src/num2sql/words.npz")
vocab, v, scale = str(z["vocab"]).encode(), z["vectors"], z["scale"].astype("<f4")
assert v.dtype == np.int8 and len(scale) == len(v) == vocab.count(b"\n") + 1
pad = b"\n" * (-len(vocab) % 4)
(HERE / "words.bin").write_bytes(struct.pack("<3I", len(vocab) + len(pad), *v.shape) + vocab + pad + scale.tobytes() + v.tobytes())
print({f: (HERE / f).stat().st_size for f in ("tables.json", "words.bin")}, len(rank.FEATURES), "features")
