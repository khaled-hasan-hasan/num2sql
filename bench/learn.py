"""The model: a weighted sum of features and a softmax over the candidates of one number."""

import json
import os

import claims
import numpy as np
from scipy.optimize import minimize

from num2sql import together
from num2sql.rank import FEATURES, softmax

L2 = 0.001
#: how much one WikiSQL question counts next to one claim from an article
QUESTION = 0.1
#: these are only tried when the words ask for them, and neither data set has such numbers to learn from
BY_HAND = {"a_growth": 2.0, "a_ratio": 0.0, "a_gap": 1.0, "a_top": 2.0, "trend_no": -6.0, "level_no": -3.0, "median_yes": 4.0, "per_ok": 2.0, "money_odd": -2.0}
WEIGHTS = os.path.join(claims.HERE, "..", "src", "num2sql", "weights.json")


def fit(items: list[dict], questions: list[dict] = ()) -> np.ndarray:
    """Give the right queries of each number as much of the probability as possible."""
    use = [x for x in items if "X" in x and x["y"].any()]
    width = use[0]["X"].shape[1]
    k = np.array([1.0] * len(use) + [QUESTION] * len(questions))
    use = use + list(questions)
    X = np.vstack([np.pad(x["X"], ((0, 0), (0, width - x["X"].shape[1]))) for x in use]).astype(np.float32)
    y = np.concatenate([x["y"] for x in use])
    n = np.array([len(x["y"]) for x in use])
    at = np.concatenate([[0], np.cumsum(n)[:-1]])
    g = np.repeat(np.arange(len(use)), n)
    fixed = [FEATURES.index(f) for f in BY_HAND]
    first = np.zeros(width)
    first[fixed] = list(BY_HAND.values())

    def loss(w):
        s = (X @ w.astype(np.float32)).astype(np.float64)
        e = np.exp(s - np.maximum.reduceat(s, at)[g])
        every, good = np.add.reduceat(e, at), np.maximum(np.add.reduceat(e * y, at), 1e-300)
        slope = k[g] * (e / every[g] - e * y / good[g])
        down = (X.T @ slope.astype(np.float32)).astype(np.float64) / k.sum() + 2 * L2 * w
        down[fixed] = 0
        return (k * (np.log(every) - np.log(good))).sum() / k.sum() + L2 * (w @ w), down

    return minimize(loss, first, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x


def with_article(items: list[dict], w: np.ndarray) -> list[dict]:
    """The same claims, plus what the other numbers of the article say about each candidate. No answers are used here."""
    out = {}
    for folder in {x["folder"] for x in items}:
        xs = [x for x in items if x["folder"] == folder and "X" in x]
        if len(xs) > 1:
            ks = [x["keys"] for x in xs]
            extra = together.features(ks, together.use(ks, [softmax(x["X"] @ w) for x in xs]))
        else:
            extra = [np.zeros((len(x["X"]), len(together.FEATURES))) for x in xs]
        for x, d in zip(xs, extra):
            out[x["id"]] = {**x, "X": np.hstack([x["X"], d])}
    return [out.get(x["id"], x) for x in items]


def both(items: list[dict], questions: list[dict] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Weights for one number alone, and for a number together with the rest of its article."""
    alone = fit(items, questions)
    return alone, fit(with_article(items, alone), questions)


def save(alone: np.ndarray, with_others: np.ndarray) -> None:
    names = [*FEATURES, *together.FEATURES]
    out = {"alone": dict(zip(FEATURES, alone)), "together": dict(zip(names, with_others))}
    out = {k: {f: round(float(v), 4) for f, v in w.items()} for k, w in out.items()}
    with open(WEIGHTS, "w") as f:
        json.dump(out, f, indent=1)
