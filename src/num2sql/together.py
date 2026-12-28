"""Numbers from one report explain each other.

A report often leaves out rows without saying so: test orders, guest episodes,
cancelled bookings. One number cannot show that. Twenty can, because the same
hidden filter makes all of them fit.
"""

from __future__ import annotations

import numpy as np

from .search import DISTINCT, PERCENT, SHARE, Pool

FEATURES = "d_filter d_column d_hidden d_measure d_agg d_base".split()
GROUPS = {"f": ("f1", "f2", "f3"), "c": ("c1", "c2", "c3"), "m": ("m",), "a": ("a",), "b": ("b",)}


def keys(p: Pool, ev) -> dict[str, np.ndarray]:
    """What each candidate has in common with candidates for other numbers. ``ev`` is a rank.Evidence."""
    agg = np.asarray(p.agg)
    out = {"m": np.where((p.measure < len(ev.e.measures)) & (agg != DISTINCT), p.measure, -1), "a": agg,
           "b": np.where((agg == PERCENT) | (agg == SHARE), p.base, -1)}
    for n, d, v in (("1", p.d1, p.v1), ("2", p.d2, p.v2), ("3", p.d3, p.v3)):
        i = ev.at(d, v)
        f = out["f" + n] = ev.same[i]
        out["c" + n] = np.where(f >= 0, ev.dim_col[d], -1)
        out["h" + n] = np.where(f >= 0, 1 - ev.support[i], 0.0)
    return out


def _use(k: dict, prob: np.ndarray, names: tuple[str, ...], n: int) -> np.ndarray:
    """Expected use of each filter, column or function by one number."""
    out = np.zeros(n)
    for name in names:
        ok = k[name] >= 0
        out += np.bincount(k[name][ok], weights=prob[ok], minlength=n)
    return out


def use(ks: list[dict], probs: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
    """For each number: how much the other numbers use each filter, column, measure and function."""
    top = {n: 1 + max(int(max(k[a].max(initial=-1) for a in names)) for k in ks) for n, names in GROUPS.items()}
    own = [{n: _use(k, p, GROUPS[n], top[n]) for n in GROUPS} for k, p in zip(ks, probs)]
    total = {n: np.sum([o[n] for o in own], axis=0) for n in GROUPS}
    return [{n: np.concatenate([np.maximum(total[n] - o[n], 0), np.zeros(1)]) for n in GROUPS} for o in own]  # index -1 is "none"


def features(ks: list[dict], rests: list[dict[str, np.ndarray]]) -> list[np.ndarray]:
    """How much do the *other* numbers of the report favour each candidate?"""
    others, out = max(1, len(ks) - 1), []
    for k, rest in zip(ks, rests):
        lg = {n: np.log1p(v) for n, v in rest.items()}
        share = rest["f"] / others
        out.append(np.column_stack([
            sum(lg["f"][k["f" + n]] for n in "123"),
            sum(lg["c"][k["c" + n]] for n in "123"),
            sum(k["h" + n] * share[k["f" + n]] for n in "123"),
            lg["m"][k["m"]],
            lg["a"][k["a"]],
            lg["b"][k["b"]],
        ]))
    return out
