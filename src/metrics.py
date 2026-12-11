"""Budget-based ranking metrics for journal entry testing (RQ1-RQ3).

An auditor reviews the top k entries of a ranking (the review budget). For every
method the metrics answer: how many of the k reviewed entries are anomalies, and
how many anomalies of the whole fiscal year were found.

Conventions (D14, decided 23 Nov 2026, budgets changed 25 Nov 2026):
  - Higher score = more suspicious. NaN score = entry is not on the method's list
    (e.g. outside the JET prefilter); it is never reviewed.
  - Ties are broken by a seeded random permutation, never by row order
    (row order = CSV order and may carry generator structure). Report the mean
    over several seeds.
  - Recall and AP use ALL anomalies of the evaluated year as denominator, so an
    anomaly that a method cannot reach (e.g. outside the JET list) counts as missed.
  - Budgets are absolute numbers of reviews (auditor capacity), the same set as
    Gronewald, Scherer et al. (2026): 25, 50, 100, 250, 500, 1,000, 2,000; main
    budgets in the text are k = 100 and k = 1,000.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BUDGETS_ABS = (25, 50, 100, 250, 500, 1000, 2000)   # D14: same as the preprint
MAIN_BUDGETS = ("k100", "k1000")
SEEDS = (0, 1, 2, 3, 4)


def budgets() -> dict[str, int]:
    """Budget label -> number of reviewed entries: {'k25': 25, ..., 'k2000': 2000}."""
    return {f"k{k}": k for k in BUDGETS_ABS}


def review_order(scores, seed: int) -> np.ndarray:
    """Indices of the entries in review order: score descending, ties in random order.

    Entries with a NaN score are not on the list and are left out.
    """
    s = np.asarray(scores, dtype=float)
    on_list = np.flatnonzero(~np.isnan(s))
    tie_key = np.random.default_rng(seed).random(on_list.size)
    order = np.lexsort((tie_key, -s[on_list]))   # last key sorts first: score desc, then random
    return on_list[order]


def metrics_at_k(order: np.ndarray, labels, k: int) -> dict:
    """Hits, precision, recall and false positives when the top k of `order` are reviewed.

    If the list is shorter than k, only the listed entries are reviewed (n_reviewed < k).
    """
    y = np.asarray(labels).astype(bool)
    reviewed = order[:k]
    n_rev = reviewed.size
    hits = int(y[reviewed].sum())
    n_pos = int(y.sum())
    return {
        "k": k,
        "n_reviewed": n_rev,
        "hits": hits,
        "fp": n_rev - hits,
        "precision": hits / n_rev if n_rev else 0.0,
        "recall": hits / n_pos if n_pos else 0.0,
    }


def average_precision(order: np.ndarray, labels) -> float:
    """Mean of the precision at each hit, divided by ALL anomalies of the year.

    Anomalies that are not on the list contribute 0 (they are never found).
    """
    y = np.asarray(labels).astype(bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    hit = y[order]
    if not hit.any():
        return 0.0
    ranks = np.flatnonzero(hit) + 1                  # 1-based positions of the hits
    precision_at_hits = np.arange(1, ranks.size + 1) / ranks
    return float(precision_at_hits.sum() / n_pos)


def evaluate(scores, labels, seeds=SEEDS, budget_map: dict | None = None) -> pd.DataFrame:
    """One row per seed and budget: k, n_reviewed, hits, fp, precision, recall, ap, list_size."""
    y = np.asarray(labels)
    budget_map = budget_map or budgets()
    rows = []
    for seed in seeds:
        order = review_order(scores, seed)
        ap = average_precision(order, y)
        for name, k in budget_map.items():
            r = metrics_at_k(order, y, k)
            rows.append({"seed": seed, "budget": name, **r, "ap": ap, "list_size": order.size})
    return pd.DataFrame(rows)


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds, one row per budget (in budget order)."""
    cols = ["n_reviewed", "hits", "fp", "precision", "recall", "ap"]
    g = per_seed.groupby("budget", sort=False)
    out = g[cols].mean().add_suffix("_mean").join(g[["precision", "recall"]].std(ddof=0).add_suffix("_sd"))
    out.insert(0, "k", g["k"].first())
    return out.reset_index()


def tag(per_seed: pd.DataFrame, **labels) -> pd.DataFrame:
    """Put descriptive columns (method, detector, setting, fy, ...) in front of the per-seed
    metrics, so that the rows of several runs can be stacked into one result table."""
    out = per_seed.copy()
    for i, (name, value) in enumerate(labels.items()):
        out.insert(i, name, value)
    return out


# --- Notebook 07: type-aware metrics (Gronewald, Scherer & Mehdiyev, 2026, Section 3) -----------

def fair_share_caps(n_per_type, k: int) -> np.ndarray:
    """Fair-share cap c_t of every type at budget k (preprint Eq. 3, "water filling").

    The budget is shared equally among the types; a type with fewer anomalies than its share keeps
    all of them, and what it cannot use is shared equally among the other types. The caps add up to
    min(k, all anomalies) and can be fractions (k = 100, 8 large types: 12.5 each).
    Example from the preprint: k = 100, types of 10 / 30 / 200 / 400 -> caps 10 / 30 / 30 / 30."""
    n = np.asarray(n_per_type, dtype=float)
    caps = np.zeros(n.size)
    left = min(float(k), n.sum())
    open_ = np.ones(n.size, dtype=bool)               # types that do not have their cap yet
    while open_.any():
        share = left / open_.sum()
        small = open_ & (n <= share)                  # these types cannot use their equal share
        if not small.any():
            caps[open_] = share
            break
        caps[small] = n[small]
        left -= n[small].sum()
        open_ &= ~small
    return caps


def type_metrics(order: np.ndarray, marking, jet_any, k: int) -> pd.DataFrame:
    """Hits per anomaly type among the first k entries of `order`, split inside / outside the JET list.

    One row per type t (marking 1-8 present in the year) and one row 'all':
      n, n_in, n_out   anomalies of the type in the year (inside / outside the JET union)
      f, f_in, f_out   of these, how many are among the first k reviewed entries
      recall = f / n (R_t@k), ceiling = min(1, k / n), cap = fair-share cap c_t (Eq. 3)
    Row 'all': the totals, plus tc = number of types with f >= 1 (TC@k, Eq. 2) and
    fsr = mean over the types of min(f, cap) / cap (FSR@k with equal weights, Eq. 4)."""
    mark = np.asarray(marking)
    jet = np.asarray(jet_any) == 1
    top = np.zeros(mark.size, dtype=bool)
    top[order[:k]] = True
    types = [t for t in range(1, 9) if (mark == t).any()]
    n = np.array([(mark == t).sum() for t in types])
    caps = fair_share_caps(n, k)
    rows = []
    for t, n_t, c_t in zip(types, n, caps):
        is_t = mark == t
        f = int((is_t & top).sum())
        rows.append({"marking": f"M{t}", "n": int(n_t), "n_in": int((is_t & jet).sum()), "n_out": int((is_t & ~jet).sum()),
                     "f": f, "f_in": int((is_t & top & jet).sum()), "f_out": int((is_t & top & ~jet).sum()),
                     "recall": f / n_t, "ceiling": min(1.0, k / n_t), "cap": c_t})
    out = pd.DataFrame(rows)
    total = out[["n", "n_in", "n_out", "f", "f_in", "f_out"]].sum()
    all_row = {"marking": "all", **total.astype(int).to_dict(), "recall": total["f"] / total["n"],
               "ceiling": min(1.0, k / total["n"]), "cap": caps.sum(),
               "tc": int((out["f"] >= 1).sum()), "fsr": float((np.minimum(out["f"], out["cap"]) / out["cap"]).mean())}
    return pd.concat([out, pd.DataFrame([all_row])], ignore_index=True)


# --- Notebook 07: paired bootstrap over the entries (D14, preprint Appendix C) -------------------

def resampled_metrics(order: np.ndarray, labels, counts, ks) -> np.ndarray:
    """P@k, FP@k for every k in ks, and AP, when entry i appears counts[i] times in the ledger.

    `order` is the review order on the real ledger; the copies of an entry stand next to each other
    (same score), so the order is not recomputed and no model is refitted. Entries with count 0 are
    not in the resampled ledger. With all counts = 1 this gives exactly metrics_at_k / average_precision.
    Returns one row: [P@k ..., FP@k ..., AP]."""
    y = np.asarray(labels).astype(bool)
    counts = np.asarray(counts)
    reviewed = np.repeat(order, counts[order])          # the resampled review order, copies included
    hit = y[reviewed]
    cum_hits = np.cumsum(hit)
    n_pos = int((counts * y).sum())                     # anomalies of the resampled year (on the list or not)
    prec, fp = [], []
    for k in ks:
        n_rev = min(k, reviewed.size)
        h = int(cum_hits[n_rev - 1]) if n_rev else 0
        prec.append(h / n_rev if n_rev else 0.0)
        fp.append(n_rev - h)
    ranks = np.flatnonzero(hit) + 1
    ap = float((np.arange(1, ranks.size + 1) / ranks).sum() / n_pos) if n_pos else 0.0
    return np.array(prec + fp + [ap])


def bootstrap(orders: dict, labels, ks, n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired bootstrap: the same resampled ledgers for every method.

    orders: {method key: [review order of tie seed 0, 1, ...]}. In every resample the n entries of
    the year are drawn n times with replacement; each method is evaluated on it for every tie seed and
    the seeds are averaged, as in the result tables. Returns {method key: array (n_boot, 2 len(ks) + 1)}
    with columns [P@k ..., FP@k ..., AP]; row b of two methods comes from the same resample b, so their
    difference is a paired difference."""
    n = len(labels)
    rng = np.random.default_rng(seed)
    out = {key: np.empty((n_boot, 2 * len(ks) + 1)) for key in orders}
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)    # how often each entry was drawn
        for key, per_seed in orders.items():
            out[key][b] = np.mean([resampled_metrics(o, labels, counts, ks) for o in per_seed], axis=0)
    return out


def paired_interval(diff, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the bootstrap differences (e.g. 2.5 % and 97.5 % for level 0.95)."""
    a = (1 - level) / 2
    lo, hi = np.quantile(np.asarray(diff), [a, 1 - a])
    return float(lo), float(hi)
