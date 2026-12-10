"""Hybrid baselines of Gronewald et al. (2024), H1 and H2 (notebook 04), and the JET prefilter (notebook 05).

H1 (D3): an entry is flagged by the detector if it is among the 2,000 highest scores of the
    year (= the largest review budget of D14, fixed in advance, no labels). The H1 list keeps the
    entries flagged by a JET AND by the detector, ranked by the detector score; all other entries
    are not on the list (score NaN, never reviewed - see src/metrics.py).
H2: the four JET flags J1-J4 are added to the encoding as 0/1 columns and the detector ranks the
    whole ledger. The flags come from the dataset rule attributes (D8), as everywhere else.
    Note: with D4 the models already see lag_days, weekend and nwh, so J3 and J4 repeat part of
    that information; H2 is kept as defined by Gronewald et al. (2024) to stay comparable.
Prefilter (proposal step 4 a, D2): only the entries of the JET union are on the list, ranked by a
    detector score. Variant B uses the scores of the detector fitted on the whole year; variant A
    fits the detector on the JET entries only, with the model-only setting (D21).
Combined score (proposal step 4 b, D7): s = alpha * h / 4 + (1 - alpha) * r over the whole year,
    h = number of JETs hit (0-4), r = the detector score as a rank in (0, 1]; every entry is on the list.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import detectors as det
from .metrics import SEEDS, review_order

JETS = ["J1", "J2", "J3", "J4"]
H1_FLAG_SIZE = 2000   # D3: = the largest budget of D14


def h1_scores(scores, jet_any, seed: int, n_flag: int = H1_FLAG_SIZE) -> np.ndarray:
    """H1 list: detector score for entries in a JET and in the detector's top n_flag; NaN otherwise.

    The top n_flag is taken from the same review order (score descending, ties in random order
    of `seed`) that src/metrics.py uses, so entries tied at position n_flag are cut consistently."""
    s = np.asarray(scores, dtype=float)
    ml_flag = np.zeros(s.size, dtype=bool)
    ml_flag[review_order(s, seed)[:n_flag]] = True
    return np.where(ml_flag & (np.asarray(jet_any) == 1), s, np.nan)


def h2_matrix(X, meta_year: pd.DataFrame) -> np.ndarray:
    """The encoding of one fiscal year with the four JET flags appended as 0/1 columns."""
    flags = meta_year[JETS].to_numpy(dtype=np.float32)
    return np.hstack([np.asarray(X, dtype=np.float32), flags])


def prefilter_b(scores, jet_any) -> np.ndarray:
    """Prefilter variant B: the whole-year detector score for JET entries, NaN for all others."""
    return np.where(np.asarray(jet_any) == 1, np.asarray(scores, dtype=float), np.nan)


def prefilter_a(detector: str, X, jet_any, params: dict, seeds=SEEDS) -> dict:
    """Prefilter variant A: the detector is fitted on the JET entries only and scores them.

    Returns {seed: scores} in the row order of X: the score for JET entries, NaN for all others.
    `params` is the model-only setting of the same detector and encoding (D21)."""
    jet = np.asarray(jet_any) == 1
    inside = det.scores_per_seed(detector, np.asarray(X)[jet], params, seeds)
    out = {}
    for seed, s in inside.items():
        full = np.full(jet.size, np.nan)
        full[jet] = s
        out[seed] = full
    return out


def same_start(order_a, order_b) -> dict:
    """Compare the start of two review orders over the length of the shorter one.

    same_set: the first n entries are the same entries (order inside may differ);
    same_positions: number of the first n positions holding the same entry."""
    a, b = np.asarray(order_a), np.asarray(order_b)
    n = min(a.size, b.size)
    return {"n": n, "same_set": bool(np.array_equal(np.sort(a[:n]), np.sort(b[:n]))),
            "same_positions": int((a[:n] == b[:n]).sum())}


ALPHAS_SELECT = (0.25, 0.5, 0.75)        # D7: alpha chosen on FY2023 among these
ALPHAS_SWEEP = (0.0, 0.25, 0.5, 0.75, 1.0)   # D7: sensitivity; 0 = model order, 1 = rule order


def rank01(scores) -> np.ndarray:
    """Detector score as a rank in (0, 1]: the highest score gets 1; tied scores share their mean rank."""
    return pd.Series(np.asarray(scores, dtype=float)).rank(method="average", pct=True).to_numpy()


def combined_score(scores, h, alpha: float) -> np.ndarray:
    """D7: s = alpha * h / 4 + (1 - alpha) * r for every entry of the year (no NaN, no filter)."""
    return alpha * np.asarray(h, dtype=float) / 4 + (1 - alpha) * rank01(scores)


def outside_hits(scores, labels, jet_any, k: int, seed: int) -> int:
    """Anomalies outside the JET union among the first k entries of the review order (RQ3)."""
    top = review_order(scores, seed)[:k]
    return int(((np.asarray(labels)[top] == 1) & (np.asarray(jet_any)[top] == 0)).sum())
