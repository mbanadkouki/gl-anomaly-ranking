"""Hybrid baselines of Gronewald et al. (2024): H1 and H2 (notebook 05).

H1 (D3): an entry is flagged by the detector if it is among the 2,000 highest scores of the
    year (= the largest review budget of D14, fixed in advance, no labels). The H1 list keeps the
    entries flagged by a JET AND by the detector, ranked by the detector score; all other entries
    are not on the list (score NaN, never reviewed - see src/metrics.py).
H2: the four JET flags J1-J4 are added to the encoding as 0/1 columns and the detector ranks the
    whole ledger. The flags come from the dataset rule attributes (D8), as everywhere else.
    Note: with D4 the models already see lag_days, weekend and nwh, so J3 and J4 repeat part of
    that information; H2 is kept as defined by Gronewald et al. (2024) to stay comparable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import review_order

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
