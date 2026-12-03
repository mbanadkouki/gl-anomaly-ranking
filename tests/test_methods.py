"""Tests for H1 / H2 (src/methods.py) and the detector helpers added in notebook 05.

Run from the project root:  python -m pytest tests -q
The autoencoder test needs PyTorch and is skipped where it is not installed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import detectors as det, methods  # noqa: E402


def test_h1_keeps_jet_entries_inside_the_ml_top_n():
    # entry:      0    1    2    3    4    5
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    jet_any = [0, 1, 1, 0, 1, 1]
    s = methods.h1_scores(scores, jet_any, seed=0, n_flag=3)    # ML top 3 = entries 0, 1, 2
    on_list = ~np.isnan(s)
    assert on_list.tolist() == [False, True, True, False, False, False]
    assert s[1] == 0.8 and s[2] == 0.7                          # ranked by the detector score


def test_h1_cuts_ties_at_the_threshold_with_the_seed():
    scores = [1.0, 0.5, 0.5, 0.5]                               # three entries tied at the cut
    jet_any = [1, 1, 1, 1]
    for seed in range(5):
        s = methods.h1_scores(scores, jet_any, seed=seed, n_flag=2)
        assert (~np.isnan(s)).sum() == 2                        # exactly n_flag entries, never more
        assert not np.isnan(s[0])


def test_h2_appends_the_four_flags():
    X = np.zeros((2, 3), dtype=np.float32)
    meta = pd.DataFrame({"J1": [1, 0], "J2": [0, 0], "J3": [0, 1], "J4": [1, 1]})
    X2 = methods.h2_matrix(X, meta)
    assert X2.shape == (2, 7)
    assert X2[:, 3:].tolist() == [[1, 0, 0, 1], [0, 0, 1, 1]]


def test_ae_edge_rule_only_steps_down():
    assert det.edge_extension("ae", {"bottleneck": 8}) == {"bottleneck": 4}
    assert det.edge_extension("ae", {"bottleneck": 32}) is None
    assert det.edge_extension("ae", {"bottleneck": 16}) is None


def test_ae_is_reproducible_and_scores_odd_rows_higher():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = np.repeat(np.eye(4, dtype=np.float32), 250, axis=0)    # 4 frequent patterns
    X[:5] = rng.uniform(0, 1, size=(5, 4))                      # 5 odd rows
    a = det.ae_scores(X, bottleneck=3, seed=0)
    b = det.ae_scores(X, bottleneck=3, seed=0)
    assert a.shape == (len(X),)
    assert np.allclose(a, b)                                    # same seed -> same scores
    assert np.median(a[:5]) > np.median(a[5:])                  # odd rows are rebuilt worse
