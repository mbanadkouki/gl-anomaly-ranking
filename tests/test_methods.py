"""Tests for H1 / H2 and the prefilter (src/methods.py) and the detector helpers of notebooks 05 and 06.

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


def test_prefilter_b_keeps_only_jet_entries():
    s = methods.prefilter_b([0.9, 0.8, 0.7, 0.6], [0, 1, 1, 0])
    assert np.isnan(s[0]) and np.isnan(s[3])
    assert s[1] == 0.8 and s[2] == 0.7


def test_prefilter_b_starts_with_the_h1_list():
    # H1 = JET entries inside the ML top 3 = entries 1, 2; prefilter B ranks all JET entries
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    jet_any = [0, 1, 1, 0, 1, 1]
    from src.metrics import review_order
    h1 = review_order(methods.h1_scores(scores, jet_any, seed=0, n_flag=3), 0)
    b = review_order(methods.prefilter_b(scores, jet_any), 0)
    r = methods.same_start(h1, b)
    assert r == {"n": 2, "same_set": True, "same_positions": 2}
    assert b.tolist() == [1, 2, 4, 5]                            # B goes on after the H1 list ends


def test_prefilter_a_fits_on_jet_entries_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    jet_any = np.zeros(200, dtype=int)
    jet_any[:120] = 1
    X[150] = 50.0                                               # extreme, but outside the JET list
    out = methods.prefilter_a("lof", X, jet_any, {"n_neighbors": 20}, seeds=(0, 1))
    for s in out.values():
        assert np.isnan(s[120:]).all() and not np.isnan(s[:120]).any()
    # the scores inside equal a detector fitted on the 120 JET rows alone
    alone = det.lof_scores(X[:120], n_neighbors=20)
    assert np.allclose(out[0][:120], alone)


def test_scores_round_trip_and_row_order_check(tmp_path):
    meta = pd.DataFrame({"posting_id": ["p1", "p2", "p3"], "fy": [2023, 2023, 2024]})
    scores = {(2023, "onehot", "lof"): {0: np.array([0.1, 0.2]), 1: np.array([0.1, 0.2])},
              (2024, "onehot", "lof"): {0: np.array([0.3]), 1: np.array([0.3])}}
    ids = {fy: meta.loc[meta["fy"] == fy, "posting_id"].to_numpy() for fy in (2023, 2024)}
    path = tmp_path / "scores.npz"
    det.save_scores(path, scores, ids, {("onehot", "lof"): {"n_neighbors": 40}})
    back, settings = det.load_scores(path, meta)
    assert np.array_equal(back[(2023, "onehot", "lof")][1], [0.1, 0.2])
    assert settings[("onehot", "lof")] == {"n_neighbors": 40}
    with pytest.raises(ValueError):
        det.load_scores(path, meta.iloc[[1, 0, 2]])                # rows in another order


def test_rank01_and_ties():
    r = methods.rank01([0.1, 0.9, 0.5, 0.5])
    assert r[1] == 1.0 and r[0] == 0.25 and r[2] == r[3] == 0.625


def test_combined_score_ends_and_the_d7_example():
    scores = [0.3, 0.9, 0.1, 0.5]
    h = [0, 0, 2, 1]
    from src.metrics import review_order
    # alpha = 0: the model order; alpha = 1: the rule order (h), ties broken by the seed
    assert review_order(methods.combined_score(scores, h, 0.0), 0).tolist() == [1, 3, 0, 2]
    assert review_order(methods.combined_score(scores, h, 1.0), 0)[:2].tolist() == [2, 3]
    # D7 example (alpha = 0.5): h = 0 with r = 1 equals h = 1 with r = 0.75
    assert np.isclose(0.5 * 0 / 4 + 0.5 * 1.0, 0.5 * 1 / 4 + 0.5 * 0.75)
    s = methods.combined_score(scores, h, 0.5)
    assert not np.isnan(s).any() and s.shape == (4,)


def test_outside_hits_counts_anomalies_outside_the_jets():
    scores = [0.9, 0.8, 0.7, 0.6]
    labels = [1, 1, 0, 1]
    jet_any = [0, 1, 0, 0]
    assert methods.outside_hits(scores, labels, jet_any, k=2, seed=0) == 1
    assert methods.outside_hits(scores, labels, jet_any, k=4, seed=0) == 2
