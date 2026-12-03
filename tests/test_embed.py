"""Tests for the sentence construction in src/embed.py (no model needed).

Run from the project root:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import embed  # noqa: E402

# entry a_1 as written in the CSV (3400 before 1576) and a second entry e_2
LINES = pd.DataFrame({
    "posting_id": ["a_1", "a_1", "a_1", "e_2", "e_2"],
    "gl_account": [3400, 1576, 1600, 1600, 1100],
    "gl_account_name": ["Cost of merchandise, 19% input tax", "Deductible input tax, 19%", "Trade payables",
                        "Trade payables", "Bank (Postbank)"],
    "amount": [112.42, 21.36, 133.78, 50.0, 50.0],
    "cd_flag": ["D", "D", "C", "D", "C"],
})
META = pd.DataFrame({"posting_id": ["e_2", "a_1"]})        # meta order differs from CSV order


def test_sentence_uses_d9_order_names_and_semicolons():
    s = embed.build_sentences(LINES, META)
    assert s.iloc[1] == ("Debit Deductible input tax, 19%; Debit Cost of merchandise, 19% input tax; "
                         "Credit Trade payables.")
    assert s.iloc[0] == "Debit Trade payables; Credit Bank (Postbank)."


def test_build_sentences_stops_on_different_entries():
    with pytest.raises(ValueError, match="rerun notebook 01"):
        embed.build_sentences(LINES, pd.DataFrame({"posting_id": ["e_2", "a_1", "x_9"]}))


def test_unique_index_maps_every_entry_back():
    s = pd.Series(["x", "y", "x", "x"])
    texts, idx = embed.unique_index(s)
    assert texts == ["x", "y"]                              # most frequent first
    assert [texts[i] for i in idx] == s.tolist()


def test_non_account_columns_drop_only_slot_account_and_side():
    info = [{"name": "s1_acct_1600", "group": "lines", "slot": 1},
            {"name": "s1_cd_D", "group": "lines", "slot": 1},
            {"name": "s1_amount", "group": "lines", "slot": 1},
            {"name": "user_Max", "group": "lines", "slot": None},
            {"name": "nwh_dist", "group": "nwh_dist", "slot": None}]
    groups = {"lines": True, "nwh_dist": False}
    assert embed.non_account_columns(info, groups) == [2, 3]


# ---------------------------------------------------------------- D17 (notebook 05)
def _toy_embedding(n_entries=600, n_sentences=5, dim=384, seed=0):
    """n_sentences distinct unit vectors, repeated over n_entries entries (like the 29 sentences)."""
    rng = np.random.default_rng(seed)
    unique = rng.normal(size=(n_sentences, dim)) + 3.0            # similar vectors, like real sentences
    unique /= np.linalg.norm(unique, axis=1, keepdims=True)
    index = rng.integers(0, n_sentences, size=n_entries)
    return unique[index].astype(np.float32), index


def test_pca_keeps_at_most_distinct_minus_one_components_and_all_distances():
    E, _ = _toy_embedding()
    Z = embed.pca_rotate(E)
    assert Z.shape[1] == 4                                       # 5 distinct sentences -> 4 dimensions
    assert np.allclose(pdist(Z), pdist(E), atol=1e-4)            # rotation: no distance changes


def test_scale_factor_matches_the_onehot_median():
    E, index = _toy_embedding()
    onehot = np.eye(5, dtype=np.float32)[index] * 3.0            # stand-in for the account block
    rest = np.zeros((len(E), 2), dtype=np.float32)
    X, info = embed.embedding_encoding(E, onehot, rest)
    assert X.shape == (len(E), info["n_components"] + 2)
    scaled = X[:, :info["n_components"]]
    assert np.isclose(embed.median_distance(scaled), embed.median_distance(onehot), rtol=1e-4)
    X2, info2 = embed.embedding_encoding(E, onehot, rest, factor=2.0)   # sensitivity: twice as far
    assert np.isclose(info2["c"], info["c"])
    assert np.allclose(X2[:, :info["n_components"]], 2 * scaled, atol=1e-5)


def test_account_columns_are_the_complement_of_the_non_account_columns():
    info = [{"name": "s1_acct_1600", "group": "lines", "slot": 1},
            {"name": "s1_cd_D", "group": "lines", "slot": 1},
            {"name": "s1_amount", "group": "lines", "slot": 1},
            {"name": "nwh_dist", "group": "nwh_dist", "slot": None}]
    groups = {"lines": True, "nwh_dist": False}
    assert embed.account_columns(info, groups) == [0, 1]


def test_pca_check_reports_no_loss():
    E, _ = _toy_embedding()
    r = embed.pca_check(E)
    assert r["distinct sentences"] == 5
    assert r["rank (centred)"] == r["components kept"] == 4      # n distinct -> n - 1 dimensions, all kept
    assert np.isclose(r["variance kept"], 1.0)
    assert r["largest dropped variance"] < 1e-10
    assert r["max reconstruction error"] < 1e-5                  # float32 output of pca_rotate
    assert r["max distance change"] < 1e-5
