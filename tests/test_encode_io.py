"""Tests for src/encode.py and the helpers of notebook 02: entry amount, the guards that stop on
mismatched inputs, save / load with the row-order check, the Wilson interval, and the structure
of the one-hot matrix (moved here from notebook 02, section 8, on 2 Dec 2026: these checks test
the code, not the data, so they run on a small hand-made ledger).

Run from the project root:  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src import encode as fe
from src.figures import wilson_interval
from src.load import entry_amount


def _lines():
    # e1: payroll-like entry with two debits and two credits (max line != entry amount)
    return pd.DataFrame({
        "posting_id": ["e1"] * 4 + ["e2"] * 2,
        "cd_flag": ["D", "D", "C", "C", "D", "C"],
        "amount": [60.0, 40.0, 70.0, 30.0, 5.0, 5.0],
    })


def test_entry_amount_is_sum_of_debits():
    s = entry_amount(_lines())
    assert s["e1"] == 100.0          # not the largest line (70)
    assert s["e2"] == 5.0


def test_entry_table_stops_on_mixed_entry_fields():
    n = 4
    lines = pd.DataFrame({
        "posting_id": ["a", "a", "b", "b"],
        "document_date": pd.to_datetime(["2023-01-02"] * n),
        "entered_date": pd.to_datetime(["2023-01-03 09:00"] * n),
        "user": ["Alice"] * n,
        "tax_rate": [0.19, 0.07, 0.19, 0.19],      # two rates in entry a
        "promptly": [1] * n, "weekend": [0] * n, "nwh": [0] * n,
    })
    meta = pd.DataFrame({"posting_id": ["a", "b"], "fy": [2023, 2023], "n_lines": [2, 2]})
    with pytest.raises(ValueError, match="tax_rate"):
        fe.entry_table(lines, meta)


def test_save_load_checks_row_order(tmp_path):
    X = sparse.csr_matrix(np.eye(3, dtype=np.float32))
    info = [{"name": f"c{i}", "group": "lines", "slot": None} for i in range(3)]
    xp, jp = tmp_path / "X.npz", tmp_path / "X.json"
    fe.save_encoding(X, info, {}, xp, jp, posting_ids=["a", "b", "c"])
    X2, info2, _ = fe.load_encoding(xp, jp, meta=pd.DataFrame({"posting_id": ["a", "b", "c"]}))
    assert (X2 != X).nnz == 0 and info2 == info
    with pytest.raises(ValueError, match="differ from meta"):
        fe.load_encoding(xp, jp, meta=pd.DataFrame({"posting_id": ["b", "a", "c"]}))


def test_wilson_interval_contains_rate_and_handles_zero():
    lo, hi = wilson_interval([0, 5, 50], [25, 100, 100])
    p = np.array([0, 0.05, 0.5])
    assert (lo <= p).all() and (p <= hi).all() and lo[0] == 0 and hi[0] > 0


# ---------------------------------------------------------------- structure of the one-hot matrix
def _ledger():
    """Five entries over two fiscal years with 2, 3 and 4 lines. The CSV order of e2 is credit
    first, so the D9 sort is exercised; meta lists the entries in another order than the CSV."""
    rows = [
        # posting_id, entered, account, side, amount, user
        ("e1", "2023-03-01 09:00", 3400, "D", 100.0, "Alice"), ("e1", "2023-03-01 09:00", 1600, "C", 100.0, "Alice"),
        ("e2", "2023-06-03 19:30", 1600, "C", 238.0, "Bob"), ("e2", "2023-06-03 19:30", 3400, "D", 200.0, "Bob"),
        ("e2", "2023-06-03 19:30", 1576, "D", 38.0, "Bob"),
        ("e3", "2024-02-05 10:00", 1600, "D", 50.0, "Alice"), ("e3", "2024-02-05 10:00", 1100, "C", 50.0, "Alice"),
        ("e4", "2024-07-07 07:15", 3400, "D", 900.0, "Max"), ("e4", "2024-07-07 07:15", 1576, "D", 171.0, "Max"),
        ("e4", "2024-07-07 07:15", 2020, "D", 29.0, "Max"), ("e4", "2024-07-07 07:15", 1600, "C", 1100.0, "Max"),
        ("e5", "2023-11-20 12:00", 1600, "D", 70.0, "Bob"), ("e5", "2023-11-20 12:00", 1100, "C", 70.0, "Bob"),
    ]
    lines = pd.DataFrame(rows, columns=["posting_id", "entered_date", "gl_account", "cd_flag", "amount", "user"])
    lines["entered_date"] = pd.to_datetime(lines["entered_date"])
    lines["document_date"] = lines["entered_date"].dt.normalize() - pd.to_timedelta(
        lines["posting_id"].map({"e1": 0, "e2": 3, "e3": 12, "e4": 40, "e5": 1}), unit="D")
    lines["fy"] = lines["entered_date"].dt.year
    lines["tax_rate"] = 0.19
    lines["promptly"] = 1
    lines["weekend"] = np.select([lines["entered_date"].dt.day_of_week == 5, lines["entered_date"].dt.day_of_week == 6], [1, 2], 0)
    lines["nwh"] = ((lines["entered_date"].dt.hour < 8) | (lines["entered_date"].dt.hour >= 18)).astype(int)
    order = ["e3", "e1", "e5", "e4", "e2"]                       # meta order != CSV order
    meta = pd.DataFrame({"posting_id": order,
                         "fy": [lines.loc[lines.posting_id == p, "fy"].iloc[0] for p in order],
                         "n_lines": [int((lines.posting_id == p).sum()) for p in order]})
    return lines, meta


def test_onehot_structure():
    lines, meta = _ledger()
    X, info, _, _, _ = fe.build_onehot(lines, meta)
    names = [f["name"] for f in info]
    col = {n: i for i, n in enumerate(names)}
    dense = X.toarray()
    assert np.isfinite(dense).all()
    for s in range(1, fe.MAX_LINES + 1):
        acct = [i for i, n in enumerate(names) if n.startswith(f"s{s}_acct_")]
        side = [i for i, n in enumerate(names) if n.startswith(f"s{s}_cd_")]
        assert (dense[:, acct].sum(axis=1) == 1).all()            # one account category per slot
        assert (dense[:, side].sum(axis=1) == 1).all()            # one side category per slot
        filled = dense[:, col[f"s{s}_acct_PAD"]] == 0
        assert (filled == (meta["n_lines"].to_numpy() >= s)).all()  # padding matches the number of lines
        amt = dense[filled, col[f"s{s}_amount"]]
        assert (amt >= 0).all() and (amt <= 1 + 1e-6).all()        # scaled per year into [0, 1]
    for prefix in ["user_", "weekend_"]:
        idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
        assert (dense[:, idx].sum(axis=1) == 1).all()             # one user / weekend category per entry
    assert (dense[:, col["lag_days"]] >= 0).all() and (dense[:, col["lag_days"]] <= 1 + 1e-6).all()
    assert X.shape[1] == len(info) == 4 * (len(set(lines["gl_account"])) + 1 + 3 + 1) + len(set(lines["user"])) + 3 + 1 + 1


def test_scaler_is_log1p_then_minmax():
    x = np.array([0.0, 1.0, 9.0, 99.0])
    sc = fe.Scaler().fit(x)
    z = np.log1p(x)
    assert np.allclose(sc.transform(x), (z - z.min()) / (z.max() - z.min()))
    assert sc.transform(x).min() == 0 and np.isclose(sc.transform(x).max(), 1)


def test_onehot_rows_follow_meta_and_d9_order():
    lines, meta = _ledger()
    X, info, _, _, _ = fe.build_onehot(lines, meta)
    col = {f["name"]: i for i, f in enumerate(info)}
    dense = X.toarray()
    row = {p: i for i, p in enumerate(meta["posting_id"])}
    assert dense[row["e4"], col["s4_acct_PAD"]] == 0              # the only 4-line entry fills slot 4
    assert (np.delete(dense[:, col["s4_acct_PAD"]], row["e4"]) == 1).all()
    assert dense[row["e2"], col["s1_cd_D"]] == 1                  # stored credit first, D9 puts a debit first
    assert dense[row["e2"], col["s1_acct_1576"]] == 1             # debits sorted by account number
    assert dense[row["e4"], col["user_Max"]] == 1


def test_build_onehot_stops_on_different_entries():
    lines, meta = _ledger()
    with pytest.raises(ValueError, match="rerun notebook 01"):
        fe.build_onehot(lines, meta[meta["posting_id"] != "e5"])
