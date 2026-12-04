"""Unsupervised detectors (Isolation Forest, LOF, autoencoder) and a per-seed runner.

All detectors return a score where higher = more suspicious, so the output plugs
directly into src/metrics.py. Models are fitted on one fiscal year at a time,
without labels (D6); hyperparameters are chosen on FY1 = 2023 by mean AP (D15).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from . import metrics

# D15: small grids, chosen by mean AP on FY1 (2023) only; edge rule in edge_extension().
GRIDS = {
    "iforest": [
        {"n_estimators": 100, "max_samples": 256},
        {"n_estimators": 300, "max_samples": 256},
        {"n_estimators": 300, "max_samples": 2048},
    ],
    # k must be larger than the largest group of identical entries, otherwise the
    # k-distance is 0 and LOF is unstable (Campos et al. 2016). Main setting: largest
    # group = 36 in both years (notebook 02, section 8), so every k here is allowed;
    # run() stops before an LOF fit with a k that is too small for the loaded setting.
    "lof": [
        {"n_neighbors": 50},
        {"n_neighbors": 100},
        {"n_neighbors": 200},
    ],
    # D15: symmetric MLP input -> 64 -> b -> 64 -> input; only the bottleneck b is tuned.
    "ae": [
        {"bottleneck": 8},
        {"bottleneck": 16},
        {"bottleneck": 32},
    ],
}

# Autoencoder settings fixed in D15 (not tuned). Batch size and patience are not given in D15;
# they are fixed here before any AE result is seen.
AE_HIDDEN = 64        # width of the two outer hidden layers
AE_EPOCHS = 50        # maximum number of passes over the training part
AE_LR = 1e-3          # Adam learning rate
AE_HOLDOUT = 0.1      # share of the year's entries kept aside (unlabelled) for early stopping
AE_BATCH = 256        # entries per gradient step
AE_PATIENCE = 5       # stop after 5 epochs without a lower hold-out loss


def edge_extension(detector: str, best: dict, X=None) -> dict | None:
    """D15 edge rule: if the FY1-best setting lies on the edge of its grid, return one
    extra setting one step further out (to be evaluated on FY1 like the others), else None.

    LOF: one step below the smallest k (k - 10), only if it still exceeds the largest
    duplicate group of X. IF: twice the largest max_samples. AE: half the smallest bottleneck;
    no step upwards, because a bottleneck of 64 would be as wide as the hidden layers."""
    grid = GRIDS[detector]
    if detector == "lof":
        ks = [g["n_neighbors"] for g in grid]
        if best["n_neighbors"] == min(ks):
            k = best["n_neighbors"] - 10
            if X is not None and k <= max_duplicate_group(X):
                return None
            return {"n_neighbors": k}
        if best["n_neighbors"] == max(ks):
            return {"n_neighbors": 2 * best["n_neighbors"]}
    if detector == "iforest":
        if best["max_samples"] == max(g["max_samples"] for g in grid):
            return {"n_estimators": best["n_estimators"], "max_samples": 2 * best["max_samples"]}
    if detector == "ae":
        if best["bottleneck"] == min(g["bottleneck"] for g in grid):
            return {"bottleneck": best["bottleneck"] // 2}
    return None


def max_duplicate_group(X) -> int:
    """Size of the largest group of identical rows (dense array)."""
    _, counts = np.unique(np.asarray(X), axis=0, return_counts=True)
    return int(counts.max())


def iforest_scores(X, n_estimators: int, max_samples: int, seed: int) -> np.ndarray:
    """Isolation Forest: short average path = easy to isolate = suspicious."""
    model = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                            random_state=seed, n_jobs=-1)
    model.fit(X)
    return -model.score_samples(X)          # sklearn: lower = more abnormal -> flip sign


def lof_scores(X, n_neighbors: int) -> np.ndarray:
    """LOF: local density lower than that of the neighbours = suspicious (deterministic)."""
    model = LocalOutlierFactor(n_neighbors=n_neighbors, algorithm="brute", n_jobs=-1)
    model.fit(X)
    return -model.negative_outlier_factor_  # higher = more abnormal


def ae_scores(X, bottleneck: int, seed: int) -> np.ndarray:
    """Autoencoder (PyTorch): reconstruction error per entry = suspicious if high.

    The network learns to rebuild the year's entries through a narrow layer of `bottleneck`
    units; entries unlike most others are rebuilt badly. 10 % of the entries (no labels) are kept
    aside to stop training when their reconstruction error no longer falls; the weights of the
    best epoch are kept. The model is fitted on one fiscal year and scores all its entries (D6).
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)                          # same seed -> same initial weights
    rng = np.random.default_rng(seed)                # same seed -> same hold-out and batch order
    X = torch.from_numpy(np.asarray(X, dtype=np.float32))
    n, d = X.shape
    perm = rng.permutation(n)
    hold, train = perm[: int(AE_HOLDOUT * n)], perm[int(AE_HOLDOUT * n):]

    model = nn.Sequential(                           # input -> 64 -> b -> 64 -> input (D15)
        nn.Linear(d, AE_HIDDEN), nn.ReLU(),
        nn.Linear(AE_HIDDEN, bottleneck), nn.ReLU(),
        nn.Linear(bottleneck, AE_HIDDEN), nn.ReLU(),
        nn.Linear(AE_HIDDEN, d),                     # linear output: columns may be negative (D17)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=AE_LR)

    def loss_of(rows):                               # mean squared reconstruction error
        return ((model(X[rows]) - X[rows]) ** 2).mean()

    best_loss, best_weights, epochs_without_gain = float("inf"), None, 0
    for epoch in range(AE_EPOCHS):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), AE_BATCH):
            loss = loss_of(order[start:start + AE_BATCH])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            hold_loss = loss_of(hold).item()
        if hold_loss < best_loss:
            best_loss, epochs_without_gain = hold_loss, 0
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= AE_PATIENCE:
                break
    model.load_state_dict(best_weights)
    with torch.no_grad():
        return ((model(X) - X) ** 2).mean(dim=1).numpy()


def scores_per_seed(detector: str, X, params: dict, seeds=metrics.SEEDS) -> dict:
    """Scores of every seed: {seed: scores}. IF and AE are refitted per seed; LOF is deterministic,
    so it is fitted once and the same scores are used for every seed (only the tie order changes)."""
    if detector == "lof":
        if params["n_neighbors"] <= max_duplicate_group(X):
            raise ValueError("n_neighbors must exceed the largest group of identical rows (LOF instability)")
        s = lof_scores(X, **params)
        return {seed: s for seed in seeds}
    if detector == "iforest":
        return {seed: iforest_scores(X, seed=seed, **params) for seed in seeds}
    if detector == "ae":
        return {seed: ae_scores(X, seed=seed, **params) for seed in seeds}
    raise ValueError(f"unknown detector {detector}")


def run(detector: str, X, labels, params: dict, seeds=metrics.SEEDS,
        budget_map: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Fit + score + evaluate for every seed. Returns (per-seed metrics, info with the scores of the
    first seed). Isolation Forest and the autoencoder are refitted per seed; LOF once (see scores_per_seed)."""
    t0 = time.perf_counter()
    scores = scores_per_seed(detector, X, params, seeds)
    frames = [metrics.evaluate(scores[seed], labels, seeds=(seed,), budget_map=budget_map) for seed in seeds]
    first_scores = scores[seeds[0]]
    per_seed = pd.concat(frames, ignore_index=True)
    info = {"detector": detector, "params": params, "seconds": round(time.perf_counter() - t0, 1)}
    return per_seed, {"scores": first_scores, **info}


def params_label(params: dict) -> str:
    """Short text for the result tables, e.g. 'n_estimators=300;max_samples=256'."""
    return ";".join(f"{k}={v}" for k, v in params.items())


def save_scores(path, scores: dict, posting_ids: dict, settings: dict) -> None:
    """Store detector scores for later notebooks (notebook 05 -> 06, 07).

    scores: {(fy, encoding, detector): {seed: scores}}, rows in the order of posting_ids[fy];
    settings: {(encoding, detector): params}, written next to the scores as JSON."""
    path = Path(path)
    arrays = {f"{fy}|{enc}|{d}|{seed}": np.asarray(s, dtype=float)
              for (fy, enc, d), per_seed in scores.items() for seed, s in per_seed.items()}
    arrays.update({f"posting_id|{fy}": np.asarray(ids).astype(str) for fy, ids in posting_ids.items()})
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps({f"{e}|{d}": p for (e, d), p in settings.items()}, indent=2))


def load_scores(path, meta: pd.DataFrame) -> tuple[dict, dict]:
    """Read save_scores output; stop if the row order differs from meta.parquet (D18).

    Returns ({(fy, encoding, detector): {seed: scores}}, {(encoding, detector): params})."""
    path = Path(path)
    z = np.load(path)
    for key in z.files:
        if key.startswith("posting_id|"):
            fy = int(key.split("|")[1])
            expected = meta.loc[meta["fy"] == fy, "posting_id"].astype(str).to_numpy()
            if not np.array_equal(z[key], expected):
                raise ValueError(f"row order of FY{fy} differs from meta.parquet: rerun notebook 05")
    scores = {}
    for key in z.files:
        if not key.startswith("posting_id|"):
            fy, enc, d, seed = key.split("|")
            scores.setdefault((int(fy), enc, d), {})[int(seed)] = z[key]
    settings = {tuple(k.split("|")): p for k, p in json.loads(path.with_suffix(".json").read_text()).items()}
    return scores, settings
