"""Sentence construction and sentence embeddings for journal entries (notebook 04_encoding_embeddings).

Decision D16 (Decisions sheet of Thesis_Execution_Plan.xlsx):
  - The embedding replaces only the "account + debit/credit per line" block of the one-hot
    encoding; all other one-hot columns stay identical and are appended in notebook 05 (D17).
  - Sentence: the list structure of Bakumenko et al. (2025) with three changes, each for a
    reason: account NAME instead of code (a name carries meaning, a code does not), the words
    Debit / Credit without a repeated field prefix (identical tokens make all sentences alike),
    and "; " as separator (account names contain commas).
  - Lines in the D9 order (src/encode.sort_lines), so both encodings see the same order.

The whole ledger has only 29 distinct sentences, so only the unique sentences are embedded
and stored, plus an index that maps every entry (meta.parquet order) to its sentence.

Decision D17 (notebook 05): before the embedding is put next to the other columns, it is
  1. rotated by a PCA onto all components with non-zero variance (at most 28, because there
     are only 29 distinct sentences): no information is lost and distances do not change, but
     Isolation Forest sees at most 28 instead of 384 embedding columns;
  2. multiplied by a factor c, so that its median distance between entries equals that of the
     one-hot account + side block: LOF and the autoencoder then weigh the account information
     as much in both encodings.
Both steps are fitted per fiscal year, on the same entries as the detector (like the scalers, D10),
and use no labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA

from .encode import check_same_entries, sort_lines

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SIDE_WORD = {"D": "Debit", "C": "Credit"}


def build_sentences(lines: pd.DataFrame, meta: pd.DataFrame) -> pd.Series:
    """One sentence per entry, in meta.parquet row order (stops if lines and meta hold
    different entries, so that no entry gets an empty sentence)."""
    check_same_entries(lines, meta)
    sl = sort_lines(lines)                                  # D9 order
    parts = sl["cd_flag"].map(SIDE_WORD) + " " + sl["gl_account_name"]     # "Debit Trade payables"
    s = parts.groupby(sl["posting_id"], sort=False).agg("; ".join) + "."
    return s.reindex(meta["posting_id"].to_numpy()).rename("sentence")


def unique_index(sentences: pd.Series) -> tuple[list[str], np.ndarray]:
    """Unique sentences (most frequent first) and, per entry, the position of its sentence."""
    counts = sentences.value_counts()
    texts = counts.index.tolist()
    pos = {t: i for i, t in enumerate(texts)}
    index = sentences.map(pos).to_numpy().astype(np.int32)
    return texts, index


def encode(texts: list[str], model_name: str = MODEL_NAME) -> np.ndarray:
    """L2-normalised sentence embeddings (needs sentence-transformers, laptop / Colab)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def save(out_dir: Path | str, texts: list[str], index: np.ndarray, emb: np.ndarray, info: dict) -> dict:
    """emb.npy (unique x dim), emb_index.npy (one int per entry), emb.json (sentences, counts, info)."""
    out_dir = Path(out_dir)
    np.save(out_dir / "emb.npy", emb)
    np.save(out_dir / "emb_index.npy", index)
    counts = np.bincount(index, minlength=len(texts)).tolist()
    meta = {"texts": texts, "entries_per_text": counts, **info}
    with open(out_dir / "emb.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    return meta


def load(out_dir: Path | str, expand: bool = True):
    """Returns (matrix, info). expand=True -> one row per entry (meta order); False -> unique rows."""
    out_dir = Path(out_dir)
    emb = np.load(out_dir / "emb.npy")
    index = np.load(out_dir / "emb_index.npy")
    with open(out_dir / "emb.json", encoding="utf-8") as f:
        info = json.load(f)
    info["index"] = index
    return (emb[index] if expand else emb), info


def non_account_columns(feature_info: list[dict], groups: dict) -> list[int]:
    """Columns of the one-hot encoding that stay next to the embedding (D16):
    every column of the active groups except the per-slot account and side one-hots."""
    keep = []
    for i, f in enumerate(feature_info):
        if not groups.get(f["group"], False):
            continue
        is_slot_cat = f["slot"] is not None and ("_acct_" in f["name"] or "_cd_" in f["name"])
        if not is_slot_cat:
            keep.append(i)
    return keep


def account_columns(feature_info: list[dict], groups: dict) -> list[int]:
    """The per-slot account and side one-hot columns: the block the embedding replaces (D16)."""
    keep = set(non_account_columns(feature_info, groups))
    return [i for i, f in enumerate(feature_info) if groups.get(f["group"], False) and i not in keep]


# ---------------------------------------------------------------- D17: PCA + scale factor
SAMPLE_SIZE = 3000   # entries used for the median distance (all pairs: ~4.5 million distances)


def _fit_pca(E_year: np.ndarray):
    """The PCA of D17 step 1 and the mask of the components it keeps (shared by pca_rotate and pca_check)."""
    E_year = np.asarray(E_year, dtype=np.float64)    # float64: float32 rounding noise would look like extra components
    pca = PCA().fit(E_year)                                              # fitted on all entries of the year
    keep = pca.explained_variance_ > 1e-8 * pca.explained_variance_[0]   # drop only numerical zeros
    return pca, keep, E_year


def pca_rotate(E_year: np.ndarray) -> np.ndarray:
    """D17 step 1: PCA of the embedding block of one fiscal year, keeping every component with
    non-zero variance. With 29 distinct sentences this is a rotation: distances do not change."""
    pca, keep, E_year = _fit_pca(E_year)
    # transform each distinct sentence once and copy it to its entries: entries with the same
    # sentence then get exactly the same values (a matrix product over all rows can differ in the
    # last digits between identical rows, which would hide identical vectors from the LOF check)
    unique, inverse = np.unique(E_year, axis=0, return_inverse=True)
    return pca.transform(unique)[:, keep].astype(np.float32)[inverse.ravel()]


def pca_check(E_year: np.ndarray) -> dict:
    """Measures that D17 step 1 loses nothing, on the distinct sentences of one fiscal year
    (the PCA is linear, so the distinct rows decide every value). No labels are used.

    - rank (centred): dimensions the sentences really span; the PCA should keep exactly this many
    - variance kept: share of the total variance in the kept components (1.0 = nothing dropped)
    - largest dropped variance: share of the largest dropped component (numerical zero expected)
    - max reconstruction error: largest |x - inverse PCA(PCA(x))| over all 384 values of all sentences
    - max distance change: largest change of a pairwise distance between the input and the output
      of pca_rotate (the float32 matrix the detectors get), over all pairs of distinct sentences
    """
    pca, keep, E64 = _fit_pca(E_year)
    unique, first = np.unique(E64, axis=0, return_index=True)
    Z = pca_rotate(E_year)[first].astype(np.float64)                     # what the detectors see
    recon = Z @ pca.components_[keep] + pca.mean_
    ratio = pca.explained_variance_ratio_
    return {
        "distinct sentences": len(unique),
        "rank (centred)": int(np.linalg.matrix_rank(unique - unique.mean(axis=0), tol=1e-6)),
        "components kept": int(keep.sum()),
        "variance kept": float(ratio[keep].sum()),
        "largest dropped variance": float(ratio[~keep].max()) if (~keep).any() else 0.0,
        "max reconstruction error": float(np.abs(recon - unique).max()),
        "max distance change": float(np.abs(pdist(unique) - pdist(Z)).max()),
        "max distance (for scale)": float(pdist(unique).max()),
    }


def median_distance(B, seed: int = 0) -> float:
    """Median Euclidean distance between the entries of a block, on a fixed random sample.
    The same seed picks the same entries for every block of the same year."""
    idx = np.random.default_rng(seed).choice(B.shape[0], size=min(SAMPLE_SIZE, B.shape[0]), replace=False)
    sample = B[idx].toarray() if hasattr(B, "toarray") else np.asarray(B)[idx]
    return float(np.median(pdist(sample)))


def embedding_encoding(E_year, X_account_year, X_rest_year, factor: float = 1.0):
    """D17: embedding block of one fiscal year (PCA + scale) next to the non-account columns.

    E_year: embedding per entry (n x 384); X_account_year: one-hot account + side block (n x 116),
    used only to measure its median distance; X_rest_year: the other columns (n x 15).
    factor: 1 in the main setting; 0.5 and 2 only for the sensitivity table.
    Returns (X, info) with the number of components, both medians and c."""
    Z = pca_rotate(E_year)
    d_onehot = median_distance(X_account_year)
    d_emb = median_distance(Z)
    if d_emb == 0:
        raise ValueError("median distance of the embedding block is 0: more than half of the sampled pairs share one sentence")
    c = d_onehot / d_emb
    rest = X_rest_year.toarray() if hasattr(X_rest_year, "toarray") else np.asarray(X_rest_year)
    X = np.hstack([factor * c * Z, rest]).astype(np.float32)
    info = {"n_components": Z.shape[1], "median_onehot_block": d_onehot, "median_embedding_block": d_emb,
            "c": c, "factor": factor}
    return X, info
