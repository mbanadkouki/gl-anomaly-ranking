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
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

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
