# gl-anomaly-ranking

**Reducing false positives in journal entry testing: hybrid rule-based + unsupervised ranking of general-ledger anomalies under review budgets.**

Master's thesis, M.Sc. Big Data and AI, SRH University Berlin. Mohsen Banadkouki (expected March 2027).

> ⚠️ Work in progress. Code, structure and results will change until the thesis is submitted.

---

## Motivation

Auditors use rule-based **journal entry tests (JETs)** to select suspicious bookings from the general ledger, for example entries with very high amounts, large cash credits, late recording or postings on weekends and outside working hours. These rules are easy to explain, but they flag far more entries than an auditor can review. On the dataset used here, the union of four JETs selects about 24% of all journal entries, and only about 3% of those are actual anomalies.

An auditor can review only a fixed number of entries (the **review budget**). This project ranks entries by combining the JET rules with unsupervised anomaly detection models, so that more true anomalies, and fewer false positives, fall inside the budget.

## Research questions

- **RQ1:** To what extent does ranking JET alerts with an unsupervised anomaly score reduce false positives within fixed review budgets, without a substantial loss of recall, compared with JETs alone, machine learning alone, and the hybrid approaches H1 and H2?
- **RQ2:** Does encoding journal entries with pre-trained sentence embeddings improve this ranking, compared with the one-hot encoding used in earlier work?
- **RQ3:** Which anomaly types does the JET prefilter approach lose within each review budget, and how large is this loss for anomalies inside and outside the JET population?

## Approach

1. **JETs:** J1 top amounts, J2 high cash credits, J3 late recording, J4 weekend or outside working hours.
2. **Encodings:** one-hot + padding of posting lines plus time features; sentence embeddings (`all-MiniLM-L6-v2`).
3. **Detectors:** Isolation Forest, Local Outlier Factor, Autoencoder.
4. **Methods:** baselines JET-only, model-only, H1 and H2 (Gronewald et al., 2024); proposed JET prefilter + model and combined rule/model score.
5. **Evaluation:** budget-based metrics (recall and precision at k reviewed entries), per anomaly type, with statistical tests.

## Data

Put `journal_entries_4203.csv` in `data/raw/`. It is not committed.

> Gronewald, Stephan et al. (2026). Zenodo. doi: [10.5281/zenodo.22014653](https://doi.org/10.5281/zenodo.22014653). License: CC BY 4.0.

The dataset is synthetic and public. No company or confidential data is used in this repository.

## Layout

```
gl-anomaly-ranking/
├── data/
│   ├── raw/          # original CSV (not committed, never modified)
│   └── derived/      # generated features, keyed by posting_id (not committed)
├── notebooks/        # one notebook per process step (01_jets_meta, 02_encoding_onehot, ...)
├── src/              # reusable modules (no week prefix)
├── configs/          # run configurations (planned)
├── results/          # one result file per notebook (overwritten on each run), figures
├── docs/
│   └── publications/ # thesis and related papers, once approved by SRH
├── requirements.txt
└── README.md
```

**Current modules**
- `src/load.py`: load posting lines and build one row per journal entry (raw-derived fields only)
- `src/jets.py`: J1–J4 implemented from raw fields (validation against the dataset rule attributes, used in notebook 01)
- `src/encode.py`: one-hot + padding encoding; `build_onehot` builds the 131 columns of every experiment (log1p → min-max per fiscal year for amounts and lag); `save_encoding` / `load_encoding` with a row-order check against `meta.parquet`
- `src/metrics.py`: budget-based metrics (P@k, R@k, FP@k, AP; random tie-break over 5 seeds); `tag` adds the label columns (method, detector, …) of the result tables
- `src/detectors.py`: Isolation Forest and LOF (scikit-learn) and the autoencoder (PyTorch); score: higher = more suspicious; tuning grids and edge rule (D15), per-seed runner; `save_scores` / `load_scores` (scores of notebook 04 for notebooks 05 and 06, with a row-order check)
- `src/embed.py`: sentence construction (D16: account names, Debit / Credit, "; ") and MiniLM embeddings, stored as unique sentences + per-entry index; the embedding encoding of notebook 04 (D17: PCA onto the non-zero components + scale factor, per fiscal year)
- `src/methods.py`: the hybrid baselines H1 (JET flag AND detector top 2,000, D3) and H2 (JET flags as extra columns); the JET prefilter in both variants of D2 (B: whole-year scores inside the JET union; A: detector fitted on the JET union only, model-only settings, D21); the combined score s = α·h/4 + (1 − α)·r (D7)
- `tests/test_embed.py`: tests for the sentence construction, the index and D17 (PCA keeps distances, scale factor matches the medians)
- `tests/test_methods.py`: tests for H1, H2, the prefilter (variant B starts with the H1 list; variant A fits on the JET rows only), the combined score (rank, end points α = 0 / 1, D7 example), anomalies outside the JETs, the score file round trip, the autoencoder edge rule and the autoencoder (skipped without PyTorch)
- `tests/test_metrics.py`: hand-checkable tests for the metrics (toy ranking computed on paper)
- `notebooks/01_jets_meta.ipynb`: JET flags from the dataset rule attributes, validation against `src/jets.py`, `data/derived/meta.parquet` + `jet_validation.csv`
- `notebooks/02_encoding_onehot.ipynb`: one-hot + padding encoding → `data/derived/X_onehot.npz` + `onehot_features.json`
- `notebooks/03_encoding_embeddings.ipynb`: 29 distinct sentences → all-MiniLM-L6-v2 embeddings → `data/derived/emb.npy`, `emb_index.npy`, `emb.json` (needs sentence-transformers)
- `notebooks/04_baselines.ipynb`: all baselines on both encodings: embedding encoding (D17), random lower bounds, JET-only, model-only (Isolation Forest, LOF, autoencoder), H1, H2; tuned on FY2023, reported on FY2024; D17 scale sensitivity; budget figure; checks (`p_2`, anomalies outside the JET union) → `results/04_baselines.csv`; model-only scores of both years → `data/derived/scores_04.npz` + `.json` (needs PyTorch)
- `notebooks/05_proposed_prefilter.ipynb`: JET prefilter on FY2024, variant B (whole-year scores, check against H1) and variant A (detectors fitted on the JET union) → `results/05_proposed_prefilter.csv`; variant-A scores → `data/derived/scores_05.npz` (needs PyTorch)
- `notebooks/06_combined_score.ipynb`: combined rule and model score over the whole ledger; α chosen on FY2023 from {0.25, 0.5, 0.75}, reported on FY2024 with α = 0.5 alongside and the sweep 0 … 1; anomalies outside the JET list reached within k → `results/06_combined_score.csv`, `data/derived/scores_06.npz` (no PyTorch needed)

**Planned:** `src/stats.py`, `run.py`, `configs/`

## Rules

- **FY2023 = tuning year** (labels may be used for hyperparameters). **FY2024 = test year.** Fiscal year = year of `posting_date`.
- The JET populations used in the experiments come from the dataset rule attributes (`top_n`, `high_cash`, `promptly`, `weekend`, `nwh`), for comparability with Gronewald et al. (2026). The raw-field implementation in `src/jets.py` is used for validation only.
- `top_n`, `high_cash`, `label` and `marking` are **never model features**: `top_n` and `high_cash` define only the JET flags, and `label` and `marking` are used only for evaluation.
- Time features are derived from the raw timestamps: `weekend` and `nwh` (group `calendar_flags`) and a continuous `lag_days`; `promptly` is not a feature (D4). Every experiment uses the same 131 columns, which are all the columns of the encoding; the candidate fields that were switched off are only checked in notebook 02, and feature ablations are left to future work (D20).
- Design decisions (D1–D20) with options and rationale: Decisions sheet of `Thesis_Execution_Plan.xlsx` (thesis project).
- The raw CSV is never modified. Storage formats: Parquet for tables, `.npy` for dense arrays, `.npz` for sparse matrices and CSV for results (one file per notebook, overwritten on each run). No pickle.
- Run order: notebooks 01 → 08. Rerun notebook 01 whenever the raw CSV changes, and notebook 02 whenever `src/encode.py` changes. The reported results come from one final run of the final code.
- Checks: the notebooks show results (printed numbers and tables) and do not stop on them; notebook 01 ends with one table of key figures against the dataset paper, read it after every run. Where a mismatch would give wrong numbers without any error, a function in `src/` stops with a `ValueError` that says what to rerun: lines vs `meta.parquet` (`build_onehot`, `build_sentences`), a field that is not constant inside an entry (`entry_table`), matrix rows vs `meta.parquet` (`load_encoding`), LOF k too small for the loaded matrix (`detectors.run`). Checks of the code itself (e.g. the structure of the one-hot matrix) are tests in `tests/`.

## Run

```bash
pip install -r requirements.txt
python -m pytest tests -q        # metric tests must pass before any result is trusted
```

Then run the notebooks in `notebooks/` in order (01, 02, …). Each notebook finds the project root itself, so it runs from `notebooks/`, the project root or Colab.

## Naming

Notebooks are named by process step, not by week: `NN_step_name.ipynb` (`01_jets_meta`, `02_encoding_onehot`, `03_encoding_embeddings`, …). Every code cell starts with a label comment `# cell_NN_KK` (notebook NN, code cell KK, e.g. `cell_02_07` = 7th code cell of notebook 02); the same label is the cell's Jupyter id. Labels run in cell order. Until the thesis text cites a label, inserting a cell means renumbering the notebook in order; once the thesis cites labels of a notebook, its labels are fixed and a new cell gets a letter suffix (`cell_02_07a`) so that existing references stay valid, and a deleted cell leaves its label unused (e.g. `cell_02_04`, removed on 2 Dec 2026). On 10 Dec 2026 the notebooks were put in workflow order: the embedding notebook became 03, the two baseline notebooks (old 03 and 05) were merged into 04 (labels renumbered), and 06–09 became 05–08 (cell numbers kept). Reusable modules in `src/` have no prefix.

## Status

| Step | Status |
|---|---|
| Week 01: data profiling, JET validation | ✅ done |
| One-hot + padding encoding | ✅ done |
| Metrics, baselines, sentence embeddings | ✅ done |
| All baselines on both encodings (notebook 04) | ✅ done |
| Proposed methods (notebooks 05, 06) | ✅ done |
| Evaluation and statistics | ⏳ planned |
| Thesis write-up | 🔄 Ch. 1–3 drafted |

## Publications

The final thesis and any related papers will be published in [`docs/publications/`](docs/publications/), subject to approval by SRH University Berlin.

## Supervision

Smitha (primary supervisor), Nazneen Mansoor (second supervisor). SRH University Berlin.

## License

Code: MIT (see `LICENSE`). The dataset keeps its own license (CC BY 4.0). Thesis documents in `docs/publications/` may follow different terms, which will be stated there.