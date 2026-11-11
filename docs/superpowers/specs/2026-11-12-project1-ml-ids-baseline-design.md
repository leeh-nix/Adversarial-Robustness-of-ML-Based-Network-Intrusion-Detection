# Project 1 — ML-IDS Baseline on CICIDS2017 (Original vs Corrected)

**Status:** Draft for review · **Date:** 2026-11-12

## 1. Purpose

Build a reproducible, defensible machine-learning intrusion-detection baseline on CICIDS2017 that:

1. serves as interview evidence for a research proposal ("I built X, and here is what I measured that the literature usually skips"), and
2. is the foundation for **Project 2** (constraint-aware evasion), which will import this project's data pipeline and trained models.

**Success criteria**

- One command per stage (download → prepare → train → evaluate) regenerates every reported number from fixed seeds and fingerprinted data.
- A controlled comparison of the original and corrected CICIDS2017 versions, where dataset version is the only variable.
- Every cleaning and filtering decision is logged with row counts and can be justified in an interview.
- Leakage guards (split overlap, forbidden columns, scaler fit, held-out family) are enforced in code, not by convention.

**Constraints:** ~2–3 hours/week of build time; CPU only; 32 GB RAM; ~250 GB free disk.

## 2. Decisions summary

| Topic | Decision |
|---|---|
| Datasets | Corrected CICIDS2017 (Engelen et al. 2021; Lanvin et al. 2022 for context) as primary; original (Sharafaldin et al. 2018) for controlled comparison |
| Raw input | CICFlowMeter CSVs only; pcaps deferred to Project 2 |
| Tasks | Binary (benign vs attack) primary; multiclass secondary |
| Identifier columns | Dropped: Flow ID, Source IP, Destination IP, Source Port, Timestamp |
| Destination Port | Excluded from main experiments (shortcut risk) |
| "Attempted" labels (corrected only) | Dropped from experiments; count reported |
| Deduplication | Exact duplicates collapsed; conflicting duplicates dropped; both counted; done **before** splitting |
| Main split | Stratified 70 / 15 / 15 train / val / test, fixed seed, row IDs persisted |
| Generalisation split | DoS family (Hulk, GoldenEye, Slowloris, Slowhttptest) held out of train+val; DDoS stays in training; binary only |
| Models | XGBoost, Random Forest, MLP (PyTorch) |
| Imbalance | Class weights; **no** SMOTE / synthetic oversampling |
| Tuning | Small fixed grid (≈6–12 configs/model), equal budget across models and dataset versions, selected on validation |
| Seeds | 3 seeds for all reported experiments; mean ± std |
| Cross-evaluation | Original-trained models scored on corrected test set (shared features) |
| Structure | Config-driven Python package + scripts; notebooks for exploration only |
| Tooling | Python 3.12, uv (pinned lockfile), pytest, ruff |

## 3. Data pipeline (`src/idsbase/data/`)

Entry point: `python scripts/prepare.py --dataset {original,corrected}`. Both versions run through identical code.

1. **Download & verify** (`scripts/download.py`): fetch CSVs into `data/raw/<version>/`; write a SHA-256 manifest. Exact sources, file layouts and label lists are verified against the real downloads at implementation time; any divergence from this spec is flagged before proceeding.
2. **Schema normalisation** (`schema.py`): strip whitespace from column names, resolve the duplicated `Fwd Header Length` column, map both versions onto one canonical column-name set. The **experiment feature set** is the intersection of canonical features present in both versions, minus excluded columns.
3. **Cleaning** (`clean.py`): replace ±Infinity with NaN, drop rows with NaN in feature columns; drop identifier columns and Destination Port from the feature set (identifiers retained only where needed for logging, never as model input). Every step logs rows removed and reason.
4. **Deduplication** (`dedup.py`): collapse exact duplicates (features + label); drop all rows of any feature vector that appears with more than one label ("conflicting duplicates"). Counts reported per version.
5. **Labels** (`labels.py`): normalise label strings (e.g. web-attack encoding artefacts); drop "Attempted" rows (corrected version), reporting counts; add `y_binary` (0 benign / 1 attack) and `y_multi` (canonical attack name) plus `family` (attack family, used by the held-out split).
6. **Persist**: `data/processed/<version>.parquet` with a stable `row_id`.
7. **Splits** (`splits.py`): write row-ID files under `data/splits/<version>/`:
   - `main/{train,val,test}.ids` — stratified on `y_multi`, 70/15/15, seed fixed in config.
   - `holdout_dos/{train,val,test}.ids` — train/val = main train/val with all DoS-family rows removed; test = main-test benign rows + all DoS-family rows (from any main split).
   - The split seed is fixed once per dataset version; the 3 experiment seeds vary **model training only**, so all runs on a version share identical splits.

**Prepare summary** (printed and saved as JSON per version): rows in; rows removed per step with reason; conflicting-duplicate count; Attempted count; final per-class counts; feature count. This becomes the first table in the report.

## 4. Models and training (`src/idsbase/models/`)

Entry point: `python scripts/train.py --config configs/<name>.yaml --seed <n>`.

**Preprocessing**
- XGBoost, Random Forest: raw features.
- MLP: `log1p` on non-negative heavy-tailed features, then standardisation. Transform **fitted on training rows only**; saved alongside the model. Negative values (if any survive cleaning) are handled explicitly and documented, not silently clipped.

**Class imbalance:** XGBoost `scale_pos_weight` (binary) / per-sample weights (multiclass); Random Forest `class_weight="balanced"`; MLP weighted loss.

**Models**
- **XGBoost:** `tree_method="hist"`; grid over `max_depth`, `learning_rate`; `n_estimators` chosen by early stopping on validation.
- **Random Forest:** `n_estimators≈300`; grid over `min_samples_leaf`, `max_features`; `n_jobs=-1`.
- **MLP:** input → 256 → 128 → output, ReLU, dropout; Adam; batch ≈2048; ≤30 epochs with early stopping on validation loss; CPU. Binary: single logit + sigmoid (BCE); multiclass: K logits + softmax (cross-entropy).

**Tuning:** fixed grid per model in config; each candidate trained on train, scored on validation (binary: PR-AUC; multiclass: macro-F1); best kept. Grid identical across dataset versions.

**Run outputs** (`results/runs/<run-id>/`): model file(s) (+ MLP transform), copy of config, `meta.json` (git commit, seed, dataset manifest hash, chosen hyperparameters, train time), `val_predictions.parquet`, `test_predictions.parquet` (row_id, true label, scores).

## 5. Evaluation (`src/idsbase/eval/`)

Entry point: `python scripts/evaluate.py`. Reads saved predictions only; never retrains.

**Thresholds** (binary): chosen on validation, applied unchanged to test:
1. max-F1 threshold;
2. threshold achieving FPR ≤ 0.1% on validation.

**Binary metrics:** PR-AUC (primary), ROC-AUC, and precision / recall / F1 / FPR at both operating points; mean ± std over 3 seeds.

**Multiclass metrics:** macro-F1 (primary), weighted-F1, per-class precision / recall / F1 with test support, confusion-matrix figure. Classes with < 30 test samples are flagged *unreliable*.

**Dataset comparison:** table of model × task with columns original | corrected | Δ; a Δ within seed noise is reported as no meaningful difference. Plus **cross-evaluation**: original-trained models scored on the corrected test set (shared features).

**Generalisation (held-out DoS):** binary; detection rate on held-out DoS rows at both operating points; FPR on benign test rows; both versions, 3 seeds.

**Outputs:** `results/tables/*.{csv,md}`, `results/figures/*.png` (PR curves overlaid by version, multiclass confusion matrices, held-out detection chart), `results/REPORT.md` (generated; includes prepare summaries). Final tables, figures and report are committed; per-run artefacts are git-ignored.

## 6. Experiment matrix

| Experiment | Versions | Tasks | Models | Seeds | Runs |
|---|---|---|---|---|---|
| Main | 2 | binary, multiclass | 3 | 3 | 36 |
| Held-out DoS | 2 | binary | 3 | 3 | 18 |
| Cross-evaluation | orig → corr | binary, multiclass | 3 | 3 | 0 new (prediction only) |

`scripts/run_all.py` executes the full matrix; `--smoke` runs the whole pipeline on a small sample in about a minute.

## 7. Testing

Test-first development with pytest.

1. **Unit tests on hand-built fixtures** (~20-row CSVs per version reproducing real quirks: padded column names, duplicated column, Infinity, exact and conflicting duplicates, Attempted labels, web-attack label artefacts) with hand-verified expected outputs per pipeline step.
2. **Leakage guards** — tested and also asserted at runtime on real data (runs abort on failure): split row IDs disjoint; forbidden columns absent from model inputs; MLP transform fitted on train rows only; DoS family absent from held-out train/val.
3. **Metric tests** against hand-computed confusion matrices, including threshold selection at target FPR.
4. **Smoke test** of the end-to-end pipeline on a tiny sample.
5. **Real-data sanity check** after first download: row counts and label sets compared with published figures; mismatches investigated before any training.

## 8. Project layout

```
ml-ids-cicids2017/
  pyproject.toml  uv.lock  README.md  .gitignore
  src/idsbase/{data,models,eval}/
  configs/        scripts/        tests/        notebooks/
  docs/superpowers/{specs,plans}/
  data/           (git-ignored)
  results/        (runs git-ignored; tables/figures/REPORT.md committed)
```

Dependencies: pandas, pyarrow, numpy, scikit-learn, xgboost, torch (CPU), pyyaml, matplotlib; dev: pytest, ruff, jupyter.

## 9. Out of scope

pcap processing, Wireshark/Scapy, adversarial attacks and ART (Project 2), GPU training, experiment-tracking frameworks (MLflow/Hydra/DVC), SMOTE, full leave-every-family-out study.

## 10. Risks and open items

- **Dataset sources and layouts** are described from literature memory; verified on first download (§3 step 1, §7 item 5).
- **Feature mismatch** between versions may shrink the shared feature set; the mapping and any dropped features are listed in the prepare summary.
- **Random Forest memory** on ~2M rows: bounded via `min_samples_leaf`; fall back to fewer trees if needed and record it.
- **Rare multiclass classes** give unstable per-class numbers; flagged rather than hidden.
