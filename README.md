# idsbase

A baseline machine-learning intrusion-detection study on CICIDS2017. It trains XGBoost,
Random Forest and an MLP on the **original** CICIDS2017 labels and on the **corrected**
release (Liu et al., CNS 2022), compares the results, cross-evaluates original-trained
models on the corrected test set, and checks generalisation to a held-out attack family
(DoS). Everything is seeded and writes tables, figures and one `results/REPORT.md`.

Design spec: [docs/superpowers/specs/2026-11-12-project1-ml-ids-baseline-design.md](docs/superpowers/specs/2026-11-12-project1-ml-ids-baseline-design.md).
Facts about the raw data: [docs/data-notes.md](docs/data-notes.md).

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest -v          # optional: full test suite (about a minute)
```

All commands below are run from the repository root with `uv run`.

## Data acquisition

Raw CSVs live under `data/raw/` (git-ignored). Two sources:

1. **Original** CICIDS2017 "MachineLearningCSV" from the Canadian Institute for
   Cybersecurity: https://cicresearch.ca/CICDataset/CIC-IDS-2017/ . The site asks you to
   fill in a short sign-up form, then gives a download link for `MachineLearningCSV.zip`
   (about 235 MB; a much smaller file means a truncated download). Extract it so the
   eight CSVs sit in `data/raw/original/MachineLearningCVE/`.
2. **Corrected** release: https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip
   (328 MB, no form). Extract so the five CSVs (`monday.csv` ... `friday.csv`) sit directly
   in `data/raw/corrected/`.

Layout:

```
data/raw/original/MachineLearningCVE/*.csv
data/raw/original/manifest.json
data/raw/corrected/*.csv
data/raw/corrected/manifest.json
```

`scripts/download.py` can fetch and unzip a URL for you, and always writes
`manifest.json` (SHA-256 of every CSV, checked before preparing and recorded in every run):

```
uv run python scripts/download.py --dataset corrected --url <zip url>
uv run python scripts/download.py --dataset original      # files placed by hand: writes/verifies the manifest
```

## Pipeline

```
# 1. prepare: clean, label, deduplicate, write Parquet + splits (about 2 min each)
uv run python scripts/prepare.py --dataset original
uv run python scripts/prepare.py --dataset corrected
uv run python scripts/prepare.py --dataset corrected_attempted_benign

# 2. everything: 21 experiments x seeds 0,1,2 = 63 runs, cross-evaluation, report
uv run python scripts/run_all.py
uv run python scripts/run_all.py --only "corrected_binary_main_*"   # a subset (fnmatch on the name)
uv run python scripts/run_all.py --overwrite                        # redo existing runs

# quick end-to-end check on a small sample, in a temp directory (about 1 min);
# needs the processed parquets, so run the prepare steps first
uv run python scripts/run_all.py --smoke
```

`run_all.py` skips runs whose directory already exists, so if it is interrupted (or one
run fails; failures are listed at the end and give exit code 1) you can simply start it
again. Single steps:

```
uv run python scripts/train.py --config configs/experiments/corrected_binary_main_rf.yaml --seed 0
uv run python scripts/cross_eval.py     # original-trained models on the corrected test set
uv run python scripts/evaluate.py       # tables, figures, REPORT.md from results/runs/
uv run python scripts/insights.py       # 7 insight figures in results/figures/insights/ (t-SNE takes a few minutes)
```

Project 2 (evasion of the trained detectors) has its own two steps; the report step only reads the
finished run, it never attacks anything:

```
uv run python scripts/evade.py --config <evasion config yaml>    # writes results/evasion/<name>/
uv run python scripts/evasion_report.py --name default           # tables, figures, EVASION.md
```

Seed 0 does the hyper-parameter grid search (chosen on the validation set); seeds 1 and 2
reuse seed 0's chosen parameters, so run seed 0 first.

## Where outputs land

- `data/processed/<variant>.parquet` and `<variant>_summary.json`: cleaned data and what each step removed
- `data/splits/<variant>/{main,holdout_dos}/`: row-id splits
- `results/runs/<config>__seed<N>/`: model, validation/test predictions, `meta.json` (git commit, manifest hash, chosen parameters, features)
- `results/tables/`, `results/figures/`, `results/REPORT.md`: the evaluation (open `REPORT.md` first)
- `results/figures/insights/`, `results/INSIGHTS.md`: seven explanatory figures and how to read them
- `results/evasion/<name>/`: per-flow evasion records, `meta.json`, `tuning.json` (git-ignored)
- `results/tables/evasion_*.csv|md`, `results/figures/evasion/`, `results/EVASION.md`: the evasion report (open `EVASION.md` first)

## How long things take

Measured on the development laptop (CPU only):

- prepare: about 1.5-2 min per variant
- smoke run: about 1 min
- full run (63 runs): estimated at roughly 7 hours, plausibly 5-10 (not yet measured end to end). Basis: one grid candidate on corrected binary main (1.19M training rows) took about 20-40 s for XGBoost, 160 s for Random Forest (300 trees) and 40-100 s for the MLP; multiclass models and the larger original data take longer, and seed 0 runs the whole 6-entry grid while seeds 1 and 2 fit only the chosen entry. Start it overnight; it is resumable.

## Leakage guards

Enforced in code and tests, and asserted at runtime (a run aborts on failure):

- train/val/test row ids are disjoint
- identifier and metadata columns (IPs, ports/IDs, timestamp, `attempted_category`, labels) are never model inputs
- the MLP's scaling transform is fitted on training rows only
- the held-out DoS family is absent from train and validation in the `holdout_dos` split
- all variants use the same shared feature list and the same seeded splits
