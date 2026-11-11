# Project 1 — ML-IDS Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A config-driven Python package that prepares the original and corrected CICIDS2017 datasets identically, trains XGBoost / Random Forest / MLP baselines over 3 seeds, and generates a report comparing the versions, a cross-evaluation and a held-out-DoS generalisation result.

**Architecture:** `src/idsbase/` holds pure, tested functions in three areas (`data/`, `models/`, `eval/`) plus a thin `training.py` orchestrator. `scripts/` are CLI wrappers. Every stage writes to disk (Parquet, row-ID files, prediction files, JSON), so later stages never recompute earlier ones and evaluation never retrains.

**Tech Stack:** Python 3.12, uv, pandas + pyarrow, numpy, scikit-learn, xgboost, torch (CPU), pyyaml, matplotlib, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-11-12-project1-ml-ids-baseline-design.md`

## Global Constraints

- Python `>=3.12,<3.13`; all dependencies pinned via `uv.lock`; torch from the CPU index.
- All commands run as `uv run <cmd>` from the repo root.
- Identifier columns never reach a model: `flow_id`, `src_ip`, `src_port`, `dst_ip`, `dst_port`, `timestamp` (canonical names). `dst_port` is excluded from features.
- Experiment features = intersection of both versions' canonical feature columns after exclusions.
- Main split: stratified on `y_multi`, fractions 0.70 / 0.15 / 0.15, `split_seed = 42`, fixed per version. Experiment seeds `0, 1, 2` vary training only.
- Held-out family: `dos` = {`dos_hulk`, `dos_goldeneye`, `dos_slowloris`, `dos_slowhttptest`}; `ddos` stays in training; binary only.
- Thresholds chosen on validation only: max-F1, and FPR ≤ 0.001.
- Multiclass classes with test support < 30 are flagged `unreliable`.
- Class encoding uses one global ordered class list (`labels.CLASSES`) for both versions.
- No SMOTE or synthetic oversampling. No GPU code paths.
- Every row-dropping step records `StepLog(step, rows_in, rows_out, reason)`.
- `data/` and `results/runs/` are git-ignored; `results/tables/`, `results/figures/`, `results/REPORT.md` are committed.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Web-attack labels in the original CSVs are cp1252-encoded** (`Web Attack \x96 Brute Force`, or `�` once decoded as UTF-8). Expected: every variant maps to the same canonical class. Pinned in Task 4.
2. **Zero-variance features** (several CICIDS2017 flag counts are always 0). Expected: the MLP transform outputs 0, never NaN or inf. Pinned in Task 9.
3. **Negative feature values** (e.g. `init_win_bytes_*` = -1, negative durations in the original). Expected: no `log1p` on that column, no NaN, recorded in the transform. Pinned in Task 9.
4. **A class missing from one version or split** (cross-evaluation, rare classes). Expected: multiclass metrics run with zero-support classes reported as support 0, no crash, and identical class columns across versions. Pinned in Task 7.
5. **Tied scores at the FPR threshold** (trees often output identical scores for many benign rows). Expected: the chosen threshold keeps validation FPR ≤ 0.001 even with ties. Pinned in Task 7.

---

## File Structure

```
pyproject.toml, .gitignore, README.md
src/idsbase/
  __init__.py
  config.py          ExperimentConfig, load_config, Paths
  data/
    manifest.py      write_manifest, verify_manifest
    schema.py        load_raw, normalise_columns, canonical names, feature selection
    report.py        StepLog, PrepareSummary
    clean.py         clean
    labels.py        CLASSES, FAMILIES, normalise_label, add_label_columns
    dedup.py         deduplicate
    prepare.py       prepare (orchestrates the above, writes parquet + summary)
    splits.py        make_main_split, make_holdout_split, save/load, assert_disjoint
  models/
    __init__.py      build_model registry
    base.py          Model protocol
    weights.py       balanced_class_weights, sample_weights
    xgb.py, rf.py, mlp.py
    preprocess.py    LogStandardiser
  eval/
    metrics.py       thresholds, binary/multiclass metrics
    aggregate.py     mean_std, compare verdict
    report.py        tables, figures, REPORT.md
  training.py        run_experiment, predict_with_run, guards
scripts/  download.py prepare.py train.py cross_eval.py evaluate.py run_all.py
configs/  models/{xgb,rf,mlp}.yaml  experiments/*.yaml
tests/    conftest.py  fixtures/  test_*.py
docs/data-notes.md   facts observed on the real data (Task 2)
notebooks/           exploration only
```

---

### Task 1: Project scaffold and config loading

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `src/idsbase/__init__.py`, `src/idsbase/config.py`, `configs/models/{xgb,rf,mlp}.yaml`, `notebooks/.gitkeep`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) ExperimentConfig(name: str, dataset: Literal["original","corrected"], task: Literal["binary","multiclass"], split: Literal["main","holdout_dos"], model: Literal["xgb","rf","mlp"], grid: list[dict], split_seed: int = 42)`
  - `load_config(path: Path) -> ExperimentConfig`: reads the experiment YAML, then loads `grid` from `configs/models/<model>.yaml` (key `grid`, a list of param dicts) relative to the repo root.
  - `@dataclass(frozen=True) Paths(root: Path)` with properties `raw(version)`, `processed(version) -> Path` (`data/processed/<v>.parquet`), `splits(version, split) -> Path`, `runs -> Path` (`results/runs`), `tables`, `figures`; `Paths.default()` uses env `IDS_ROOT` or the repo root.

- [ ] **Step 1: Create `pyproject.toml`** with project `idsbase`, `src/` layout (hatchling), the dependencies listed in Tech Stack, dev group `pytest`, `ruff`, `jupyter`, and `[[tool.uv.index]] name="pytorch-cpu" url="https://download.pytorch.org/whl/cpu" explicit=true` with `torch` sourced from it. Run `uv sync`; expected: completes and creates `uv.lock`.
- [ ] **Step 2: Create `.gitignore`** (`data/`, `results/runs/`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.pytest_cache/`) and the three grid YAMLs:
  - `xgb.yaml`: `max_depth` ∈ {4, 8, 12} × `learning_rate` ∈ {0.1, 0.3}; fixed `n_estimators: 1000`, `early_stopping_rounds: 20` (6 configs)
  - `rf.yaml`: `min_samples_leaf` ∈ {1, 5, 20} × `max_features` ∈ {"sqrt", 0.3}; fixed `n_estimators: 300` (6 configs)
  - `mlp.yaml`: `dropout` ∈ {0.0, 0.1, 0.3} × `lr` ∈ {1e-3, 3e-4}; fixed `hidden: [256, 128]`, `batch_size: 2048`, `max_epochs: 30`, `patience: 3` (6 configs)
- [ ] **Step 3: Write failing tests**

```python
def test_load_config_reads_grid(tmp_path): # writes experiment yaml with model: xgb
    cfg = load_config(exp_path)
    assert cfg.dataset == "corrected" and cfg.task == "binary" and cfg.split_seed == 42
    assert len(cfg.grid) == 6 and {"max_depth", "learning_rate"} <= cfg.grid[0].keys()

def test_holdout_requires_binary(tmp_path):
    with pytest.raises(ValueError, match="holdout_dos.*binary"):
        load_config(write_exp(tmp_path, split="holdout_dos", task="multiclass"))

def test_unknown_dataset_rejected(tmp_path):
    with pytest.raises(ValueError, match="dataset"):
        load_config(write_exp(tmp_path, dataset="cicids2018"))
```

- [ ] **Step 4: Run** `uv run pytest tests/test_config.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 5: Implement `config.py`.**
- [ ] **Step 6: Run** `uv run pytest -v && uv run ruff check .`. Expected: all pass, no lint errors.
- [ ] **Step 7: Commit** `chore: project scaffold, config loading and model grids`.

---

### Task 2: Raw data acquisition and manifest

**Files:**
- Create: `src/idsbase/data/__init__.py`, `src/idsbase/data/manifest.py`, `scripts/download.py`, `docs/data-notes.md`
- Test: `tests/test_manifest.py`

**Interfaces:**
- Produces: `write_manifest(raw_dir: Path) -> dict[str, str]` (relative path → SHA-256 for every `*.csv` under `raw_dir`, written to `raw_dir/manifest.json`); `verify_manifest(raw_dir: Path) -> list[str]` (paths that are missing or changed; empty means OK); `manifest_hash(raw_dir: Path) -> str` (SHA-256 of the sorted manifest JSON, recorded in run metadata).
- `scripts/download.py --dataset {original,corrected} [--url URL]`: with `--url`, downloads into `data/raw/<v>/` and unzips if it's a zip; then writes the manifest. Without `--url`, only writes or verifies the manifest for files placed there by hand.

- [ ] **Step 1: Write failing tests**: `test_manifest_roundtrip` (two CSVs → `verify_manifest == []`); `test_detects_modified_file` (append a byte → returns that path); `test_detects_missing_file`; `test_manifest_hash_stable` (same files → same hash).
- [ ] **Step 2: Run** `uv run pytest tests/test_manifest.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `manifest.py` and `scripts/download.py`** (hash in 1 MiB chunks; `urllib.request` + `zipfile`).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Obtain the real data. The user confirms each source and approves each download first.** Original: the CIC `MachineLearningCSV.zip` (8 CSVs). Corrected: the Engelen et al. (2021) re-labelled CICIDS2017 CSVs from the authors' project page. If either source requires a sign-up form, the user downloads by hand into `data/raw/<v>/` and runs `uv run python scripts/download.py --dataset <v>`.
- [ ] **Step 6: Record the facts in `docs/data-notes.md`** for each version: source URL, file list, total rows, the exact header row (raw strings, `repr()` so leading spaces show), the set of distinct label strings with counts, which identifier columns exist, and the file encoding that reads without errors. Use a scratch notebook or `python -c`. These notes are the input to Tasks 3 and 4.
- [ ] **Step 7: Commit** `feat: dataset manifest and download script; real-data notes` (the notes only, no data).

---

### Task 3: Schema normalisation and fixtures

**Files:**
- Create: `src/idsbase/data/schema.py`, `tests/fixtures/original_mini.csv`, `tests/fixtures/corrected_mini.csv`, `tests/conftest.py`
- Test: `tests/test_schema.py`

**Interfaces:**
- Produces:
  - `canonical(name: str) -> str`: strip, lowercase, non-alphanumerics → `_`, collapse repeats, trim `_` (`" Flow Bytes/s"` → `flow_bytes_s`).
  - `ALIASES: dict[str, dict[str, str]]`: per-version `{canonical_raw_name: canonical_name}`. Contents come from `docs/data-notes.md`, so that semantically equal columns from both versions get the same name (e.g. `source_ip`/`src_ip` → `src_ip`; `destination_port`/`dst_port` → `dst_port`).
  - `IDENTIFIER_COLUMNS = ("flow_id","src_ip","src_port","dst_ip","dst_port","timestamp")`, `EXCLUDED_FEATURES = ("dst_port",)`, `LABEL_COLUMN = "label"`.
  - `load_raw(raw_dir: Path, version: str) -> pd.DataFrame`: concatenates all CSVs using the encoding from data-notes (`cp1252` for original unless notes say otherwise), with `low_memory=False`.
  - `normalise_columns(df: pd.DataFrame, version: str) -> pd.DataFrame`: applies `canonical` then `ALIASES[version]`; when two columns map to the same name (the duplicated `Fwd Header Length`), keeps the first and drops the rest only if their values are identical, otherwise raises `ValueError`.
  - `feature_columns(df: pd.DataFrame) -> list[str]`: all columns except identifiers, `label`, and any `y_*`, `family`, `row_id` columns.
  - `shared_features(a: list[str], b: list[str]) -> list[str]`: sorted intersection minus `EXCLUDED_FEATURES`.
- `conftest.py` fixtures: `original_raw_dir`, `corrected_raw_dir` (copy each mini CSV into a tmp dir).

- [ ] **Step 1: Build the fixtures from the real headers in data-notes.** About 20 rows each, all real feature columns present, including: padded header names, the duplicated `Fwd Header Length` (original), one `Infinity` and one empty value in `Flow Bytes/s`, one exact-duplicate pair, one conflicting-duplicate pair (same features, `BENIGN` vs `PortScan`), a cp1252 `Web Attack \x96 Brute Force` row (original, file written as cp1252 bytes), and two `… - Attempted` rows plus whatever label spelling the corrected version uses (corrected). Keep a comment table at the top of `test_schema.py` listing what each fixture row is for.
- [ ] **Step 2: Write failing tests**

```python
def test_canonical():
    assert canonical(" Flow Bytes/s") == "flow_bytes_s"
    assert canonical("Fwd Header Length.1") == "fwd_header_length_1"

def test_normalise_drops_identical_duplicate(original_raw_dir):
    df = normalise_columns(load_raw(original_raw_dir, "original"), "original")
    assert list(df.columns).count("fwd_header_length") == 1 and "label" in df.columns

def test_conflicting_duplicate_columns_raise():
    df = pd.DataFrame({"A": [1], " A": [2]})
    with pytest.raises(ValueError, match="a"):
        normalise_columns(df, "original")

def test_shared_features_excludes_dst_port():
    assert shared_features(["dst_port", "x", "y"], ["x", "dst_port", "z"]) == ["x"]

def test_versions_share_core_features(original_raw_dir, corrected_raw_dir):
    o = feature_columns(normalise_columns(load_raw(original_raw_dir, "original"), "original"))
    c = feature_columns(normalise_columns(load_raw(corrected_raw_dir, "corrected"), "corrected"))
    assert {"flow_duration", "flow_bytes_s", "total_fwd_packets"} <= set(shared_features(o, c))
```

(Adjust the three core names in the last test to the canonical names data-notes shows; they must exist in both versions.)
- [ ] **Step 3: Run** `uv run pytest tests/test_schema.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `schema.py`.**
- [ ] **Step 5: Run** the tests. Expected: PASS.
- [ ] **Step 6: Commit** `feat: schema normalisation with per-version aliases and fixtures`.

---

### Task 4: Cleaning and labels

**Files:**
- Create: `src/idsbase/data/report.py`, `src/idsbase/data/clean.py`, `src/idsbase/data/labels.py`
- Test: `tests/test_clean.py`, `tests/test_labels.py`

**Interfaces:**
- Produces:
  - `@dataclass StepLog(step: str, rows_in: int, rows_out: int, reason: str)`
  - `clean(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[StepLog]]`: coerces features to numeric (any non-numeric string → NaN), replaces ±inf with NaN, drops rows with NaN in any feature. Logs as `"non_finite"`.
  - `CLASSES: tuple[str, ...]` = `("benign","dos_hulk","dos_goldeneye","dos_slowloris","dos_slowhttptest","ddos","portscan","ftp_patator","ssh_patator","bot","web_bruteforce","web_xss","web_sqli","infiltration","heartbleed")`, plus any extra corrected-only classes found in data-notes, appended at the end.
  - `FAMILIES: dict[str, str]` class → family: `benign`; `dos` (4 DoS classes); `ddos`; `portscan`; `bruteforce` (ftp/ssh patator); `web` (3 web classes); `bot`; `infiltration`; `heartbleed`.
  - `normalise_label(raw: str) -> str`: lowercase, every non-alphanumeric run (including `\x96`, `–`, `�`) → one space, strip, then look up `LABEL_ALIASES` (e.g. `"web attack brute force" → "web_bruteforce"`, `"web attack sql injection" → "web_sqli"`). Unknown → `ValueError` naming the label.
  - `is_attempted(raw: str) -> bool`: normalised form ends with `attempted`.
  - `add_label_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[StepLog], int]`: drops attempted rows (`StepLog "attempted"`), adds `y_multi` (class name), `y_binary` (0 benign / 1 otherwise), `family`; returns the attempted count.

**Ordering note:** labels are normalised (and Attempted rows dropped) **before** deduplication. This differs from the spec's step order, on purpose: dedup must compare canonical labels, or label spelling variants would look like conflicts.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("raw", ["Web Attack \x96 Brute Force", "Web Attack � Brute Force",
                                 "Web Attack – Brute Force", " web attack  brute force "])
def test_web_label_variants(raw):
    assert normalise_label(raw) == "web_bruteforce"

def test_unknown_label_raises():
    with pytest.raises(ValueError, match="Mystery"):
        normalise_label("Mystery Attack")

def test_attempted_rows_dropped(corrected_df):          # fixture: normalised corrected mini df
    out, logs, n_att = add_label_columns(corrected_df)
    assert n_att == 2 and logs[0].rows_in - logs[0].rows_out == 2
    assert set(out["y_binary"]) <= {0, 1} and (out.loc[out.y_multi == "benign", "y_binary"] == 0).all()

def test_every_class_has_family():
    assert set(FAMILIES) == set(CLASSES)

def test_clean_drops_non_finite(original_df):           # fixture rows: 1 Infinity, 1 empty
    out, logs = clean(original_df, feature_columns(original_df))
    assert len(original_df) - len(out) == 2 and logs[0].step == "non_finite"
    assert np.isfinite(out[feature_columns(out)].to_numpy(dtype=float)).all()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_clean.py tests/test_labels.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `report.py`, `clean.py`, `labels.py`. Fill `LABEL_ALIASES` for every distinct label in data-notes for both versions.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: cleaning, canonical labels, families and attempted-row handling`.

---

### Task 5: Deduplication and the prepare pipeline

**Files:**
- Create: `src/idsbase/data/dedup.py`, `src/idsbase/data/prepare.py`, `scripts/prepare.py`
- Modify: `src/idsbase/data/report.py` (add `PrepareSummary`)
- Test: `tests/test_dedup.py`, `tests/test_prepare.py`

**Interfaces:**
- Consumes: Tasks 2–4.
- Test fixtures added to `tests/conftest.py` here: `original_raw_dir_with_manifest` (mini CSV + manifest), `tmp_paths` (`Paths(tmp_path)`). Task 4 adds `original_df` / `corrected_df` (normalised mini frames); Task 6 adds `synthetic_processed(n)` / `synth`; Task 8 adds `binary_data` / `multi_data` (fields `X_train, y_train, X_val, y_val, X_test, y_test`, and `train_val` = the first four as a tuple); Task 10 adds `prepared_tmp` and `prepared_tmp_with_dos_leak`; Task 11 adds `prepared_tmp_with_runs`.
- Produces:
  - `deduplicate(df, features: list[str], label_col: str = "y_multi") -> tuple[pd.DataFrame, list[StepLog], int]`: (1) drops **all** rows whose feature vector appears with more than one label (`StepLog "conflicting_duplicates"`), (2) collapses exact duplicates of features + label (`"exact_duplicates"`); returns the number of distinct conflicting feature vectors.
  - `@dataclass PrepareSummary(version: str, rows_raw: int, steps: list[StepLog], attempted_dropped: int, conflicting_vectors: int, class_counts: dict[str, int], features: list[str], manifest_hash: str)` with `to_json(path)` / `from_json(path)`.
  - `prepare(version: str, paths: Paths) -> PrepareSummary`: verify manifest (abort if `verify_manifest` is non-empty) → load_raw → normalise_columns → clean → add_label_columns → deduplicate → add `row_id` (0..n-1, int64) → write `paths.processed(version)` (Parquet; features as float64, plus `row_id`, `y_multi`, `y_binary`, `family`; identifier columns not written) and `data/processed/<v>_summary.json`.
  - `scripts/prepare.py --dataset {original,corrected}`: runs `prepare` and prints the summary as a table.

- [ ] **Step 1: Write failing tests**

```python
def test_conflicting_vectors_removed_entirely():
    df = pd.DataFrame({"f": [1, 1, 2, 2, 3], "y_multi": ["benign", "portscan", "benign", "benign", "bot"]})
    out, logs, n_conf = deduplicate(df, ["f"])
    assert n_conf == 1 and sorted(out["f"]) == [2, 3]
    assert [l.step for l in logs] == ["conflicting_duplicates", "exact_duplicates"]

def test_prepare_end_to_end(original_raw_dir_with_manifest, tmp_paths):
    s = prepare("original", tmp_paths)
    df = pd.read_parquet(tmp_paths.processed("original"))
    assert not set(IDENTIFIER_COLUMNS) & set(df.columns)
    assert df["row_id"].is_unique and s.rows_raw == 20      # fixture size
    assert sum(s.class_counts.values()) == len(df)
    assert s.steps[-1].rows_out == len(df)

def test_prepare_aborts_on_changed_raw_file(original_raw_dir_with_manifest, tmp_paths):
    (original_raw_dir_with_manifest / "a.csv").write_text("tampered")
    with pytest.raises(RuntimeError, match="manifest"):
        prepare("original", tmp_paths)
```

- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `dedup.py`, `PrepareSummary`, `prepare.py`, `scripts/prepare.py`.
- [ ] **Step 4: Run** `uv run pytest -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: deduplication and prepare pipeline with summary`.

---

### Task 6: Splits and leakage guards

**Files:**
- Create: `src/idsbase/data/splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Produces:
  - `make_main_split(df: pd.DataFrame, seed: int = 42, fractions=(0.70, 0.15, 0.15)) -> dict[str, np.ndarray]` (`{"train","val","test"}` → sorted `row_id` arrays). Two-stage `train_test_split` stratified on `y_multi`. Classes with fewer than 3 rows go entirely to `train`, and a warning lists them.
  - `make_holdout_split(df, main: dict[str, np.ndarray], family: str = "dos") -> dict[str, np.ndarray]`: train/val = main train/val minus rows whose `family == family`; test = main-test benign rows ∪ all rows of that family.
  - `save_split(split: dict, dir: Path)` (writes `<name>.ids` as `.npy`), `load_split(dir: Path) -> dict`.
  - `assert_disjoint(split: dict) -> None`: raises `AssertionError` on any overlap.
  - `scripts/prepare.py` is extended: after writing the parquet, it creates and saves both splits for the version.

- [ ] **Step 1: Write failing tests**, using a synthetic df from `conftest.synthetic_processed(n=3000)` (all `CLASSES`, ≥20 rows each, `heartbleed` with 2 rows):

```python
def test_main_split_fractions_and_disjoint(synth):
    s = make_main_split(synth)
    assert_disjoint(s)
    assert sum(len(v) for v in s.values()) == len(synth)
    assert abs(len(s["train"]) / len(synth) - 0.70) < 0.01

def test_main_split_stratified(synth):
    s = make_main_split(synth)
    test = synth.set_index("row_id").loc[s["test"]]
    assert test["y_multi"].value_counts(normalize=True)["benign"] == pytest.approx(
        synth["y_multi"].value_counts(normalize=True)["benign"], abs=0.02)

def test_main_split_deterministic(synth):
    assert all((make_main_split(synth)[k] == make_main_split(synth)[k]).all() for k in ("train", "val", "test"))

def test_tiny_class_goes_to_train(synth):
    s = make_main_split(synth)
    hb = synth.loc[synth.y_multi == "heartbleed", "row_id"]
    assert set(hb) <= set(s["train"])

def test_holdout_excludes_dos_from_train_val(synth):
    h = make_holdout_split(synth, make_main_split(synth))
    fam = synth.set_index("row_id")["family"]
    assert (fam.loc[np.concatenate([h["train"], h["val"]])] != "dos").all()
    assert (fam.loc[h["test"]].isin(["benign", "dos"])).all()
    assert (fam == "dos").sum() == (fam.loc[h["test"]] == "dos").sum()
    assert (fam.loc[h["train"]] == "ddos").any()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_splits.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `splits.py` and extend `scripts/prepare.py`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: stratified main split, held-out DoS split, disjointness guard`.

---

### Task 7: Metrics and thresholds

**Files:**
- Create: `src/idsbase/eval/__init__.py`, `src/idsbase/eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `threshold_max_f1(y: np.ndarray, scores: np.ndarray) -> float`
  - `threshold_at_fpr(y, scores, max_fpr: float = 0.001) -> float`: smallest threshold `t` such that the FPR of `scores >= t` is ≤ `max_fpr`, chosen among the distinct score values plus `nextafter(max_score, inf)`, so ties can never push FPR over the limit.
  - `binary_metrics(y, scores, threshold: float) -> dict` with keys `tp, fp, tn, fn, precision, recall, f1, fpr` (precision = 0.0 when nothing is predicted positive).
  - `ranking_metrics(y, scores) -> dict` with `pr_auc` (`average_precision_score`), `roc_auc`.
  - `multiclass_metrics(y_true: list[str], y_pred: list[str], classes: Sequence[str] = CLASSES, min_support: int = 30) -> dict` with `macro_f1`, `weighted_f1`, and `per_class` (a DataFrame indexed by class: `precision, recall, f1, support, unreliable`). `macro_f1` averages over classes with support > 0 only. Every class in `classes` appears as a row, even with support 0.

- [ ] **Step 1: Write failing tests**

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 0])
s = np.array([.1, .2, .3, .8, .7, .9, .4, .2])

def test_binary_metrics_hand_computed():
    m = binary_metrics(y, s, 0.5)       # predicted positive: .8, .7, .9
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 4, 1)
    assert m["precision"] == pytest.approx(2/3) and m["recall"] == pytest.approx(2/3)
    assert m["fpr"] == pytest.approx(1/5)

def test_threshold_at_fpr_zero_on_example():
    t = threshold_at_fpr(y, s, max_fpr=0.0)
    assert t > 0.8 and binary_metrics(y, s, t)["fpr"] == 0.0

def test_threshold_at_fpr_with_ties():
    yt = np.array([0] * 1000 + [1] * 10)
    st = np.concatenate([np.r_[np.zeros(990), np.full(10, 0.5)], np.full(10, 0.5)])
    t = threshold_at_fpr(yt, st, max_fpr=0.001)
    assert binary_metrics(yt, st, t)["fpr"] <= 0.001

def test_threshold_max_f1_perfect_separation():
    t = threshold_max_f1(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]))
    assert binary_metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]), t)["f1"] == 1.0

def test_multiclass_zero_support_and_unreliable():
    m = multiclass_metrics(["benign"] * 40 + ["bot"] * 5, ["benign"] * 40 + ["bot"] * 5)
    pc = m["per_class"]
    assert list(pc.index) == list(CLASSES)
    assert pc.loc["heartbleed", "support"] == 0 and pc.loc["bot", "unreliable"]
    assert not pc.loc["benign", "unreliable"] and m["macro_f1"] == 1.0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `metrics.py` (sklearn `precision_recall_curve` for max-F1; the explicit loop over distinct scores for the FPR threshold).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: binary/multiclass metrics and validation thresholds`.

---

### Task 8: Model interface, class weights, XGBoost and Random Forest

**Files:**
- Create: `src/idsbase/models/__init__.py`, `base.py`, `weights.py`, `xgb.py`, `rf.py`
- Test: `tests/test_models_trees.py`

**Interfaces:**
- Produces:
  - `class Model(Protocol)`: `fit(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, params: dict, n_classes: int, seed: int) -> None`; `predict_scores(X) -> np.ndarray` (shape `(n,)` attack probability when `n_classes == 2`, else `(n, n_classes)`); `save(dir: Path) -> None`; `classmethod load(dir: Path) -> Model`; attribute `fitted_params: dict` (params actually used, e.g. XGBoost `best_iteration`).
  - `y` is always integer-encoded: binary 0/1; multiclass = index into `CLASSES`.
  - `balanced_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray` (`n / (k_present * count_c)`, 0 for absent classes); `sample_weights(y, n_classes) -> np.ndarray`.
  - `XGBModel`: `XGBClassifier(tree_method="hist", n_jobs=-1, random_state=seed, eval_metric="aucpr" for binary, "mlogloss" for multiclass, early stopping on (X_val, y_val))`. Binary uses `scale_pos_weight = neg/pos`; multiclass uses `sample_weight`. Multiclass sets `num_class=n_classes` so classes absent from training still get a column.
  - `RFModel`: `RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed)`. `predict_scores` expands `predict_proba` into the full `n_classes` columns using `model.classes_`.
  - `build_model(name: Literal["xgb","rf","mlp"]) -> Model`.

- [ ] **Step 1: Write failing tests** on `make_classification(n_samples=4000, n_informative=5, weights=[0.8, 0.2], random_state=0)`, plus a 4-class variant:

```python
@pytest.mark.parametrize("name", ["xgb", "rf"])
def test_binary_learns(name, binary_data):
    m = build_model(name); m.fit(*binary_data.train_val, params=SMALL[name], n_classes=2, seed=0)
    assert roc_auc_score(binary_data.y_test, m.predict_scores(binary_data.X_test)) > 0.9

@pytest.mark.parametrize("name", ["xgb", "rf"])
def test_multiclass_full_width_when_class_absent(name, multi_data):   # class 3 absent from train
    m = build_model(name); m.fit(*multi_data.train_val, params=SMALL[name], n_classes=5, seed=0)
    p = m.predict_scores(multi_data.X_test)
    assert p.shape == (len(multi_data.X_test), 5) and np.allclose(p.sum(1), 1)

@pytest.mark.parametrize("name", ["xgb", "rf"])
def test_save_load_same_scores(name, binary_data, tmp_path):
    ...; assert np.allclose(m.predict_scores(X), type(m).load(tmp_path).predict_scores(X))

def test_balanced_weights():
    w = balanced_class_weights(np.array([0, 0, 0, 1]), 3)
    assert w[0] == pytest.approx(4 / (2 * 3)) and w[1] == pytest.approx(2.0) and w[2] == 0
```

(`SMALL` = tiny param dicts: xgb `n_estimators=50, max_depth=3, learning_rate=0.3, early_stopping_rounds=10`; rf `n_estimators=30, min_samples_leaf=1, max_features="sqrt"`.)
- [ ] **Step 2: Run** `uv run pytest tests/test_models_trees.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the files (`save` uses XGBoost's native `save_model` to `model.json` and `joblib` for RF).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: model interface, class weights, XGBoost and Random Forest`.

---

### Task 9: MLP and its train-only transform

**Files:**
- Create: `src/idsbase/models/preprocess.py`, `src/idsbase/models/mlp.py`
- Modify: `src/idsbase/models/__init__.py` (register `mlp`)
- Test: `tests/test_preprocess.py`, `tests/test_mlp.py`

**Interfaces:**
- Produces:
  - `LogStandardiser`: `fit(X_train) -> self` (per column: `log1p` only if the train minimum is ≥ 0, recorded in `log_cols: np.ndarray[bool]`; then mean and std; std == 0 → treated as 1); `transform(X) -> np.ndarray[float32]` (validation and test values below 0 in a log column are clipped to 0 before `log1p`, counted in `clipped_last: int`); `to_dict()` / `from_dict()`; attributes `mean_`, `std_`, `n_fit_rows`.
  - `MLPModel` implementing `Model`: owns a `LogStandardiser` fitted inside `fit` on `X_train` only; network `Linear(d,256)-ReLU-Dropout-Linear(256,128)-ReLU-Dropout-Linear(128,out)`, where `out = 1` for binary and `n_classes` otherwise; loss `BCEWithLogitsLoss(pos_weight=neg/pos)` or `CrossEntropyLoss(weight=balanced_class_weights)`; Adam(`lr`); `torch.manual_seed(seed)`, a seeded DataLoader generator, `torch.use_deterministic_algorithms(True)`; early stopping on validation loss with `patience`, restoring the best weights; `fitted_params["epochs_trained"]`. Saves `state_dict` + transform dict + params as `mlp.pt` + `mlp.json`.

- [ ] **Step 1: Write failing tests**

```python
def test_fit_uses_train_only():
    tr, te = np.array([[0.], [2.]]), np.array([[1000.]])
    t = LogStandardiser().fit(tr)
    assert t.n_fit_rows == 2 and t.mean_[0] == pytest.approx(np.mean(np.log1p([0, 2])))
    t.transform(te); assert t.mean_[0] == pytest.approx(np.mean(np.log1p([0, 2])))

def test_zero_variance_column_is_zero_not_nan():
    out = LogStandardiser().fit(np.zeros((5, 1))).transform(np.zeros((3, 1)))
    assert np.isfinite(out).all() and (out == 0).all()

def test_negative_column_not_logged():
    t = LogStandardiser().fit(np.array([[-1.], [5.], [10.]]))
    assert not t.log_cols[0] and np.isfinite(t.transform(np.array([[-1.], [3.]]))).all()

def test_negative_in_log_column_at_transform_is_clipped():
    t = LogStandardiser().fit(np.array([[0.], [4.]]))
    assert np.isfinite(t.transform(np.array([[-3.]]))).all() and t.clipped_last == 1

def test_mlp_binary_learns(binary_data):           # reuse Task 8 fixture
    m = build_model("mlp"); m.fit(*binary_data.train_val, params=SMALL_MLP, n_classes=2, seed=0)
    assert roc_auc_score(binary_data.y_test, m.predict_scores(binary_data.X_test)) > 0.9
    assert m.transformer.n_fit_rows == len(binary_data.X_train)   # leakage guard: train rows only

def test_mlp_deterministic(binary_data):
    a, b = (fit_mlp(binary_data, seed=0) for _ in range(2))
    assert np.allclose(a.predict_scores(binary_data.X_test), b.predict_scores(binary_data.X_test))

def test_mlp_scores_differentiable(binary_data):    # Project 2 relies on this
    m = fit_mlp(binary_data, seed=0)
    x = torch.tensor(m.transform(binary_data.X_test[:4]), requires_grad=True)
    m.network(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
```

(`SMALL_MLP` = `hidden [32, 16]`, `dropout 0.1`, `lr 1e-3`, `batch_size 256`, `max_epochs 10`, `patience 2`. `MLPModel.transform(X)`, `transformer` (the fitted `LogStandardiser`) and `network` (the `nn.Module`) are public for Project 2. `fit_mlp(data, seed)` is a test helper that builds and fits with `SMALL_MLP`.)
- [ ] **Step 2: Run** `uv run pytest tests/test_preprocess.py tests/test_mlp.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `preprocess.py` and `mlp.py`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: MLP with train-only log-standardise transform`.

---

### Task 10: Training orchestration and cross-evaluation

**Files:**
- Create: `src/idsbase/training.py`, `scripts/train.py`, `scripts/cross_eval.py`, `configs/experiments/*.yaml` (18 files)
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `ExperimentConfig`, `Paths`, `load_split`, `assert_disjoint`, `shared_features`, `IDENTIFIER_COLUMNS`, `build_model`, `CLASSES`, `manifest_hash`.
- Produces:
  - `experiment_features(paths: Paths) -> list[str]`: `shared_features` of both processed parquet schemas; when only one version exists (tests), that version's features.
  - `assert_no_forbidden(features: list[str]) -> None`: raises if any `IDENTIFIER_COLUMNS` member is present.
  - `run_id(cfg, seed) -> str` = `f"{cfg.name}__seed{seed}"`.
  - `run_experiment(cfg: ExperimentConfig, seed: int, paths: Paths, overwrite: bool = False, best_params: dict | None = None) -> Path`. Steps: refuse an existing run dir unless `overwrite`; load parquet and split; `assert_disjoint`; `assert_no_forbidden`; for `holdout_dos`, assert no `family == "dos"` row is in train/val; encode y (`y_binary`, or `CLASSES.index(y_multi)`). If `best_params` is None, try every grid entry (train → validation score: PR-AUC for binary, macro-F1 for multiclass) and keep the best model. Otherwise fit only `best_params`. Write into `paths.runs / run_id`: the model, `config.yaml`, `meta.json` (`git_commit`, `git_dirty`, `seed`, `split_seed`, `manifest_hash`, `features`, `chosen_params`, `fitted_params`, `grid_scores`, `train_seconds`; MLP runs also `transform_fit_rows`, `log_cols`, and `clipped_val` / `clipped_test`, the count of below-zero values clipped in log columns), and `val_predictions.parquet` / `test_predictions.parquet` with columns `row_id, y_true` plus `score` (binary) or `p_<class>` for every class in `CLASSES` (multiclass).
  - `chosen_params_for(cfg, paths) -> dict | None`: seed 0's `chosen_params` from its `meta.json`, or None if that run doesn't exist yet.
  - **Tuning policy:** seed 0 searches the grid. Seeds 1 and 2 reuse seed 0's `chosen_params` (read from its `meta.json`). Every model and version gets the same budget; it keeps Random Forest's runtime manageable.
  - `predict_with_run(run_dir: Path, version: str, split_name: str, paths: Paths) -> pd.DataFrame`: loads the model and `meta.features`, scores the given version's `main` split rows, and returns the same column layout. Used by `scripts/cross_eval.py`, which writes `cross_corrected_test_predictions.parquet` into every `original` main-split run dir.
  - `scripts/train.py --config PATH --seed N [--overwrite]`.
  - Experiment YAMLs: `{dataset}_{task}_{split}_{model}.yaml` for `main` × {original, corrected} × {binary, multiclass} × {xgb, rf, mlp} (12 files), plus `holdout_dos` × {original, corrected} × binary × 3 models (6 files).

- [ ] **Step 1: Write failing tests**, using `conftest.prepared_tmp(paths)`: writes `synthetic_processed` as both versions' parquet, plus splits, using `SMALL` grids from Tasks 8–9.

```python
def test_run_writes_all_outputs(prepared_tmp):
    d = run_experiment(cfg("corrected", "binary", "main", "xgb"), 0, prepared_tmp)
    assert {"config.yaml", "meta.json", "val_predictions.parquet", "test_predictions.parquet"} <= {p.name for p in d.iterdir()}
    meta = json.loads((d / "meta.json").read_text())
    assert meta["seed"] == 0 and meta["split_seed"] == 42 and len(meta["grid_scores"]) == len(cfg_grid)

def test_test_predictions_cover_exactly_test_split(prepared_tmp):
    d = run_experiment(cfg("original", "multiclass", "main", "rf"), 0, prepared_tmp)
    tp = pd.read_parquet(d / "test_predictions.parquet")
    assert set(tp.row_id) == set(load_split(prepared_tmp.splits("original", "main"))["test"])
    assert [c for c in tp.columns if c.startswith("p_")] == [f"p_{c}" for c in CLASSES]

def test_forbidden_feature_aborts():
    with pytest.raises(AssertionError, match="dst_port"):
        assert_no_forbidden(["flow_duration", "dst_port"])

def test_existing_run_not_overwritten(prepared_tmp):
    c = cfg("corrected", "binary", "main", "mlp"); run_experiment(c, 0, prepared_tmp)
    with pytest.raises(FileExistsError):
        run_experiment(c, 0, prepared_tmp)

def test_seed1_reuses_seed0_params(prepared_tmp):
    c = cfg("corrected", "binary", "main", "rf"); d0 = run_experiment(c, 0, prepared_tmp)
    d1 = run_experiment(c, 1, prepared_tmp, best_params=chosen_params_for(c, prepared_tmp))
    m0, m1 = (json.loads((d / "meta.json").read_text()) for d in (d0, d1))
    assert m1["grid_scores"] == {} and m1["chosen_params"] == m0["chosen_params"]

def test_holdout_run_guard(prepared_tmp_with_dos_leak):  # splits file tampered: one DoS row in train
    with pytest.raises(AssertionError, match="dos"):
        run_experiment(cfg("original", "binary", "holdout_dos", "xgb"), 0, prepared_tmp_with_dos_leak)

def test_cross_eval_scores_corrected_test(prepared_tmp):
    d = run_experiment(cfg("original", "binary", "main", "xgb"), 0, prepared_tmp)
    out = predict_with_run(d, "corrected", "test", prepared_tmp)
    assert set(out.row_id) == set(load_split(prepared_tmp.splits("corrected", "main"))["test"])
```

- [ ] **Step 2: Run** `uv run pytest tests/test_training.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `training.py`, the two scripts and the 18 YAMLs (git commit via `git rev-parse HEAD` and `git status --porcelain`).
- [ ] **Step 4: Run** `uv run pytest -v`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat: training orchestration, tuning policy, cross-evaluation, experiment configs`.

---

### Task 11: Evaluation report

**Files:**
- Create: `src/idsbase/eval/aggregate.py`, `src/idsbase/eval/report.py`, `scripts/evaluate.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: run dirs from Task 10, `metrics.py`, the `PrepareSummary` JSONs.
- Produces:
  - `mean_std(values: list[float]) -> tuple[float, float]` (sample std, `ddof=1`; std 0.0 for one value).
  - `compare(orig: list[float], corr: list[float]) -> dict` with `orig_mean, orig_std, corr_mean, corr_std, delta (corr − orig), verdict`. Verdict is `"within noise"` if `|delta| ≤ orig_std + corr_std`, else `"higher on corrected"` or `"lower on corrected"`.
  - `evaluate_run(run_dir) -> dict`. Binary: thresholds from validation (max-F1, FPR ≤ 0.001) applied to test; `ranking_metrics`; `binary_metrics` at both thresholds; for `holdout_dos` runs, also recall on DoS test rows and FPR on benign test rows. Multiclass: argmax → `multiclass_metrics`. If `cross_corrected_test_predictions.parquet` exists, the same metrics on it (validation thresholds from the run's own predictions).
  - `build_report(paths: Paths) -> None`: writes `results/tables/` (`prepare_summary`, `binary_main`, `multiclass_main`, `per_class_<version>_<model>`, `comparison`, `cross_eval`, `holdout_dos`, each `.csv` and `.md`, values as `mean ± std`); `results/figures/` (`pr_<model>.png` with both versions overlaid from seed 0, `confusion_<version>_<model>.png` row-normalised, `holdout_dos.png` bar chart); `results/REPORT.md` linking all tables and figures and stating the thresholds, seeds and unreliable-class rule.
  - `scripts/evaluate.py`: runs `build_report`; skips missing runs with a warning listing them.

- [ ] **Step 1: Write failing tests**

```python
def test_compare_within_noise():
    assert compare([0.90, 0.92, 0.91], [0.905, 0.915, 0.92])["verdict"] == "within noise"

def test_compare_lower():
    r = compare([0.99, 0.99, 0.99], [0.95, 0.95, 0.95])
    assert r["verdict"] == "lower on corrected" and r["delta"] == pytest.approx(-0.04)

def test_report_end_to_end(prepared_tmp_with_runs):   # Task 10 fixture + 2 seeds × all 18 configs, tiny grids
    build_report(prepared_tmp_with_runs)
    t = prepared_tmp_with_runs.tables
    for name in ["prepare_summary", "binary_main", "multiclass_main", "comparison", "cross_eval", "holdout_dos"]:
        assert (t / f"{name}.md").exists()
    assert "±" in (t / "binary_main.md").read_text()
    assert (prepared_tmp_with_runs.root / "results/REPORT.md").exists()

def test_holdout_metrics_use_dos_rows_only(prepared_tmp_with_runs):
    r = evaluate_run(any_holdout_run(prepared_tmp_with_runs))
    assert {"dos_recall_maxf1", "dos_recall_fpr", "benign_fpr_maxf1", "benign_fpr_fpr"} <= r.keys()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_report.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `aggregate.py`, `report.py`, `scripts/evaluate.py` (matplotlib `Agg` backend).
- [ ] **Step 4: Run** `uv run pytest -v`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat: evaluation tables, figures and generated report`.

---

### Task 12: run_all, smoke mode, and the real run

**Files:**
- Create: `scripts/run_all.py`
- Modify: `README.md`
- Test: `tests/test_smoke.py`

**Interfaces:**
- Produces: `scripts/run_all.py [--smoke] [--only PATTERN] [--overwrite]`. Full mode: for each experiment YAML, seed 0 then seeds 1–2 (reusing params), then `cross_eval.py`, then `evaluate.py`. Runs whose dir already exists are skipped, so an interrupted overnight run resumes. Smoke mode: sets `IDS_ROOT` to a temp dir, writes a stratified sample (≤ 300 rows per class) of each processed parquet there, recreates the splits, replaces every grid with its first entry (MLP `max_epochs=1`), runs everything, and prints the REPORT path.

- [ ] **Step 1: Write failing test** `test_smoke_runs_whole_pipeline(prepared_tmp)`: calls `run_all.main(["--smoke"], root=prepared_tmp.root)`; asserts exit code 0 and that `REPORT.md` exists in the smoke root, and finishes in under 120 s.
- [ ] **Step 2: Run** it. Expected: FAIL. **Step 3: Implement** `run_all.py`. **Step 4: Run** `uv run pytest -v`. Expected: all PASS.
- [ ] **Step 5: Real-data preparation.** `uv run python scripts/prepare.py --dataset original` and `--dataset corrected`. Compare the summaries with the published figures recorded in data-notes (raw row totals, label set, roughly 2.8M original rows) and write the comparison into `docs/data-notes.md`. **Stop and discuss with the user** if raw totals differ by more than 1% or a label is unexpected.
- [ ] **Step 6: Real-data smoke.** `uv run python scripts/run_all.py --smoke`. Expected: completes, report generated.
- [ ] **Step 7: Full run** (user starts it, typically overnight): `uv run python scripts/run_all.py`. Expected: 54 run dirs in `results/runs/`, then `results/REPORT.md`.
- [ ] **Step 8: README**: what the project is, setup (`uv sync`), data acquisition, the four commands, the smoke command, where results land, and a link to the spec.
- [ ] **Step 9: Commit** `feat: run_all with smoke mode; README; baseline results` (including `results/tables`, `results/figures`, `results/REPORT.md`).
