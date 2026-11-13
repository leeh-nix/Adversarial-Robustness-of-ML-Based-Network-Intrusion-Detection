"""Training orchestration: grid search on seed 0, reuse of its parameters for later seeds."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

from idsbase.config import ExperimentConfig, Paths
from idsbase.data.labels import CLASSES
from idsbase.data.manifest import manifest_hash
from idsbase.data.prepare import DATASET_VARIANTS
from idsbase.data.schema import (
    IDENTIFIER_COLUMNS,
    METADATA_COLUMNS,
    feature_columns,
    shared_features,
)
from idsbase.data.splits import assert_disjoint, load_split
from idsbase.eval.metrics import multiclass_metrics, ranking_metrics
from idsbase.models import build_model

LABEL_COLUMNS = ["row_id", "y_multi", "y_binary", "family"]
SPLIT_SEED = 42  # scripts/prepare.py builds every split with this seed
RENAME_RETRIES = 5
PACKAGES = ("numpy", "pandas", "scikit-learn", "xgboost", "torch")
_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def file_sha256(path: Path) -> str:
    """SHA-256 of a file (memoised per path/size/mtime: runs share one parquet)."""
    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def run_id(cfg: ExperimentConfig, seed: int) -> str:
    return f"{cfg.name}__seed{seed}"


def assert_no_forbidden(features: list[str]) -> None:
    for col in (*IDENTIFIER_COLUMNS, *METADATA_COLUMNS):
        if col in features:
            raise AssertionError(f"forbidden column in features: {col}")


def experiment_features(paths: Paths) -> list[str]:
    """Features shared by the original and corrected releases (same list for every variant)."""
    found = []
    for v in ("original", "corrected"):
        p = paths.processed(v)
        if not p.exists():
            raise FileNotFoundError(
                f"processed parquet for {v!r} not found ({p}); both the original and corrected "
                "releases are needed to define the shared feature set; run scripts/prepare.py"
            )
        found.append(feature_columns(pd.DataFrame(columns=pq.read_schema(p).names)))
    feats = shared_features(found[0], found[1])
    if not feats:
        raise AssertionError("no experiment features")
    assert_no_forbidden(feats)
    return feats


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _encode(df: pd.DataFrame, task: str) -> np.ndarray:
    if task == "binary":
        return df["y_binary"].to_numpy().astype(np.int64)
    codes = df["y_multi"].map({c: i for i, c in enumerate(CLASSES)})
    if codes.isna().any():
        unknown = sorted(df["y_multi"][codes.isna()].astype(str).unique())
        raise ValueError(f"unknown y_multi labels not in CLASSES: {unknown}")
    return codes.to_numpy().astype(np.int64)


def _load_arrays(
    paths: Paths, variant: str, features: list[str], ids: dict[str, np.ndarray], task: str
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per split: (X float64, y, row_id, family). Frames are freed before returning."""
    labels = pd.read_parquet(paths.processed(variant), columns=LABEL_COLUMNS)
    index = pd.Index(labels["row_id"])
    pos = {k: index.get_indexer(v) for k, v in ids.items()}
    for k, p in pos.items():
        if (p < 0).any():
            raise AssertionError(f"{k} split contains row_ids missing from the processed parquet")
    feats = pd.read_parquet(paths.processed(variant), columns=features)
    arr = feats[features].to_numpy(dtype=np.float64)
    del feats
    out = {}
    for k, p in pos.items():
        part = labels.iloc[p]
        out[k] = (
            arr.take(p, axis=0),
            _encode(part, task),
            part["row_id"].to_numpy(),
            part["family"].to_numpy(),
        )
    del arr, labels
    return out


def _pred_frame(row_ids: np.ndarray, y: np.ndarray, scores: np.ndarray, task: str) -> pd.DataFrame:
    """Predictions keyed by row_id; ``y_true`` is the encoded label (0/1 or CLASSES index)."""
    out = pd.DataFrame({"row_id": np.asarray(row_ids, dtype=np.int64), "y_true": y})
    if task == "binary":
        out["score"] = scores
    else:
        out = pd.concat(
            [out, pd.DataFrame(scores, columns=[f"p_{c}" for c in CLASSES], index=out.index)],
            axis=1,
        )
    return out


def _val_score(task: str, y: np.ndarray, scores: np.ndarray) -> float:
    if task == "binary":
        return float(ranking_metrics(y, scores)["pr_auc"])
    names = np.asarray(CLASSES)
    return float(multiclass_metrics(names[y], names[scores.argmax(axis=1)])["macro_f1"])


def chosen_params_for(cfg: ExperimentConfig, paths: Paths) -> dict | None:
    meta = paths.runs / run_id(cfg, 0) / "meta.json"
    if not meta.is_file():
        return None
    return json.loads(meta.read_text(encoding="utf-8"))["chosen_params"]


def run_experiment(
    cfg: ExperimentConfig,
    seed: int,
    paths: Paths,
    overwrite: bool = False,
    best_params: dict | None = None,
) -> Path:
    if cfg.split_seed != SPLIT_SEED:
        raise ValueError(
            f"split_seed {cfg.split_seed} not supported: splits are built with seed "
            f"{SPLIT_SEED} by scripts/prepare.py, so meta would misreport it"
        )
    out_dir = paths.runs / run_id(cfg, seed)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"run exists: {out_dir} (use overwrite)")

    features = experiment_features(paths)
    assert_no_forbidden(features)
    split = load_split(paths.splits(cfg.dataset, cfg.split))
    assert_disjoint(split)
    data = _load_arrays(paths, cfg.dataset, features, split, cfg.task)
    if cfg.split == "holdout_dos":
        for name in ("train", "val"):
            n = int((data[name][3] == "dos").sum())
            if n != 0:
                raise AssertionError(f"holdout_dos leak: {n} dos rows in {name}")

    n_classes = 2 if cfg.task == "binary" else len(CLASSES)
    X_train, y_train, _, _ = data["train"]
    X_val, y_val, val_ids, _ = data["val"]
    X_test, y_test, test_ids, _ = data["test"]
    del data

    candidates = cfg.grid if best_params is None else [best_params]
    grid_scores: dict[str, float] = {}
    best = None  # (comparison score, model, params, fit seconds)
    for params in candidates:
        model = build_model(cfg.model)
        t0 = time.perf_counter()
        model.fit(X_train, y_train, X_val, y_val, params, n_classes, seed)
        secs = time.perf_counter() - t0
        score = _val_score(cfg.task, y_val, model.predict_scores(X_val))
        if best_params is None:
            grid_scores[json.dumps(params, sort_keys=True)] = score
        print(f"[{run_id(cfg, seed)}] {params} val={score:.4f} ({secs:.1f}s)", flush=True)
        key = -np.inf if np.isnan(score) else score
        if best is None or key > best[0]:
            best = (key, model, params, secs)
    _, model, chosen, secs = best

    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    model.save(tmp_dir / "model")

    val_pred = _pred_frame(val_ids, y_val, model.predict_scores(X_val), cfg.task)
    test_pred = _pred_frame(test_ids, y_test, model.predict_scores(X_test), cfg.task)
    val_pred.to_parquet(tmp_dir / "val_predictions.parquet", index=False)
    test_pred.to_parquet(tmp_dir / "test_predictions.parquet", index=False)

    status = _git("status", "--porcelain")
    meta = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "seed": seed,
        "split_seed": cfg.split_seed,
        "processed_sha256": file_sha256(paths.processed(cfg.dataset)),
        "split_sha256": {
            n: file_sha256(paths.splits(cfg.dataset, cfg.split) / f"{n}.ids") for n in split
        },
        "torch_threads": torch.get_num_threads(),
        "versions": {p: metadata.version(p) for p in PACKAGES},
        "manifest_hash": manifest_hash(paths.raw(DATASET_VARIANTS[cfg.dataset][0])),
        "features": features,
        "chosen_params": chosen,
        "fitted_params": model.fitted_params,
        "grid_scores": grid_scores,
        "train_seconds": secs,
    }
    if cfg.model == "mlp":
        tr = model.transformer
        meta["transform_fit_rows"] = tr.n_fit_rows
        meta["transform"] = model.fitted_params["transform"]
    (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (tmp_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)), encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for attempt in range(RENAME_RETRIES + 1):
        try:
            tmp_dir.rename(out_dir)
            break
        except PermissionError:  # Windows: transient file handles (antivirus, indexer)
            if attempt == RENAME_RETRIES:
                raise
            time.sleep(1)
    return out_dir


def predict_with_run(run_dir: Path, version: str, split_name: str, paths: Paths) -> pd.DataFrame:
    """Score ``version``'s main-split rows for ``split_name`` with a trained run."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    features = meta["features"]
    assert_no_forbidden(features)
    model = type(build_model(cfg["model"])).load(run_dir / "model")
    ids = load_split(paths.splits(version, "main"))[split_name]
    X, y, row_ids, _ = _load_arrays(paths, version, features, {split_name: ids}, cfg["task"])[
        split_name
    ]
    return _pred_frame(row_ids, y, model.predict_scores(X), cfg["task"])
