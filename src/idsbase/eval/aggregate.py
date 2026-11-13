"""Per-run evaluation and cross-seed aggregation."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from idsbase.data.labels import CLASSES
from idsbase.eval.metrics import (
    binary_metrics,
    multiclass_metrics,
    ranking_metrics,
    threshold_at_fpr,
    threshold_max_f1,
)

CROSS_FILE = "cross_corrected_test_predictions.parquet"
OPERATING_POINTS = ("maxf1", "fpr001")
BINARY_METRICS = ("precision", "recall", "f1", "fpr")
PROB_COLUMNS = [f"p_{c}" for c in CLASSES]
# Smallest |delta| reported as a difference. Seeds can agree exactly (std 0), and a gap
# below this is invisible at the tables' 4-decimal precision and has no practical meaning.
MIN_DELTA = 0.001


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1); std is 0.0 for a single value."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), std


def compare(orig: list[float], corr: list[float]) -> dict:
    om, os_ = mean_std(orig)
    cm, cs = mean_std(corr)
    delta = cm - om
    if abs(delta) <= max(os_ + cs, MIN_DELTA):
        verdict = "within noise"
    else:
        verdict = "higher on corrected" if delta > 0 else "lower on corrected"
    return {
        "orig_mean": om,
        "orig_std": os_,
        "corr_mean": cm,
        "corr_std": cs,
        "delta": delta,
        "verdict": verdict,
    }


def _thresholds(val: pd.DataFrame) -> dict[str, float]:
    """Validation-only operating points; NaN when validation cannot define one."""
    out = {}
    for key, fn in (("maxf1", threshold_max_f1), ("fpr001", threshold_at_fpr)):
        try:
            out[key] = fn(val["y_true"].to_numpy(), val["score"].to_numpy())
        except ValueError:
            out[key] = float("nan")
    return out


def _binary_block(val: pd.DataFrame, test: pd.DataFrame, holdout: bool) -> dict[str, float]:
    y, s = test["y_true"].to_numpy(), test["score"].to_numpy()
    nan = float("nan")
    out = dict(ranking_metrics(y, s))
    for op, thr in _thresholds(val).items():
        defined = not np.isnan(thr)
        m = binary_metrics(y, s, thr) if defined else {}
        for k in BINARY_METRICS:
            out[f"{k}_{op}"] = m.get(k, nan)
        if holdout:
            dos, ben = y == 1, y == 0
            out[f"dos_recall_{op}"] = (
                binary_metrics(y[dos], s[dos], thr)["recall"] if defined else nan
            )
            out[f"benign_fpr_{op}"] = binary_metrics(y[ben], s[ben], thr)["fpr"] if defined else nan
    return out


def multiclass_predictions(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(true class names, predicted class names) from an encoded multiclass prediction frame."""
    names = np.asarray(CLASSES)
    pred = df[PROB_COLUMNS].to_numpy().argmax(axis=1)
    return names[df["y_true"].to_numpy()], names[pred]


def _multiclass_block(test: pd.DataFrame) -> dict[str, float]:
    m = multiclass_metrics(*multiclass_predictions(test))
    return {"macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"]}


def evaluate_run(run_dir: Path) -> dict:
    """Flat dict of metrics for one run; cross-evaluation keys carry a ``cross_`` prefix."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    out: dict = {
        "name": cfg["name"],
        "dataset": cfg["dataset"],
        "task": cfg["task"],
        "split": cfg["split"],
        "model": cfg["model"],
        "seed": int(meta["seed"]),
    }
    val = pd.read_parquet(run_dir / "val_predictions.parquet")
    test = pd.read_parquet(run_dir / "test_predictions.parquet")
    if cfg["task"] == "binary":
        undefined = [op for op, t in _thresholds(val).items() if np.isnan(t)]
        if undefined:
            warnings.warn(
                f"{run_dir.name}: validation cannot define operating point(s) {undefined}; "
                "dependent metrics are NaN",
                UserWarning,
                stacklevel=2,
            )
    cross_path = run_dir / CROSS_FILE
    cross = pd.read_parquet(cross_path) if cross_path.is_file() else None
    if cfg["task"] == "binary":
        out.update(_binary_block(val, test, holdout=cfg["split"] == "holdout_dos"))
        if cross is not None:
            out.update({f"cross_{k}": v for k, v in _binary_block(val, cross, False).items()})
    else:
        out.update(_multiclass_block(test))
        if cross is not None:
            out.update({f"cross_{k}": v for k, v in _multiclass_block(cross).items()})
    return out


def per_class_frame(run_dir: Path) -> pd.DataFrame:
    """Per-class precision/recall/f1/support/unreliable for one multiclass run's test set."""
    test = pd.read_parquet(Path(run_dir) / "test_predictions.parquet")
    return multiclass_metrics(*multiclass_predictions(test))["per_class"]
