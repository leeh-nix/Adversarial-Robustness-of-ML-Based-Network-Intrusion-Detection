"""Loading layer for the evasion experiments: trained targets, flow samples, training box.

Everything here is read-only with respect to Project 1: a "target" is a finished binary run
(model plus the thresholds its own validation predictions define), and the flow samples are
attack rows from the corrected main split that every target currently catches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from idsbase.config import Paths
from idsbase.data.splits import load_split
from idsbase.eval.aggregate import thresholds
from idsbase.models import build_model
from idsbase.models.base import Model
from idsbase.training import _load_arrays, assert_no_forbidden

ATTACK_CLASSES = (
    "dos_hulk",
    "dos_goldeneye",
    "dos_slowloris",
    "dos_slowhttptest",
    "ddos",
    "portscan",
    "ftp_patator",
    "ssh_patator",
    "bot",
)
DATASET = "corrected"


@dataclass
class Target:
    """A trained detector plus everything needed to score raw flows against it."""

    name: str
    seed: int
    model: Model
    thresholds: dict[str, float]
    features: list[str]
    run_dir: Path

    def score(self, X: np.ndarray) -> np.ndarray:
        """Attack scores for raw feature rows (columns in ``self.features`` order)."""
        return self.model.predict_scores(X)


@dataclass
class FlowSample:
    row_id: np.ndarray  # sorted ascending
    cls: np.ndarray  # y_multi class name per row
    X: np.ndarray  # raw float64 features, target feature order


def load_target(paths: Paths, model: str, seed: int) -> Target:
    run_dir = paths.runs / f"{DATASET}_binary_main_{model}__seed{seed}"
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run {run_dir.name} not found under {paths.runs}")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    features = list(meta["features"])
    assert_no_forbidden(features)
    # Thresholds come from the run's own validation predictions, as in Project 1.
    thr = thresholds(pd.read_parquet(run_dir / "val_predictions.parquet"))
    bad = [k for k, v in thr.items() if np.isnan(v)]
    if bad:
        raise ValueError(
            f"{run_dir.name}: threshold(s) {bad} are NaN; validation cannot define them"
        )
    loaded = type(build_model(model)).load(run_dir / "model")
    return Target(model, seed, loaded, thr, features, run_dir)


def _pick(row_id: np.ndarray, cls: np.ndarray, per_class: int, sample_seed: int) -> np.ndarray:
    """Positions of up to ``per_class`` rows per attack class, sorted by row_id."""
    rng = np.random.default_rng(sample_seed)
    keep = []
    for c in ATTACK_CLASSES:  # fixed class order keeps the draw reproducible
        pos = np.flatnonzero(cls == c)
        if pos.size > per_class:
            pos = rng.choice(pos, size=per_class, replace=False)
        keep.append(pos)
    keep = np.concatenate(keep) if keep else np.empty(0, dtype=np.int64)
    return keep[np.argsort(row_id[keep], kind="stable")]


def eligible_sample(
    paths: Paths,
    split: Literal["val", "test"],
    per_class: int,
    sample_seed: int,
    targets: list[Target],
) -> FlowSample:
    """Attack flows of ``split`` that every target scores at or above its fpr001 threshold."""
    features = targets[0].features
    if any(t.features != features for t in targets):
        raise ValueError("targets disagree on the feature list")
    ids = load_split(paths.splits(DATASET, "main"))[split]
    X, _, row_id, _ = _load_arrays(paths, DATASET, features, {split: ids}, "binary")[split]
    names = pd.read_parquet(paths.processed(DATASET), columns=["row_id", "y_multi"])
    cls = names.set_index("row_id")["y_multi"].loc[row_id].to_numpy()

    ok = np.isin(cls, ATTACK_CLASSES)
    for t in targets:
        ok &= t.score(X) >= t.thresholds["fpr001"]
    pool = np.flatnonzero(ok)
    keep = pool[_pick(row_id[pool], cls[pool], per_class, sample_seed)]
    return FlowSample(row_id=row_id[keep], cls=cls[keep], X=X[keep])


def subsample(sample: FlowSample, per_class: int, sample_seed: int) -> FlowSample:
    """Up to ``per_class`` flows per class from an existing sample (same rule as the draw)."""
    keep = _pick(sample.row_id, sample.cls, per_class, sample_seed)
    return FlowSample(sample.row_id[keep], sample.cls[keep], sample.X[keep])


def train_box(paths: Paths, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature (min, max) over the corrected main-split training rows only."""
    ids = load_split(paths.splits(DATASET, "main"))["train"]
    X = _load_arrays(paths, DATASET, features, {"train": ids}, "binary")["train"][0]
    return X.min(axis=0), X.max(axis=0)
