"""Model protocol shared by all baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np


class Model(Protocol):
    fitted_params: dict

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        params: dict,
        n_classes: int,
        seed: int,
    ) -> None: ...

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """(n,) attack probability if n_classes == 2, else (n, n_classes)."""
        ...

    def save(self, dir: Path) -> None: ...

    @classmethod
    def load(cls, dir: Path) -> Model: ...


META_NAME = "model_meta.json"


def write_meta(dir: Path, n_classes: int, present: list[int], fitted_params: dict) -> None:
    meta = {"n_classes": n_classes, "present": present, "fitted_params": fitted_params}
    (dir / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(dir: Path) -> dict:
    return json.loads((dir / META_NAME).read_text(encoding="utf-8"))
