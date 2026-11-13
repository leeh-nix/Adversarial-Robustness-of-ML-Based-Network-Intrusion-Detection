"""Random Forest baseline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from idsbase.models.base import read_meta, write_meta


class RFModel:
    def __init__(self) -> None:
        self.model: RandomForestClassifier | None = None
        self.n_classes: int = 2
        self.fitted_params: dict = {}

    def fit(self, X_train, y_train, X_val, y_val, params, n_classes, seed) -> None:
        # X_val / y_val unused: RF has no early stopping.
        self.n_classes = n_classes
        self.model = RandomForestClassifier(
            class_weight="balanced", n_jobs=-1, random_state=seed, **params
        )
        self.model.fit(X_train, y_train)
        self.fitted_params = dict(params)

    def predict_scores(self, X) -> np.ndarray:
        proba = self.model.predict_proba(X)
        if self.n_classes == 2:
            return np.asarray(proba[:, 1], dtype=np.float64)
        out = np.zeros((len(X), self.n_classes), dtype=np.float64)
        out[:, self.model.classes_.astype(np.int64)] = proba
        return out

    def save(self, dir: Path) -> None:
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, dir / "model.joblib")
        present = [int(c) for c in self.model.classes_]
        write_meta(dir, self.n_classes, present, self.fitted_params)

    @classmethod
    def load(cls, dir: Path) -> RFModel:
        dir = Path(dir)
        meta = read_meta(dir)
        obj = cls()
        obj.n_classes = meta["n_classes"]
        obj.fitted_params = meta["fitted_params"]
        obj.model = joblib.load(dir / "model.joblib")
        return obj
