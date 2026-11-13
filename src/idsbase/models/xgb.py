"""XGBoost baseline (CPU hist)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from idsbase.models.base import read_meta, write_meta
from idsbase.models.weights import balanced_class_weights, sample_weights


class XGBModel:
    def __init__(self) -> None:
        self.model: XGBClassifier | None = None
        self.n_classes: int = 2
        self.present: list[int] = []
        self.fitted_params: dict = {}

    def fit(self, X_train, y_train, X_val, y_val, params, n_classes, seed) -> None:
        self.n_classes = n_classes
        binary = n_classes == 2
        kw = dict(params)
        clf_kw = dict(
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
            eval_metric="aucpr" if binary else "mlogloss",
            **kw,
        )
        y_train = np.asarray(y_train)
        y_val = np.asarray(y_val)
        if binary:
            self.present = [0, 1]
            pos = int((y_train == 1).sum())
            neg = int((y_train == 0).sum())
            clf_kw["scale_pos_weight"] = neg / pos if pos else 1.0
            fit_kw = {}
            Xv, yv = X_val, y_val
            ytr = y_train
        else:
            present = np.unique(y_train)
            self.present = [int(c) for c in present]
            ytr = np.searchsorted(present, y_train)
            keep = np.isin(y_val, present)
            Xv, yv = X_val[keep], np.searchsorted(present, y_val[keep])
            k = len(present)
            fit_kw = {
                "sample_weight": sample_weights(ytr, k),
                # early stopping sees the same (train-derived) class weighting as training
                "sample_weight_eval_set": [balanced_class_weights(ytr, k)[yv]],
            }
        self.model = XGBClassifier(**clf_kw)
        self.model.fit(X_train, ytr, eval_set=[(Xv, yv)], verbose=False, **fit_kw)
        self.fitted_params = {**kw, "best_iteration": int(self.model.best_iteration)}

    def predict_scores(self, X) -> np.ndarray:
        proba = self.model.predict_proba(X)
        if self.n_classes == 2:
            return np.asarray(proba[:, 1], dtype=np.float64)
        out = np.zeros((len(X), self.n_classes), dtype=np.float64)
        out[:, self.present] = proba
        return out

    def save(self, dir: Path) -> None:
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(dir / "model.json"))
        write_meta(dir, self.n_classes, self.present, self.fitted_params)

    @classmethod
    def load(cls, dir: Path) -> XGBModel:
        dir = Path(dir)
        meta = read_meta(dir)
        obj = cls()
        obj.n_classes = meta["n_classes"]
        obj.present = meta["present"]
        obj.fitted_params = meta["fitted_params"]
        obj.model = XGBClassifier()
        obj.model.load_model(str(dir / "model.json"))
        return obj
