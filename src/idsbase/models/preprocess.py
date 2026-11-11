"""Train-only log1p + standardise transform for the MLP."""

from __future__ import annotations

import numpy as np


class LogStandardiser:
    """log1p columns whose train minimum is >= 0, then standardise with train mean/std.

    Statistics come from `fit` only. At transform time, values below 0 in a log
    column are clipped to 0; `clipped_last` counts them for the latest call.
    """

    def __init__(self) -> None:
        self.log_cols: np.ndarray = np.zeros(0, dtype=bool)
        self.mean_: np.ndarray = np.zeros(0)
        self.std_: np.ndarray = np.ones(0)
        self.n_fit_rows: int = 0
        self.clipped_last: int = 0

    def fit(self, X_train: np.ndarray) -> LogStandardiser:
        X = np.asarray(X_train)
        d = X.shape[1]
        self.n_fit_rows = int(X.shape[0])
        self.log_cols = np.asarray(X.min(axis=0) >= 0, dtype=bool)
        mean = np.zeros(d)
        std = np.ones(d)
        for j in range(d):  # column-wise keeps peak memory low on ~1.2M rows
            col = X[:, j].astype(np.float64)
            if self.log_cols[j]:
                col = np.log1p(col)
            mean[j] = col.mean()
            s = col.std()
            std[j] = s if s > 0 else 1.0
        self.mean_, self.std_ = mean, std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        out = np.empty(X.shape, dtype=np.float32)
        clipped = 0
        for j in range(X.shape[1]):
            col = X[:, j].astype(np.float64)
            if self.log_cols[j]:
                neg = col < 0
                clipped += int(neg.sum())
                col = np.log1p(np.where(neg, 0.0, col))
            out[:, j] = (col - self.mean_[j]) / self.std_[j]
        self.clipped_last = clipped
        return out

    def to_dict(self) -> dict:
        return {
            "log_cols": [bool(b) for b in self.log_cols],
            "mean": [float(v) for v in self.mean_],
            "std": [float(v) for v in self.std_],
            "n_fit_rows": self.n_fit_rows,
        }

    @classmethod
    def from_dict(cls, d: dict) -> LogStandardiser:
        obj = cls()
        obj.log_cols = np.asarray(d["log_cols"], dtype=bool)
        obj.mean_ = np.asarray(d["mean"], dtype=np.float64)
        obj.std_ = np.asarray(d["std"], dtype=np.float64)
        obj.n_fit_rows = int(d["n_fit_rows"])
        return obj
