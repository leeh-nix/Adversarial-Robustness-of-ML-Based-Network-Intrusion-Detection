"""Train-only signed-log1p + standardise transform for the MLP."""

from __future__ import annotations

import numpy as np

TRANSFORM_NAME = "signed_log1p_standardise"


def _signed_log1p(col: np.ndarray) -> np.ndarray:
    return np.sign(col) * np.log1p(np.abs(col))


class LogStandardiser:
    """``z = sign(x) * log1p(|x|)`` on every column, then standardise with train mean/std.

    One rule for all columns and both dataset versions (no per-column choice, no
    clipping). Statistics come from `fit` only; std == 0 is treated as 1.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray = np.zeros(0)
        self.std_: np.ndarray = np.ones(0)
        self.n_fit_rows: int = 0

    def fit(self, X_train: np.ndarray) -> LogStandardiser:
        X = np.asarray(X_train)
        d = X.shape[1]
        self.n_fit_rows = int(X.shape[0])
        mean = np.zeros(d)
        std = np.ones(d)
        for j in range(d):  # column-wise keeps peak memory low on ~1.2M rows
            col = _signed_log1p(X[:, j].astype(np.float64))
            mean[j] = col.mean()
            s = col.std()
            std[j] = s if s > 0 else 1.0
        self.mean_, self.std_ = mean, std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        out = np.empty(X.shape, dtype=np.float32)
        for j in range(X.shape[1]):
            col = _signed_log1p(X[:, j].astype(np.float64))
            out[:, j] = (col - self.mean_[j]) / self.std_[j]
        return out

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Map standardised values back to raw features (float64).

        Undo the standardise step, then undo signed-log1p with ``sign(z) * expm1(|z|)``.
        """
        Z = np.asarray(Z, dtype=np.float64)
        log_space = Z * self.std_ + self.mean_
        return np.sign(log_space) * np.expm1(np.abs(log_space))

    def to_dict(self) -> dict:
        return {
            "transform": TRANSFORM_NAME,
            "mean": [float(v) for v in self.mean_],
            "std": [float(v) for v in self.std_],
            "n_fit_rows": self.n_fit_rows,
        }

    @classmethod
    def from_dict(cls, d: dict) -> LogStandardiser:
        obj = cls()
        obj.mean_ = np.asarray(d["mean"], dtype=np.float64)
        obj.std_ = np.asarray(d["std"], dtype=np.float64)
        obj.n_fit_rows = int(d["n_fit_rows"])
        return obj
