"""Balanced class weights (no resampling)."""

from __future__ import annotations

import numpy as np


def balanced_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """n / (k_present * count_c) per class; 0 for classes absent from y."""
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).astype(np.float64)
    k_present = int((counts > 0).sum())
    w = np.zeros(n_classes, dtype=np.float64)
    present = counts > 0
    w[present] = len(y) / (k_present * counts[present])
    return w


def sample_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    return balanced_class_weights(y, n_classes)[np.asarray(y, dtype=np.int64)]
