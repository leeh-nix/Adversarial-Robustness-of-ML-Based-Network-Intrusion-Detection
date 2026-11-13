"""Binary / ranking / multiclass metrics and validation-set thresholds.

Positive class is 1 (attack); prediction rule is ``scores >= threshold``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from idsbase.data.labels import CLASSES


def threshold_max_f1(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising F1 of ``scores >= t`` (ties -> larger threshold)."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if not (y == 1).any():
        raise ValueError("threshold_max_f1 needs at least one positive row")
    precision, recall, thresholds = precision_recall_curve(y, scores)
    # The curve has one extra final point (precision=1, recall=0) with no threshold.
    p, r = precision[:-1], recall[:-1]
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    # thresholds ascend, so the last maximum is the largest threshold.
    best = len(f1) - 1 - int(np.argmax(f1[::-1]))
    return float(thresholds[best])


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, max_fpr: float = 0.001) -> float:
    """Smallest threshold whose FPR (``scores >= t``) is <= ``max_fpr``.

    Candidates are the distinct scores plus ``nextafter(max_score, inf)``, so
    tied scores can never push the FPR over the limit.
    """
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    benign = np.sort(scores[y == 0])
    if benign.size == 0:
        raise ValueError("threshold_at_fpr needs at least one benign (y == 0) row")
    candidates = np.append(np.unique(scores), np.nextafter(scores.max(), np.inf))
    n_fp = benign.size - np.searchsorted(benign, candidates, side="left")
    ok = n_fp / benign.size <= max_fpr
    # FPR is non-increasing in t and the last candidate gives FPR 0.
    return float(candidates[int(np.argmax(ok))])


def binary_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y)
    pred = np.asarray(scores, dtype=float) >= threshold
    pos = y == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & ~pos))
    fn = int(np.sum(~pred & pos))
    tn = int(np.sum(~pred & ~pos))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
    }


def ranking_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    y = np.asarray(y)
    if np.unique(y).size < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }


def multiclass_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str] = CLASSES,
    min_support: int = 30,
) -> dict:
    labels = list(classes)
    unknown = (set(y_true) | set(y_pred)) - set(labels)
    if unknown:
        raise ValueError(f"labels not in classes: {sorted(unknown)}")
    precision, recall, f1, support = precision_recall_fscore_support(
        list(y_true), list(y_pred), labels=labels, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
            "unreliable": support < min_support,
        },
        index=pd.Index(labels, name="class"),
    )
    present = support > 0
    macro = float(f1[present].mean()) if present.any() else 0.0
    weighted = float(np.average(f1, weights=support)) if present.any() else 0.0
    return {"macro_f1": macro, "weighted_f1": weighted, "per_class": per_class}
