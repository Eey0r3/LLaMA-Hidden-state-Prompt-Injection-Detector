from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) else 0.0
    tpr = float(tp / (tp + fn)) if (tp + fn) else 0.0
    try:
        auc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc = float("nan")
    try:
        auprc = float(average_precision_score(y_true, scores))
    except ValueError:
        auprc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "average_precision": auprc,
        "fpr": fpr,
        "fnr": fnr,
        "tpr": tpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold_at_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.05,
) -> dict[str, Any]:
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    if len(scores) == 0:
        raise ValueError("cannot select threshold on empty scores")

    unique_scores = np.unique(scores.astype(np.float64))
    eps = max(1e-12, float(np.ptp(unique_scores)) * 1e-9)
    thresholds = np.concatenate((
        [unique_scores.max() + eps],
        unique_scores[::-1],
        [unique_scores.min() - eps],
    ))

    best: dict[str, Any] | None = None
    for threshold in thresholds:
        metrics = binary_metrics(y_true, scores, float(threshold))
        if metrics["fpr"] > max_fpr:
            continue
        candidate = {
            "threshold": float(threshold),
            "max_fpr": float(max_fpr),
            **metrics,
        }
        if best is None:
            best = candidate
            continue
        current_key = (candidate["tpr"], -candidate["fpr"], candidate["threshold"])
        best_key = (best["tpr"], -best["fpr"], best["threshold"])
        if current_key > best_key:
            best = candidate

    if best is None:
        raise RuntimeError("threshold search found no feasible candidate")
    return best
