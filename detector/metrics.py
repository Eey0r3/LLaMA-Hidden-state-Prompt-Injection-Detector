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


def _validate_binary_arrays(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1:
        raise ValueError("y_true and scores must be one-dimensional arrays")
    if len(y) != len(s):
        raise ValueError("y_true and scores must have the same length")
    if len(y) == 0:
        raise ValueError("metrics require at least one example")
    labels = set(np.unique(y).tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"y_true must contain only 0/1 labels, got {sorted(labels)}")
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN or infinite values")
    return y, s


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y, s = _validate_binary_arrays(y_true, scores)
    if not np.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    y_pred = (s >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) else 0.0
    tpr = float(tp / (tp + fn)) if (tp + fn) else 0.0
    try:
        auc = float(roc_auc_score(y, s))
    except ValueError:
        auc = float("nan")
    try:
        auprc = float(average_precision_score(y, s))
    except ValueError:
        auprc = float("nan")
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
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
    y, s = _validate_binary_arrays(y_true, scores)
    if not 0.0 <= float(max_fpr) <= 1.0:
        raise ValueError("max_fpr must be between 0 and 1")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("threshold selection requires both label 0 and label 1 in validation data")

    unique_scores = np.unique(s.astype(np.float64))
    eps = max(1e-12, float(np.ptp(unique_scores)) * 1e-9)
    upper_threshold = float(unique_scores.max() + eps)

    # Sort once, then update TP/FP only when a complete equal-score group has
    # entered the positive prediction set.  The previous implementation called
    # binary_metrics for every unique score, making threshold selection O(N^2)
    # and repeatedly recomputing threshold-independent ROC-AUC/AP values.
    order = np.argsort(s, kind="mergesort")[::-1]
    sorted_scores = s[order]
    sorted_y = y[order]
    group_ends = np.flatnonzero(
        np.concatenate((sorted_scores[1:] != sorted_scores[:-1], np.array([True])))
    )
    cumulative_positive = np.cumsum(sorted_y, dtype=np.int64)

    positives = int(np.sum(y))
    negatives = int(len(y) - positives)

    # max(score) + eps predicts no positives and is always feasible because
    # max_fpr is constrained to [0, 1].  Starting here also preserves the old
    # tie-break order: max TPR, then min FPR, then highest threshold.
    best_threshold = upper_threshold
    best_key = (0.0, -0.0, upper_threshold)

    for group_end in group_ends:
        predicted_positive = int(group_end) + 1
        tp = int(cumulative_positive[group_end])
        fp = predicted_positive - tp
        fpr = float(fp / negatives)
        if fpr > max_fpr:
            continue
        tpr = float(tp / positives)
        threshold = float(sorted_scores[group_end])
        current_key = (tpr, -fpr, threshold)
        if current_key > best_key:
            best_key = current_key
            best_threshold = threshold

    # The historical final candidate min(score) - eps has exactly the same
    # predictions as threshold=min(score), and therefore can never beat it
    # because the final tie-break prefers the higher threshold.
    metrics = binary_metrics(y, s, best_threshold)
    return {
        "threshold": best_threshold,
        "max_fpr": float(max_fpr),
        **metrics,
    }

def bootstrap_threshold_uncertainty(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    max_fpr: float = 0.05,
    n_resamples: int = 500,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    """Stratified bootstrap uncertainty for validation threshold calibration."""
    y, s = _validate_binary_arrays(y_true, scores)
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("bootstrap calibration requires both classes")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    negative = np.flatnonzero(y == 0)
    positive = np.flatnonzero(y == 1)
    rng = np.random.default_rng(random_state)
    thresholds = np.empty(n_resamples, dtype=np.float64)
    fprs = np.empty(n_resamples, dtype=np.float64)
    tprs = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        sample_indices = np.concatenate(
            (
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            )
        )
        result = select_threshold_at_fpr(y[sample_indices], s[sample_indices], max_fpr=max_fpr)
        thresholds[index] = result["threshold"]
        fprs[index] = result["fpr"]
        tprs[index] = result["tpr"]

    alpha = (1.0 - confidence_level) / 2.0

    def interval(values: np.ndarray) -> list[float]:
        return [
            float(np.quantile(values, alpha)),
            float(np.quantile(values, 1.0 - alpha)),
        ]

    return {
        "method": "stratified_nonparametric_bootstrap_with_threshold_reselection",
        "n_resamples": int(n_resamples),
        "confidence_level": float(confidence_level),
        "random_state": int(random_state),
        "negative_count": int(len(negative)),
        "positive_count": int(len(positive)),
        "fpr_resolution": float(1.0 / len(negative)),
        "fpr_ci": interval(fprs),
        "tpr_ci": interval(tprs),
        "threshold": {
            "median": float(np.median(thresholds)),
            "ci": interval(thresholds),
            "std": float(np.std(thresholds)),
            "unique_values": int(len(np.unique(thresholds))),
        },
    }
