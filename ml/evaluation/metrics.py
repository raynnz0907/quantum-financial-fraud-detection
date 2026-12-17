"""Unified binary classification evaluation metrics for classical and quantum models."""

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


def evaluate_binary_classifier(
    *,
    model_name: str,
    model_type: str,
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray | list[float] | None,
    training_time_sec: float,
    prediction_time_sec: float,
    cv_metrics: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute standard imbalanced fraud detection metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    roc_auc: float | None = None
    pr_auc: float | None = None
    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=float)
        if len(np.unique(y_true_arr)) >= 2:
            roc_auc = round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4)
        if int(np.sum(y_true_arr == 1)) > 0:
            pr_auc = round(float(average_precision_score(y_true_arr, y_prob_arr)), 4)

    result: dict[str, Any] = {
        "model_name": model_name,
        "model_type": model_type,
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "support_positive": int(np.sum(y_true_arr == 1)),
        "support_negative": int(np.sum(y_true_arr == 0)),
        "training_time_sec": round(float(training_time_sec), 4),
        "prediction_time_sec": round(float(prediction_time_sec), 4),
        "cv_metrics": cv_metrics or {},
        "metadata": extra_metadata or {},
    }
    return result
