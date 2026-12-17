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


def build_classical_vs_quantum_comparison(
    classical_models: list[dict[str, Any]],
    quantum_models: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build an honest side-by-side benchmark comparing classical and quantum models."""
    supervised_classical = [m for m in classical_models if m.get("model_type") == "classical"]
    quantum_primary = quantum_models[0] if quantum_models else None

    comparison_rows: list[dict[str, Any]] = []
    for entry in [*classical_models, *quantum_models]:
        comparison_rows.append(
            {
                "model_name": entry.get("model_name"),
                "model_type": entry.get("model_type"),
                "accuracy": entry.get("accuracy"),
                "precision": entry.get("precision"),
                "recall": entry.get("recall"),
                "f1_score": entry.get("f1_score"),
                "roc_auc": entry.get("roc_auc"),
                "pr_auc": entry.get("pr_auc"),
                "training_time_sec": entry.get("training_time_sec"),
                "prediction_time_sec": entry.get("prediction_time_sec"),
            }
        )

    best_classical: dict[str, Any] | None = None
    if supervised_classical:
        best_classical = max(
            supervised_classical,
            key=lambda m: (
                float(m.get("pr_auc") or 0.0),
                float(m.get("recall") or 0.0),
                float(m.get("f1_score") or 0.0),
            ),
        )

    deltas_vs_best_classical: dict[str, float | None] = {}
    quantum_advantage_observed = False
    summary_note = "Train both classical baselines and VQC to compare performance."

    if best_classical is not None and quantum_primary is not None:
        for metric_key in (
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "pr_auc",
            "training_time_sec",
            "prediction_time_sec",
        ):
            q_val = quantum_primary.get(metric_key)
            c_val = best_classical.get(metric_key)
            if q_val is not None and c_val is not None:
                deltas_vs_best_classical[metric_key] = round(float(q_val) - float(c_val), 4)
            else:
                deltas_vs_best_classical[metric_key] = None

        q_pr = float(quantum_primary.get("pr_auc") or 0.0)
        c_pr = float(best_classical.get("pr_auc") or 0.0)
        q_rec = float(quantum_primary.get("recall") or 0.0)
        c_rec = float(best_classical.get("recall") or 0.0)
        quantum_advantage_observed = (q_pr > c_pr) and (q_rec >= c_rec)
        if quantum_advantage_observed:
            summary_note = (
                f"Simulated VQC exceeded best classical baseline ({best_classical.get('model_name')}) "
                f"on PR-AUC ({q_pr:.4f} vs {c_pr:.4f}) while maintaining recall ({q_rec:.4f} vs {c_rec:.4f}) "
                "on the current test split; results reflect Qiskit Aer simulation on selected features."
            )
        else:
            summary_note = (
                f"Classical baseline ({best_classical.get('model_name')}) matched or outperformed simulated VQC "
                f"(PR-AUC {c_pr:.4f} vs {q_pr:.4f}, Recall {c_rec:.4f} vs {q_rec:.4f}); "
                "no quantum advantage observed on this dataset split."
            )

    return {
        "best_classical_model": best_classical.get("model_name") if best_classical else None,
        "quantum_model": quantum_primary.get("model_name") if quantum_primary else None,
        "quantum_advantage_observed": quantum_advantage_observed,
        "deltas_vs_best_classical": deltas_vs_best_classical,
        "comparison_table": comparison_rows,
        "summary_note": summary_note,
    }
