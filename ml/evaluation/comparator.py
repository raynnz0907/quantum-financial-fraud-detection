"""Classical vs. Quantum model performance comparison utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_model_comparison(models_dir: str | Path) -> dict[str, Any]:
    """Load classical and quantum metric reports and compute side-by-side comparisons."""
    base = Path(models_dir)
    classical_path = base / "classical_metrics.json"
    quantum_path = base / "quantum_metrics.json"

    classical_models: list[dict[str, Any]] = []
    quantum_models: list[dict[str, Any]] = []
    trained_at: str | None = None
    quantum_details: dict[str, Any] | None = None

    if classical_path.exists():
        c_data = json.loads(classical_path.read_text(encoding="utf-8"))
        classical_models = list(c_data.get("models", []))
        trained_at = c_data.get("trained_at")

    if quantum_path.exists():
        q_data = json.loads(quantum_path.read_text(encoding="utf-8"))
        quantum_models = list(q_data.get("models", []))
        trained_at = q_data.get("trained_at") or trained_at
        quantum_details = {
            "is_hardware": q_data.get("is_hardware", False),
            "execution_backend": q_data.get("execution_backend", "qiskit_aer_simulator"),
            "train_subset_info": q_data.get("train_subset_info", {}),
            "eval_subset_info": q_data.get("eval_subset_info", {}),
            "architecture": q_data.get("architecture", {}),
            "loss_history": q_data.get("loss_history", []),
            "limitations": q_data.get("limitations", []),
        }

    all_models = classical_models + quantum_models
    supervised_classical = [m for m in classical_models if m.get("model_type") == "classical"]

    comparison_summary: dict[str, Any] = {
        "has_classical": len(supervised_classical) > 0,
        "has_quantum": len(quantum_models) > 0,
    }

    if supervised_classical and quantum_models:
        q_model = quantum_models[0]
        # Select best classical baseline by PR-AUC (primary metric for imbalanced fraud), tie-break F1
        best_classical = max(
            supervised_classical,
            key=lambda m: (
                float(m.get("pr_auc") or 0.0),
                float(m.get("f1_score") or 0.0),
                float(m.get("recall") or 0.0),
            ),
        )

        acc_delta = round(float(q_model["accuracy"]) - float(best_classical["accuracy"]), 4)
        prec_delta = round(float(q_model["precision"]) - float(best_classical["precision"]), 4)
        rec_delta = round(float(q_model["recall"]) - float(best_classical["recall"]), 4)
        f1_delta = round(float(q_model["f1_score"]) - float(best_classical["f1_score"]), 4)
        pr_auc_delta = round(
            float(q_model.get("pr_auc") or 0.0) - float(best_classical.get("pr_auc") or 0.0),
            4,
        )
        roc_auc_delta = round(
            float(q_model.get("roc_auc") or 0.0) - float(best_classical.get("roc_auc") or 0.0),
            4,
        )
        train_time_ratio = round(
            float(q_model["training_time_sec"]) / max(float(best_classical["training_time_sec"]), 1e-4),
            2,
        )

        quantum_outperforms_pr_auc = pr_auc_delta > 0
        quantum_outperforms_f1 = f1_delta > 0

        if quantum_outperforms_pr_auc and quantum_outperforms_f1:
            verdict = (
                f"In this experiment, simulated Quantum VQC outperformed {best_classical['model_name']} "
                f"on PR-AUC ({pr_auc_delta:+.4f}) and F1 ({f1_delta:+.4f}), though on a smaller stratified subset "
                f"and at {train_time_ratio}x classical training time."
            )
        else:
            verdict = (
                f"Classical baseline ({best_classical['model_name']}) matched or outperformed the simulated "
                f"Quantum VQC (F1 delta: {f1_delta:+.4f}, PR-AUC delta: {pr_auc_delta:+.4f}), reflecting expected "
                f"classical tree-model strength on tabular transaction features and low-qubit simulation constraints."
            )

        comparison_summary.update(
            {
                "best_classical_model": best_classical["model_name"],
                "quantum_model": q_model["model_name"],
                "deltas_quantum_minus_best_classical": {
                    "accuracy": acc_delta,
                    "precision": prec_delta,
                    "recall": rec_delta,
                    "f1_score": f1_delta,
                    "roc_auc": roc_auc_delta,
                    "pr_auc": pr_auc_delta,
                },
                "quantum_to_classical_train_time_ratio": train_time_ratio,
                "quantum_advantage_observed": bool(quantum_outperforms_pr_auc and quantum_outperforms_f1),
                "experimental_verdict": verdict,
                "simulation_disclaimer": (
                    "Quantum VQC metrics were measured using Qiskit Aer classical simulation, not physical quantum hardware."
                ),
            }
        )

    return {
        "trained": len(all_models) > 0,
        "trained_at": trained_at,
        "quantum_status": "qiskit_aer_simulator" if quantum_models else "not_trained",
        "models": all_models,
        "comparison_summary": comparison_summary,
        "quantum_details": quantum_details,
    }
