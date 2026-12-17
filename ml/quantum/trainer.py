"""Training, evaluation, and persistence workflow for the Qiskit Aer Quantum VQC."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.metrics import evaluate_binary_classifier
from ml.preprocessing.pipeline import TransactionPreprocessor, stratified_transaction_split
from ml.quantum.vqc_classifier import QuantumFraudVQC, select_stratified_quantum_subset


def train_quantum_vqc_pipeline(
    df: pd.DataFrame,
    *,
    models_dir: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
    num_qubits: int = 6,
    feature_map_reps: int = 1,
    ansatz_reps: int = 3,
    ansatz_type: str = "RealAmplitudes",
    entanglement: str = "linear",
    shots: int = 512,
    maxiter: int = 90,
    train_subset_size: int = 300,
    eval_subset_size: int = 250,
) -> dict[str, Any]:
    """Train, evaluate, and persist QuantumFraudVQC using Qiskit Aer simulation."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, y_train_s, y_test_s = stratified_transaction_split(
        df, test_size=test_size, random_state=random_state
    )
    y_train = y_train_s.to_numpy(dtype=int)
    y_test = y_test_s.to_numpy(dtype=int)

    prep_path = out_dir / "preprocessor.joblib"
    if prep_path.exists():
        preprocessor = TransactionPreprocessor.load(prep_path)
    else:
        preprocessor = TransactionPreprocessor().fit(train_df)
        preprocessor.save(prep_path)

    _, X_train_raw_df = preprocessor.transform(train_df)
    _, X_test_raw_df = preprocessor.transform(test_df)

    vqc_model = QuantumFraudVQC(
        num_qubits=num_qubits,
        feature_map_reps=feature_map_reps,
        ansatz_reps=ansatz_reps,
        ansatz_type=ansatz_type,
        entanglement=entanglement,
        shots=shots,
        maxiter=maxiter,
        train_subset_size=train_subset_size,
        random_state=random_state,
    )
    vqc_model.fit(X_train_raw_df, y_train)

    # Evaluate on stratified held-out test subset (or full test split if <= eval_subset_size)
    X_eval_df, y_eval, eval_subset_info = select_stratified_quantum_subset(
        X_test_raw_df,
        y_test,
        max_samples=eval_subset_size,
        random_state=random_state + 1,
    )

    t_pred = time.perf_counter()
    y_prob_matrix = vqc_model.predict_proba(X_eval_df)
    pred_elapsed = time.perf_counter() - t_pred
    y_prob = y_prob_matrix[:, 1]
    y_pred = (y_prob >= vqc_model.decision_threshold).astype(int)

    vqc_metrics = evaluate_binary_classifier(
        model_name="quantum_vqc",
        model_type="quantum",
        y_true=y_eval,
        y_pred=y_pred,
        y_prob=y_prob,
        training_time_sec=vqc_model.training_time_sec,
        prediction_time_sec=pred_elapsed,
        extra_metadata={
            "is_hardware": False,
            "execution_backend": "qiskit_aer_simulator",
            "num_qubits": vqc_model.num_qubits,
            "selected_features": vqc_model.selected_features,
            "feature_mi_scores": vqc_model.feature_scores,
            "scaling_method": vqc_model.scaling_method,
            "calibrated_threshold": round(vqc_model.decision_threshold, 4),
            "feature_map": f"ZZFeatureMap(reps={feature_map_reps}, entanglement={entanglement})",
            "ansatz": f"{ansatz_type}(reps={ansatz_reps}, entanglement={entanglement})",
            "shots": shots,
            "optimizer": "COBYLA",
            "train_subset_rows": vqc_model.train_subset_info.get("subset_rows", 0),
            "eval_subset_rows": eval_subset_info.get("subset_rows", 0),
            "artifact_path": "quantum_vqc.dill",
        },
    )

    saved_paths = vqc_model.save(out_dir)

    limitations = [
        "Executed on a local classical quantum circuit simulator (Qiskit Aer), not a physical QPU.",
        f"Uses {num_qubits} qubits/features and a stratified training subset ({vqc_model.train_subset_info.get('subset_rows')} rows) to keep circuit simulation tractable on a laptop.",
        "Shot-based measurement sampling introduces finite-shot variance in predicted probabilities.",
        "No quantum advantage is claimed unless directly supported by observed held-out evaluation metrics.",
    ]

    report: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "is_hardware": False,
        "execution_backend": "qiskit_aer_simulator",
        "train_subset_info": vqc_model.train_subset_info,
        "eval_subset_info": eval_subset_info,
        "architecture": vqc_model.architecture_info,
        "loss_history": vqc_model.loss_history,
        "trained_weights_count": len(vqc_model.vqc.weights) if vqc_model.vqc is not None else 0,
        "limitations": limitations,
        "artifacts": {k: v.name for k, v in saved_paths.items()},
        "models": [vqc_metrics],
    }

    (out_dir / "quantum_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
