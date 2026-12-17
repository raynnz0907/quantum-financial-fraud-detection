"""Quantum ML training, persistence, prediction, and classical comparison pipeline."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from ml.evaluation.metrics import (
    build_classical_vs_quantum_comparison,
    evaluate_binary_classifier,
)
from ml.preprocessing.pipeline import TransactionPreprocessor, stratified_transaction_split
from ml.quantum.encoding import QuantumFeatureEncoder
from ml.quantum.vqc_model import (
    QuantumCircuitConfig,
    QuantumFraudVQC,
    select_stratified_quantum_subset,
)

QUANTUM_SIMULATION_LIMITATIONS: list[str] = [
    "Executed on the local Qiskit Aer classical simulator (SamplerV2), not physical quantum hardware.",
    "Feature dimensionality is compressed to 4-6 engineered features to match tractable qubit counts.",
    "Training uses a stratified subset of transactions because variational circuit evaluations scale on CPU.",
    "Quantum advantage is not assumed and is reported strictly from measured test-split metrics.",
]


def train_quantum_vqc_pipeline(
    df: pd.DataFrame,
    *,
    models_dir: str | Path,
    n_qubits: int = 4,
    subset_size: int = 200,
    max_eval_rows: int = 500,
    balance_training_subset: bool = True,
    test_size: float = 0.2,
    random_state: int = 42,
    feature_map_reps: int = 2,
    ansatz_reps: int = 2,
    entanglement: str = "linear",
    optimizer_name: Literal["COBYLA", "SPSA"] = "COBYLA",
    maxiter: int = 60,
    shots: int = 1024,
    selection_method: Literal["curated", "mutual_info"] = "curated",
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a Qiskit Aer VQC without data leakage and persist artifacts."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, y_train_s, y_test_s = stratified_transaction_split(
        df, test_size=test_size, random_state=random_state
    )
    y_train = y_train_s.to_numpy(dtype=int)
    y_test = y_test_s.to_numpy(dtype=int)

    # Fit preprocessor strictly on the training split
    preprocessor = TransactionPreprocessor()
    X_train_scaled_df, _ = preprocessor.fit_transform(train_df)
    X_test_scaled_df, _ = preprocessor.transform(test_df)

    # Select class-balanced stratified subset indices on training partition for VQC imbalance handling
    idx_array = np.arange(len(train_df)).reshape(-1, 1)
    sub_idx_mat, y_sub, subset_info = select_stratified_quantum_subset(
        idx_array,
        y_train,
        max_samples=subset_size,
        balance_classes=balance_training_subset,
        random_state=random_state,
    )
    sub_indices = sub_idx_mat.ravel().astype(int)
    X_sub_df = X_train_scaled_df.iloc[sub_indices].reset_index(drop=True)

    # Fit feature selection & angle scaling strictly on the quantum training subset
    encoder = QuantumFeatureEncoder(
        n_qubits=n_qubits,
        feature_names=feature_names,
        selection_method=selection_method,
        random_state=random_state,
    )
    X_train_angles = encoder.fit_transform(X_sub_df, y_sub)
    X_test_angles_full = encoder.transform(X_test_scaled_df)

    # Cap Aer simulation evaluation on very large test splits via stratified subsampling
    test_idx_array = np.arange(len(test_df)).reshape(-1, 1)
    eval_idx_mat, y_eval, eval_subset_info = select_stratified_quantum_subset(
        test_idx_array, y_test, max_samples=max_eval_rows, random_state=random_state + 1
    )
    eval_indices = eval_idx_mat.ravel().astype(int)
    X_eval_angles = X_test_angles_full[eval_indices]

    config = QuantumCircuitConfig(
        n_qubits=n_qubits,
        feature_map_reps=feature_map_reps,
        ansatz_reps=ansatz_reps,
        entanglement=entanglement,
        optimizer_name=optimizer_name,
        maxiter=maxiter,
        shots=shots,
        seed=random_state,
    )
    vqc_model = QuantumFraudVQC(config=config)
    vqc_model.fit(X_train_angles, y_sub)

    t_pred = time.perf_counter()
    y_prob = vqc_model.predict_proba(X_eval_angles)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    pred_elapsed = time.perf_counter() - t_pred

    vqc_artifacts = vqc_model.save(out_dir, prefix="vqc_quantum")
    encoder_path = encoder.save(out_dir / "quantum_encoder.joblib")
    prep_path = preprocessor.save(out_dir / "quantum_preprocessor.joblib")

    eval_metrics = evaluate_binary_classifier(
        model_name="vqc_quantum",
        model_type="quantum",
        y_true=y_eval,
        y_pred=y_pred,
        y_prob=y_prob,
        training_time_sec=vqc_model.training_time_sec,
        prediction_time_sec=pred_elapsed,
        extra_metadata={
            "execution_backend": QuantumFraudVQC.EXECUTION_BACKEND,
            "physical_hardware_required": False,
            "n_qubits": n_qubits,
            "selected_features": encoder.selected_features,
            "selection_method": selection_method,
            "subset_rows": subset_info["subset_rows"],
            "eval_rows": int(len(y_eval)),
            "full_test_rows": int(len(y_test)),
            "shots": shots,
            "optimizer": optimizer_name,
            "maxiter": maxiter,
            "artifact_path": vqc_artifacts["vqc_artifact"],
        },
    )

    report: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "execution_backend": QuantumFraudVQC.EXECUTION_BACKEND,
        "physical_hardware_required": False,
        "train_rows": int(len(train_df)),
        "quantum_subset_rows": int(subset_info["subset_rows"]),
        "test_rows": int(len(y_eval)),
        "full_test_rows": int(len(y_test)),
        "subset_fraud_count": int(subset_info["subset_positive_count"]),
        "test_fraud_count": int(np.sum(y_eval == 1)),
        "n_qubits": int(n_qubits),
        "selected_features": list(encoder.selected_features),
        "encoder_metadata": encoder.metadata(),
        "subset_info": subset_info,
        "eval_subset_info": eval_subset_info,
        "circuit_info": vqc_model.circuit_info,
        "loss_history": vqc_model.loss_history,
        "limitations": list(QUANTUM_SIMULATION_LIMITATIONS),
        "artifacts": {
            "preprocessor": prep_path.name,
            "encoder": encoder_path.name,
            **vqc_artifacts,
        },
        "models": [eval_metrics],
    }

    classical_path = out_dir / "classical_metrics.json"
    if classical_path.exists():
        c_data = json.loads(classical_path.read_text(encoding="utf-8"))
        report["comparison"] = build_classical_vs_quantum_comparison(
            c_data.get("models", []),
            report["models"],
        )

    (out_dir / "quantum_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_saved_quantum_suite(models_dir: str | Path) -> dict[str, Any]:
    """Load persisted quantum preprocessor, angle encoder, VQC model, and metrics report."""
    base = Path(models_dir)
    metrics_path = base / "quantum_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError("No trained quantum VQC model found. Run quantum training first.")

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    preprocessor = TransactionPreprocessor.load(base / "quantum_preprocessor.joblib")
    encoder = QuantumFeatureEncoder.load(base / "quantum_encoder.joblib")
    vqc_model = QuantumFraudVQC.load(base, prefix="vqc_quantum")
    return {
        "preprocessor": preprocessor,
        "encoder": encoder,
        "vqc_model": vqc_model,
        "report": report,
    }


def score_transactions_with_quantum(
    df: pd.DataFrame,
    models_dir: str | Path,
) -> dict[str, Any]:
    """Run saved VQC inference on a transaction dataframe."""
    suite = load_saved_quantum_suite(models_dir)
    X_scaled_df, _ = suite["preprocessor"].transform(df)
    X_angles = suite["encoder"].transform(X_scaled_df)

    t0 = time.perf_counter()
    probs = suite["vqc_model"].predict_proba(X_angles)[:, 1]
    preds = (probs >= 0.5).astype(int)
    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "probabilities": probs,
        "predictions": preds,
        "prediction_time_sec": elapsed,
        "n_qubits": suite["encoder"].n_qubits,
        "selected_features": suite["encoder"].selected_features,
        "shots": suite["vqc_model"].config.shots,
        "execution_backend": QuantumFraudVQC.EXECUTION_BACKEND,
    }


def compare_classical_and_quantum_models(models_dir: str | Path) -> dict[str, Any] | None:
    """Load saved classical and quantum reports and build a unified comparison."""
    base = Path(models_dir)
    classical_path = base / "classical_metrics.json"
    quantum_path = base / "quantum_metrics.json"
    if not classical_path.exists() and not quantum_path.exists():
        return None

    c_models = (
        json.loads(classical_path.read_text(encoding="utf-8")).get("models", [])
        if classical_path.exists()
        else []
    )
    q_models = (
        json.loads(quantum_path.read_text(encoding="utf-8")).get("models", [])
        if quantum_path.exists()
        else []
    )
    return build_classical_vs_quantum_comparison(c_models, q_models)
