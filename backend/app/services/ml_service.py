"""Service layer for training, persisting, and querying ML and anomaly detection models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.database.models import ModelPrediction, Transaction
from ml.classical.trainer import (
    load_saved_classical_suite,
    train_classical_and_anomaly_suite,
)
from ml.quantum.trainer import (
    compare_classical_and_quantum_models,
    score_transactions_with_quantum,
    train_quantum_vqc_pipeline,
)

logger = get_logger(__name__)


def _transactions_to_dataframe(db: Session) -> pd.DataFrame:
    rows = db.scalars(select(Transaction).order_by(Transaction.timestamp.asc(), Transaction.id.asc())).all()
    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(
        [
            {
                "transaction_id": tx.transaction_id,
                "sender_account_id": tx.sender_account_id,
                "receiver_account_id": tx.receiver_account_id,
                "amount": tx.amount,
                "transaction_type": tx.transaction_type,
                "timestamp": tx.timestamp,
                "status": tx.status,
                "is_fraud_label": tx.is_fraud_label,
                "old_balance_orig": tx.old_balance_orig,
                "new_balance_orig": tx.new_balance_orig,
                "old_balance_dest": tx.old_balance_dest,
                "new_balance_dest": tx.new_balance_dest,
                "is_synthetic": tx.is_synthetic,
            }
            for tx in rows
        ]
    )


def _persist_classical_predictions(db: Session, df: pd.DataFrame, models_dir: Path) -> int:
    """Score all stored transactions using saved classical & anomaly models and persist to SQLite."""
    suite = load_saved_classical_suite(models_dir)
    preprocessor = suite["preprocessor"]
    anomaly_detector = suite["anomaly_detector"]
    models = suite["models"]

    X_scaled_df, X_unscaled_df = preprocessor.transform(df)
    X_scaled = X_scaled_df.to_numpy(dtype=float)
    X_raw = X_unscaled_df.to_numpy(dtype=float)
    tx_ids = df["transaction_id"].astype(str).tolist()

    target_model_names = list(models.keys()) + ["isolation_forest"]
    db.execute(delete(ModelPrediction).where(ModelPrediction.model_name.in_(target_model_names)))

    records: list[ModelPrediction] = []
    for model_name, estimator in models.items():
        X_input = X_scaled if model_name == "logistic_regression" else X_raw
        probs = estimator.predict_proba(X_input)[:, 1]
        preds = (probs >= 0.5).astype(int)
        for tx_id, prob, pred in zip(tx_ids, probs, preds):
            records.append(
                ModelPrediction(
                    transaction_id=tx_id,
                    model_name=model_name,
                    model_type="classical",
                    predicted_label=int(pred),
                    probability_score=round(float(prob), 4),
                    execution_backend="cpu_scikit_learn" if model_name != "xgboost" else "cpu_xgboost",
                )
            )

    anom_results = anomaly_detector.score_transactions(df)
    for tx_id, res in zip(tx_ids, anom_results):
        records.append(
            ModelPrediction(
                transaction_id=tx_id,
                model_name="isolation_forest",
                model_type="anomaly",
                predicted_label=1 if res.is_anomaly else 0,
                anomaly_score=res.anomaly_score,
                execution_backend="cpu_scikit_learn",
                metadata_json={
                    "reasons": res.reasons,
                    "top_deviating_features": res.top_deviating_features,
                },
            )
        )

    db.add_all(records)
    db.commit()
    return len(records)


def _persist_quantum_predictions(db: Session, df: pd.DataFrame, models_dir: Path) -> int:
    """Score all stored transactions using the saved VQC model and persist to database."""
    scored = score_transactions_with_quantum(df, models_dir)
    tx_ids = df["transaction_id"].astype(str).tolist()

    db.execute(delete(ModelPrediction).where(ModelPrediction.model_name == "vqc_quantum"))

    records: list[ModelPrediction] = []
    for tx_id, prob, pred in zip(tx_ids, scored["probabilities"], scored["predictions"]):
        records.append(
            ModelPrediction(
                transaction_id=tx_id,
                model_name="vqc_quantum",
                model_type="quantum",
                predicted_label=int(pred),
                probability_score=round(float(prob), 4),
                execution_backend=str(scored["execution_backend"]),
                metadata_json={
                    "n_qubits": int(scored["n_qubits"]),
                    "selected_features": list(scored["selected_features"]),
                    "shots": int(scored["shots"]),
                    "physical_hardware_required": False,
                },
            )
        )

    db.add_all(records)
    db.commit()
    return len(records)


def train_classical_models_from_db(
    db: Session,
    *,
    test_size: float = 0.2,
    tune_hyperparameters: bool = True,
    anomaly_threshold: float | None = None,
    include_quantum: bool = False,
    quantum_qubits: int | None = None,
    quantum_subset_size: int | None = None,
    quantum_maxiter: int = 60,
) -> dict[str, Any]:
    """Train classical ML + Isolation Forest suite (and optionally VQC) on stored transactions."""
    settings = get_settings()
    df = _transactions_to_dataframe(db)
    if df.empty:
        raise ValueError("No transactions found in the database. Upload or load a dataset first.")

    thresh = settings.anomaly_threshold if anomaly_threshold is None else anomaly_threshold
    report = train_classical_and_anomaly_suite(
        df,
        models_dir=settings.models_dir,
        test_size=test_size,
        tune_hyperparameters=tune_hyperparameters,
        anomaly_threshold=thresh,
    )
    persisted_count = _persist_classical_predictions(db, df, settings.models_dir)

    if include_quantum:
        q_report = train_quantum_vqc_pipeline(
            df,
            models_dir=settings.models_dir,
            n_qubits=settings.quantum_max_qubits if quantum_qubits is None else quantum_qubits,
            subset_size=settings.quantum_subset_size if quantum_subset_size is None else quantum_subset_size,
            test_size=test_size,
            maxiter=quantum_maxiter,
        )
        persisted_count += _persist_quantum_predictions(db, df, settings.models_dir)
        report["models"].extend(q_report.get("models", []))

    report["predictions_persisted"] = persisted_count
    logger.info(
        "Trained ML suite (%d train / %d test rows, include_quantum=%s, %d predictions persisted).",
        report["train_rows"],
        report["test_rows"],
        include_quantum,
        persisted_count,
    )
    return report


def train_quantum_model_from_db(
    db: Session,
    *,
    test_size: float = 0.2,
    n_qubits: int | None = None,
    subset_size: int | None = None,
    maxiter: int = 60,
    shots: int = 1024,
    optimizer_name: str = "COBYLA",
    selection_method: str = "curated",
) -> dict[str, Any]:
    """Train the Qiskit Aer VQC model on stored transactions and persist predictions."""
    settings = get_settings()
    df = _transactions_to_dataframe(db)
    if df.empty:
        raise ValueError("No transactions found in the database. Upload or load a dataset first.")

    report = train_quantum_vqc_pipeline(
        df,
        models_dir=settings.models_dir,
        n_qubits=settings.quantum_max_qubits if n_qubits is None else n_qubits,
        subset_size=settings.quantum_subset_size if subset_size is None else subset_size,
        test_size=test_size,
        maxiter=maxiter,
        shots=shots,
        optimizer_name=optimizer_name,  # type: ignore[arg-type]
        selection_method=selection_method,  # type: ignore[arg-type]
    )
    persisted_count = _persist_quantum_predictions(db, df, settings.models_dir)
    report["predictions_persisted"] = persisted_count
    logger.info(
        "Trained VQC on Qiskit Aer (%d qubits, %d subset / %d test rows, %d predictions persisted).",
        report["n_qubits"],
        report["quantum_subset_rows"],
        report["test_rows"],
        persisted_count,
    )
    return report


def get_saved_model_performance() -> dict[str, Any]:
    """Load persisted model performance metrics and comparison summary from disk."""
    settings = get_settings()
    classical_path = settings.models_dir / "classical_metrics.json"
    quantum_path = settings.models_dir / "quantum_metrics.json"

    models: list[dict[str, Any]] = []
    trained_at: str | None = None
    if classical_path.exists():
        c_data = json.loads(classical_path.read_text(encoding="utf-8"))
        models.extend(c_data.get("models", []))
        trained_at = c_data.get("trained_at")

    quantum_status = "pending_milestone_3"
    quantum_details: dict[str, Any] | None = None
    if quantum_path.exists():
        q_data = json.loads(quantum_path.read_text(encoding="utf-8"))
        models.extend(q_data.get("models", []))
        quantum_status = str(q_data.get("execution_backend", "qiskit_aer_simulator"))
        trained_at = q_data.get("trained_at") or trained_at
        quantum_details = {
            "execution_backend": q_data.get("execution_backend"),
            "physical_hardware_required": q_data.get("physical_hardware_required", False),
            "n_qubits": q_data.get("n_qubits"),
            "selected_features": q_data.get("selected_features", []),
            "quantum_subset_rows": q_data.get("quantum_subset_rows"),
            "subset_fraud_count": q_data.get("subset_fraud_count"),
            "circuit_info": q_data.get("circuit_info", {}),
            "loss_history": q_data.get("loss_history", []),
            "limitations": q_data.get("limitations", []),
        }

    comparison_summary = compare_classical_and_quantum_models(settings.models_dir) if models else None

    return {
        "trained": len(models) > 0,
        "trained_at": trained_at,
        "models": models,
        "quantum_status": quantum_status,
        "quantum_details": quantum_details,
        "comparison_summary": comparison_summary,
    }
