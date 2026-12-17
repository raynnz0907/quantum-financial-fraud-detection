"""Service layer for training, persisting, and querying Classical, Anomaly, and Quantum ML models."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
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
from ml.evaluation.comparator import build_model_comparison
from ml.preprocessing.pipeline import TransactionPreprocessor
from ml.quantum.trainer import train_quantum_vqc_pipeline
from ml.quantum.vqc_classifier import QuantumFraudVQC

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
    """Score stored transactions using saved classical & anomaly models and persist to SQLite."""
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


def _persist_quantum_predictions(
    db: Session,
    df: pd.DataFrame,
    models_dir: Path,
    *,
    max_score_rows: int = 1000,
) -> int:
    """Score transactions using the persisted Qiskit Aer VQC and store predictions in SQLite."""
    preprocessor = TransactionPreprocessor.load(models_dir / "preprocessor.joblib")
    vqc_model = QuantumFraudVQC.load(models_dir)

    score_df = df
    if len(df) > max_score_rows:
        # Score labeled fraud rows + a representative sample of remaining rows for tractable simulation
        labeled_fraud = df.loc[df["is_fraud_label"] == 1]
        others = df.loc[df["is_fraud_label"] != 1]
        n_fraud = min(len(labeled_fraud), max_score_rows // 2)
        fraud_part = (
            labeled_fraud.sample(n=n_fraud, random_state=42)
            if len(labeled_fraud) > n_fraud
            else labeled_fraud
        )
        n_other = max_score_rows - len(fraud_part)
        other_part = others.sample(n=n_other, random_state=42) if len(others) > n_other else others
        score_df = pd.concat([fraud_part, other_part], ignore_index=True)

    _, X_unscaled_df = preprocessor.transform(score_df)
    probs = vqc_model.predict_proba(X_unscaled_df)[:, 1]
    preds = (probs >= vqc_model.decision_threshold).astype(int)
    tx_ids = score_df["transaction_id"].astype(str).tolist()

    db.execute(delete(ModelPrediction).where(ModelPrediction.model_name == "quantum_vqc"))
    records = [
        ModelPrediction(
            transaction_id=tx_id,
            model_name="quantum_vqc",
            model_type="quantum",
            predicted_label=int(pred),
            probability_score=round(float(prob), 4),
            execution_backend="qiskit_aer_simulator",
            metadata_json={
                "is_hardware": False,
                "num_qubits": vqc_model.num_qubits,
                "shots": vqc_model.shots,
                "calibrated_threshold": round(vqc_model.decision_threshold, 4),
                "selected_features": vqc_model.selected_features,
            },
        )
        for tx_id, prob, pred in zip(tx_ids, probs, preds)
    ]
    db.add_all(records)
    db.commit()
    return len(records)


def train_models_from_db(
    db: Session,
    *,
    test_size: float = 0.2,
    tune_hyperparameters: bool = True,
    anomaly_threshold: float | None = None,
    include_classical: bool = True,
    include_quantum: bool = True,
    quantum_qubits: int = 6,
    quantum_subset_size: int = 300,
    quantum_eval_subset_size: int = 250,
    quantum_shots: int = 512,
    quantum_maxiter: int = 90,
    quantum_entanglement: str = "linear",
    quantum_ansatz_reps: int = 3,
    quantum_ansatz_type: str = "RealAmplitudes",
) -> dict[str, Any]:
    """Train classical + anomaly and/or quantum VQC models on ingested transactions."""
    settings = get_settings()
    df = _transactions_to_dataframe(db)
    if df.empty:
        raise ValueError("No transactions found in the database. Upload or import a dataset first.")

    thresh = settings.anomaly_threshold if anomaly_threshold is None else anomaly_threshold

    classical_persisted = 0
    quantum_persisted = 0
    all_models: list[dict[str, Any]] = []
    report_meta: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": 0,
        "test_rows": 0,
        "train_fraud_count": 0,
        "test_fraud_count": 0,
        "feature_count": 0,
        "feature_names": [],
    }

    if include_classical:
        c_report = train_classical_and_anomaly_suite(
            df,
            models_dir=settings.models_dir,
            test_size=test_size,
            tune_hyperparameters=tune_hyperparameters,
            anomaly_threshold=thresh,
        )
        classical_persisted = _persist_classical_predictions(db, df, settings.models_dir)
        all_models.extend(c_report["models"])
        report_meta.update(
            {
                "trained_at": c_report["trained_at"],
                "train_rows": c_report["train_rows"],
                "test_rows": c_report["test_rows"],
                "train_fraud_count": c_report["train_fraud_count"],
                "test_fraud_count": c_report["test_fraud_count"],
                "feature_count": c_report["feature_count"],
                "feature_names": c_report["feature_names"],
            }
        )

    quantum_details: dict[str, Any] | None = None
    if include_quantum:
        q_report = train_quantum_vqc_pipeline(
            df,
            models_dir=settings.models_dir,
            test_size=test_size,
            num_qubits=quantum_qubits,
            ansatz_reps=quantum_ansatz_reps,
            ansatz_type=quantum_ansatz_type,
            entanglement=quantum_entanglement,
            shots=quantum_shots,
            maxiter=quantum_maxiter,
            train_subset_size=quantum_subset_size,
            eval_subset_size=quantum_eval_subset_size,
        )
        quantum_persisted = _persist_quantum_predictions(db, df, settings.models_dir)
        all_models.extend(q_report["models"])
        quantum_details = {
            "is_hardware": q_report["is_hardware"],
            "execution_backend": q_report["execution_backend"],
            "train_subset_info": q_report["train_subset_info"],
            "eval_subset_info": q_report["eval_subset_info"],
            "architecture": q_report["architecture"],
            "loss_history": q_report["loss_history"],
            "limitations": q_report["limitations"],
        }
        if not include_classical:
            prep = TransactionPreprocessor.load(settings.models_dir / "preprocessor.joblib")
            report_meta.update(
                {
                    "trained_at": q_report["trained_at"],
                    "train_rows": int(q_report["train_subset_info"].get("original_rows", 0)),
                    "test_rows": int(q_report["eval_subset_info"].get("original_rows", 0)),
                    "train_fraud_count": int(q_report["train_subset_info"].get("fraud_rows", 0)),
                    "test_fraud_count": int(q_report["eval_subset_info"].get("fraud_rows", 0)),
                    "feature_count": len(prep.feature_names),
                    "feature_names": prep.feature_names,
                }
            )

    logger.info(
        "Training complete: classical_preds=%d, quantum_preds=%d",
        classical_persisted,
        quantum_persisted,
    )
    return {
        **report_meta,
        "predictions_persisted": classical_persisted + quantum_persisted,
        "quantum_predictions_persisted": quantum_persisted,
        "models": all_models,
        "quantum_details": quantum_details,
    }


def train_classical_models_from_db(
    db: Session,
    *,
    test_size: float = 0.2,
    tune_hyperparameters: bool = True,
    anomaly_threshold: float | None = None,
) -> dict[str, Any]:
    """Backward-compatible helper for classical + anomaly training."""
    return train_models_from_db(
        db,
        test_size=test_size,
        tune_hyperparameters=tune_hyperparameters,
        anomaly_threshold=anomaly_threshold,
        include_classical=True,
        include_quantum=False,
    )


def get_saved_model_performance() -> dict[str, Any]:
    """Load persisted classical + quantum evaluation metrics and comparison summary."""
    settings = get_settings()
    return build_model_comparison(settings.models_dir)


def get_quantum_circuit_details() -> dict[str, Any]:
    """Return persisted Quantum VQC circuit architecture, loss history, and simulator details."""
    settings = get_settings()
    quantum_path = settings.models_dir / "quantum_metrics.json"
    if not quantum_path.exists():
        return {"trained": False}

    q_data = json.loads(quantum_path.read_text(encoding="utf-8"))
    models = q_data.get("models", [])
    return {
        "trained": True,
        "trained_at": q_data.get("trained_at"),
        "is_hardware": q_data.get("is_hardware", False),
        "execution_backend": q_data.get("execution_backend", "qiskit_aer_simulator"),
        "architecture": q_data.get("architecture", {}),
        "loss_history": q_data.get("loss_history", []),
        "train_subset_info": q_data.get("train_subset_info", {}),
        "eval_subset_info": q_data.get("eval_subset_info", {}),
        "limitations": q_data.get("limitations", []),
        "metrics": models[0] if models else None,
    }
