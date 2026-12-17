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


def train_classical_models_from_db(
    db: Session,
    *,
    test_size: float = 0.2,
    tune_hyperparameters: bool = True,
    anomaly_threshold: float | None = None,
) -> dict[str, Any]:
    """Train classical ML + Isolation Forest suite on ingested transactions and save artifacts."""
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
    report["predictions_persisted"] = persisted_count
    logger.info(
        "Trained classical + anomaly suite (%d train / %d test rows, %d predictions persisted).",
        report["train_rows"],
        report["test_rows"],
        persisted_count,
    )
    return report


def get_saved_model_performance() -> dict[str, Any]:
    """Load persisted model performance metrics from disk."""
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
    if quantum_path.exists():
        q_data = json.loads(quantum_path.read_text(encoding="utf-8"))
        models.extend(q_data.get("models", []))
        quantum_status = "qiskit_aer_simulator"

    return {
        "trained": len(models) > 0,
        "trained_at": trained_at,
        "models": models,
        "quantum_status": quantum_status,
    }
