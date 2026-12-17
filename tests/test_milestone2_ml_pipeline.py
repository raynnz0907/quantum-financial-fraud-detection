"""Milestone 2 tests: preprocessing, feature engineering, anomaly detection, classical ML, and API."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.models import ModelPrediction
from backend.app.database.session import configure_database, get_engine, get_session_factory, init_db
from backend.app.main import app
from ml.anomaly_detection.isolation_forest import BehaviouralAnomalyDetector
from ml.classical.trainer import (
    explain_tree_prediction_shap,
    load_saved_classical_suite,
    train_classical_and_anomaly_suite,
)
from ml.preprocessing.data_loader import load_transactions_from_csv
from ml.preprocessing.features import engineer_transaction_features
from ml.preprocessing.pipeline import TransactionPreprocessor, stratified_transaction_split


def _build_paysim_test_csv_bytes(n_normal: int = 180, n_fraud: int = 23) -> bytes:
    """Create deterministic PaySim-shaped CSV bytes (203 rows) for unit tests."""
    rng = np.random.default_rng(42)
    rows: list[str] = [
        "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud"
    ]
    for i in range(n_normal):
        step = 1 + (i % 24)
        tx_type = "PAYMENT" if i % 2 == 0 else "CASH_IN"
        amt = round(float(rng.uniform(50.0, 2500.0)), 2)
        old_org = round(amt + float(rng.uniform(500.0, 20000.0)), 2)
        new_org = round(old_org - amt, 2) if tx_type == "PAYMENT" else round(old_org + amt, 2)
        orig = f"C{1000 + (i % 35)}"
        dest = f"M{2000 + (i % 30)}"
        rows.append(f"{step},{tx_type},{amt},{orig},{old_org},{new_org},{dest},1000.0,1000.0,0,0")
    for j in range(n_fraud):
        step = 25 + j
        tx_type = "TRANSFER" if j % 2 == 0 else "CASH_OUT"
        amt = round(float(rng.uniform(25000.0, 180000.0)), 2)
        orig = f"C{9000 + (j % 8)}"
        dest = f"C{9500 + (j % 6)}"
        rows.append(f"{step},{tx_type},{amt},{orig},{amt},0.0,{dest},0.0,{amt},1,0")
    return "\n".join(rows).encode("utf-8")


@pytest.fixture()
def isolated_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated SQLite DB and models_dir for end-to-end ML API tests."""
    models_dir = tmp_path / "models"
    db_file = tmp_path / "test_milestone2.db"
    monkeypatch.setattr(Settings, "models_dir", property(lambda _self: models_dir))
    monkeypatch.setattr(Settings, "data_raw_dir", property(lambda _self: tmp_path / "raw"))

    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    with TestClient(app) as client:
        yield client
    get_engine().dispose()


def test_causal_feature_engineering_no_future_leakage() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    df1 = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "sender_account_id": "C1",
                "receiver_account_id": "M1",
                "amount": 100.0,
                "transaction_type": "PAYMENT",
                "timestamp": t0,
            },
            {
                "transaction_id": "T2",
                "sender_account_id": "C1",
                "receiver_account_id": "M2",
                "amount": 200.0,
                "transaction_type": "PAYMENT",
                "timestamp": t0 + timedelta(minutes=30),
            },
            {
                "transaction_id": "T3",
                "sender_account_id": "C1",
                "receiver_account_id": "C9",
                "amount": 5000.0,
                "transaction_type": "TRANSFER",
                "timestamp": t0 + timedelta(minutes=35),
            },
        ]
    )
    df2 = df1.copy()
    df2.loc[2, "amount"] = 999999.0  # Change future transaction only

    f1 = engineer_transaction_features(df1)
    f2 = engineer_transaction_features(df2)

    # First two rows must remain identical regardless of future row amount
    pd.testing.assert_frame_equal(f1.iloc[:2], f2.iloc[:2])

    assert f1.loc[1, "tx_frequency"] == 2.0
    assert f1.loc[1, "time_diff_prev_tx"] == 1800.0
    assert f1.loc[1, "unique_receivers"] == 2.0
    assert f1.loc[2, "amount_deviation_from_history"] > 10.0


def test_preprocessor_fits_strictly_on_training_split() -> None:
    loaded = load_transactions_from_csv(_build_paysim_test_csv_bytes(), dataset_tag="SPLIT")
    train_df, test_df, _, _ = stratified_transaction_split(loaded.dataframe, test_size=0.2, random_state=42)

    prep = TransactionPreprocessor()
    X_train_scaled, _ = prep.fit_transform(train_df)
    mean_before = prep.scaler.mean_.copy()

    # Mutate test_df heavily; preprocessor statistics must not change during transform
    extreme_test = test_df.copy()
    extreme_test["amount"] = extreme_test["amount"] * 1000.0
    X_test_scaled, _ = prep.transform(extreme_test)

    np.testing.assert_allclose(prep.scaler.mean_, mean_before)
    assert X_train_scaled.shape[1] == X_test_scaled.shape[1]
    assert len(X_train_scaled) == len(train_df)


def test_isolation_forest_flags_behavioural_outlier_without_labels() -> None:
    loaded = load_transactions_from_csv(_build_paysim_test_csv_bytes(), dataset_tag="ANOM")
    df_unlabeled = loaded.dataframe.drop(columns=["is_fraud_label"])
    normal_subset = df_unlabeled.iloc[:150].copy()

    detector = BehaviouralAnomalyDetector(threshold=0.65, random_state=42)
    detector.fit(normal_subset)

    outlier = pd.DataFrame(
        [
            {
                "transaction_id": "OUTLIER_1",
                "sender_account_id": normal_subset.iloc[0]["sender_account_id"],
                "receiver_account_id": "C9999",
                "amount": 250000.0,
                "transaction_type": "TRANSFER",
                "timestamp": normal_subset["timestamp"].max() + timedelta(seconds=5),
                "old_balance_orig": 250000.0,
                "new_balance_orig": 0.0,
                "old_balance_dest": 0.0,
                "new_balance_dest": 250000.0,
            }
        ]
    )
    results = detector.score_transactions(outlier)
    assert len(results) == 1
    assert 0.0 <= results[0].anomaly_score <= 1.0
    assert results[0].is_anomaly is True
    assert len(results[0].reasons) >= 1


def test_classical_training_persistence_evaluation_and_shap(tmp_path: Path) -> None:
    loaded = load_transactions_from_csv(_build_paysim_test_csv_bytes(), dataset_tag="TRAIN")
    models_dir = tmp_path / "models"

    report = train_classical_and_anomaly_suite(
        loaded.dataframe,
        models_dir=models_dir,
        test_size=0.2,
        tune_hyperparameters=True,
    )

    assert report["train_rows"] + report["test_rows"] == len(loaded.dataframe)
    model_names = {m["model_name"] for m in report["models"]}
    assert model_names == {"random_forest", "xgboost", "logistic_regression", "isolation_forest"}

    for m in report["models"]:
        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix"):
            assert key in m
        assert m["roc_auc"] is not None
        assert m["pr_auc"] is not None

    # Verify saved artifacts load cleanly without retraining
    loaded_suite = load_saved_classical_suite(models_dir)
    assert set(loaded_suite["models"].keys()) == {"random_forest", "xgboost", "logistic_regression"}

    _, X_unscaled = loaded_suite["preprocessor"].transform(loaded.dataframe.iloc[:5])
    shap_top = explain_tree_prediction_shap(loaded_suite["models"]["xgboost"], X_unscaled.iloc[[0]])
    assert len(shap_top) > 0
    assert "feature" in shap_top[0] and "shap_value" in shap_top[0]


def test_ml_training_and_performance_api_end_to_end(isolated_api_client: TestClient) -> None:
    # Before training, performance reports trained=False
    pre = isolated_api_client.get("/api/models/performance")
    assert pre.status_code == 200
    assert pre.json()["trained"] is False

    # Upload test dataset into isolated SQLite DB
    load_resp = isolated_api_client.post(
        "/api/dataset/upload",
        files={"file": ("paysim_test.csv", io.BytesIO(_build_paysim_test_csv_bytes()), "text/csv")},
        data={"dataset_name": "Test PaySim", "is_synthetic": "true"},
    )
    assert load_resp.status_code == 201

    # Train models via API
    train_resp = isolated_api_client.post(
        "/api/models/train",
        json={"test_size": 0.2, "tune_hyperparameters": False},
    )
    assert train_resp.status_code == 200
    train_data = train_resp.json()
    assert train_data["predictions_persisted"] == 203 * 4
    assert len(train_data["models"]) == 4

    # Verify performance and comparison endpoints return real persisted metrics
    perf = isolated_api_client.get("/api/models/performance").json()
    comp = isolated_api_client.get("/api/models/comparison").json()
    assert perf["trained"] is True
    assert comp["trained"] is True
    assert len(perf["models"]) == 4

    # Verify predictions are stored in SQLite
    session_factory = get_session_factory()
    with session_factory() as db:
        count = db.query(ModelPrediction).count()
        assert count == 203 * 4
