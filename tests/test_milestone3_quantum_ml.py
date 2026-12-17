"""Milestone 3 tests: Qiskit Aer quantum encoding, VQC training, persistence, and comparison."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.models import ModelPrediction
from backend.app.database.session import configure_database, get_engine, get_session_factory, init_db
from backend.app.main import app
from ml.preprocessing.data_loader import load_transactions_from_csv
from ml.preprocessing.pipeline import TransactionPreprocessor, stratified_transaction_split
from ml.quantum.encoding import QuantumFeatureEncoder
from ml.quantum.trainer import (
    compare_classical_and_quantum_models,
    load_saved_quantum_suite,
    score_transactions_with_quantum,
    train_quantum_vqc_pipeline,
)
from ml.quantum.vqc_model import select_stratified_quantum_subset

def _build_quantum_test_csv_bytes(n_normal: int = 180, n_fraud: int = 23) -> bytes:
    """Create deterministic PaySim-shaped CSV bytes (203 rows) for unit tests."""
    rng = np.random.default_rng(7)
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
def isolated_quantum_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated SQLite DB and models_dir for end-to-end quantum API tests."""
    models_dir = tmp_path / "models"
    db_file = tmp_path / "test_milestone3.db"
    monkeypatch.setattr(Settings, "models_dir", property(lambda _self: models_dir))
    monkeypatch.setattr(Settings, "data_raw_dir", property(lambda _self: tmp_path / "raw"))

    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    with TestClient(app) as client:
        yield client, models_dir
    get_engine().dispose()


def test_quantum_feature_encoder_leakage_free_and_angle_bounds() -> None:
    loaded = load_transactions_from_csv(_build_quantum_test_csv_bytes(), dataset_tag="QENC")
    train_df, test_df, y_train, _ = stratified_transaction_split(loaded.dataframe, test_size=0.2, random_state=42)

    prep = TransactionPreprocessor()
    X_train_scaled, _ = prep.fit_transform(train_df)

    extreme_test_df = test_df.copy()
    extreme_test_df["amount"] = extreme_test_df["amount"] * 10000.0
    X_test_scaled, _ = prep.transform(extreme_test_df)

    encoder = QuantumFeatureEncoder(n_qubits=4, selection_method="curated")
    X_train_angles = encoder.fit_transform(X_train_scaled, y_train.to_numpy(dtype=int))
    max_before = encoder.scaler.data_max_.copy()

    X_test_angles = encoder.transform(X_test_scaled)
    np.testing.assert_allclose(encoder.scaler.data_max_, max_before)
    assert X_train_angles.shape == (len(train_df), 4)
    assert X_test_angles.shape == (len(test_df), 4)
    assert np.all(X_train_angles >= 0.0) and np.all(X_train_angles <= np.pi + 1e-9)
    assert np.all(X_test_angles >= 0.0) and np.all(X_test_angles <= np.pi + 1e-9)

    mi_encoder = QuantumFeatureEncoder(n_qubits=5, selection_method="mutual_info")
    X_mi_angles = mi_encoder.fit_transform(X_train_scaled, y_train.to_numpy(dtype=int))
    assert X_mi_angles.shape == (len(train_df), 5)
    assert len(mi_encoder.selected_features) == 5


def test_stratified_quantum_subset_preserves_both_classes() -> None:
    X = np.arange(1000, dtype=float).reshape(500, 2)
    y = np.zeros(500, dtype=int)
    y[:10] = 1  # 2% rare positive rate

    X_sub, y_sub, info = select_stratified_quantum_subset(X, y, max_samples=100, random_state=42)
    assert len(X_sub) == 100
    assert info["subsampled"] is True
    assert int(np.sum(y_sub == 1)) >= 5
    assert int(np.sum(y_sub == 0)) > 0


def test_vqc_aer_training_prediction_and_persistence(tmp_path: Path) -> None:
    loaded = load_transactions_from_csv(_build_quantum_test_csv_bytes(), dataset_tag="QTRAIN")
    models_dir = tmp_path / "models"

    report = train_quantum_vqc_pipeline(
        loaded.dataframe,
        models_dir=models_dir,
        n_qubits=4,
        subset_size=60,
        test_size=0.2,
        maxiter=20,
        shots=256,
    )

    assert report["execution_backend"] == "qiskit_aer_simulator"
    assert report["physical_hardware_required"] is False
    assert report["n_qubits"] == 4
    assert len(report["selected_features"]) == 4
    assert report["quantum_subset_rows"] == 60
    assert len(report["loss_history"]) >= 1
    assert report["circuit_info"]["feature_map"]["name"] == "ZZFeatureMap"
    assert report["circuit_info"]["ansatz"]["name"] == "RealAmplitudes"

    q_metrics = report["models"][0]
    assert q_metrics["model_name"] == "vqc_quantum"
    assert q_metrics["model_type"] == "quantum"
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix"):
        assert key in q_metrics
    assert q_metrics["roc_auc"] is not None
    assert q_metrics["pr_auc"] is not None

    metrics_file = models_dir / "quantum_metrics.json"
    assert metrics_file.exists()
    persisted_json = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert persisted_json["execution_backend"] == "qiskit_aer_simulator"

    # Reload saved VQC artifacts and score without retraining
    loaded_suite = load_saved_quantum_suite(models_dir)
    assert loaded_suite["vqc_model"].is_fitted is True
    scored = score_transactions_with_quantum(loaded.dataframe.iloc[:8], models_dir)
    assert len(scored["probabilities"]) == 8
    assert np.all(scored["probabilities"] >= 0.0) and np.all(scored["probabilities"] <= 1.0)


def test_classical_vs_quantum_comparison_and_api_end_to_end(isolated_quantum_api_client) -> None:
    client, models_dir = isolated_quantum_api_client

    load_resp = client.post(
        "/api/dataset/upload",
        files={"file": ("paysim_test.csv", io.BytesIO(_build_quantum_test_csv_bytes()), "text/csv")},
        data={"dataset_name": "Test PaySim Quantum", "is_synthetic": "true"},
    )
    assert load_resp.status_code == 201

    classical_resp = client.post(
        "/api/models/train",
        json={"test_size": 0.2, "tune_hyperparameters": False},
    )
    assert classical_resp.status_code == 200
    assert len(classical_resp.json()["models"]) == 4

    quantum_resp = client.post(
        "/api/models/train-quantum",
        json={
            "test_size": 0.2,
            "n_qubits": 4,
            "subset_size": 60,
            "maxiter": 20,
            "shots": 256,
        },
    )
    assert quantum_resp.status_code == 200
    q_data = quantum_resp.json()
    assert q_data["execution_backend"] == "qiskit_aer_simulator"
    assert q_data["physical_hardware_required"] is False
    assert q_data["predictions_persisted"] == 203
    assert q_data["comparison"] is not None
    assert q_data["comparison"]["quantum_model"] == "vqc_quantum"

    perf_resp = client.get("/api/models/performance")
    assert perf_resp.status_code == 200
    perf = perf_resp.json()
    assert perf["trained"] is True
    assert perf["quantum_status"] == "qiskit_aer_simulator"
    assert len(perf["models"]) == 5
    assert {m["model_name"] for m in perf["models"]} == {
        "random_forest",
        "xgboost",
        "logistic_regression",
        "isolation_forest",
        "vqc_quantum",
    }
    assert perf["quantum_details"]["n_qubits"] == 4
    assert perf["comparison_summary"]["best_classical_model"] in {
        "random_forest",
        "xgboost",
        "logistic_regression",
    }

    comp_resp = client.get("/api/models/comparison")
    assert comp_resp.status_code == 200
    comp = comp_resp.json()
    assert len(comp["comparison_summary"]["comparison_table"]) == 5

    session_factory = get_session_factory()
    with session_factory() as db:
        q_count = db.query(ModelPrediction).filter(ModelPrediction.model_name == "vqc_quantum").count()
        assert q_count == 203

    # Also verify standalone helper matches persisted reports
    helper_comp = compare_classical_and_quantum_models(models_dir)
    assert helper_comp is not None
    assert helper_comp["quantum_model"] == "vqc_quantum"
