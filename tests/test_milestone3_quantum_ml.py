"""Milestone 3 tests: Quantum Feature Map, Qiskit Aer VQC, persistence, comparison, and API."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.models import ModelPrediction
from backend.app.database.session import configure_database, get_engine, get_session_factory, init_db
from backend.app.main import app
from ml.classical.trainer import train_classical_and_anomaly_suite
from ml.evaluation.comparator import build_model_comparison
from ml.preprocessing.data_loader import load_transactions_from_csv
from ml.preprocessing.features import engineer_transaction_features
from ml.quantum.feature_map import build_quantum_circuits, select_quantum_features
from ml.quantum.trainer import train_quantum_vqc_pipeline
from ml.quantum.vqc_classifier import QuantumFraudVQC


def _make_paysim_fixture_csv_bytes() -> bytes:
    lines = [
        "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud"
    ]
    for i in range(72):
        tx_type = "PAYMENT" if i % 2 == 0 else "CASH_IN"
        amt = 100.0 + (i % 12) * 35.0
        old_o = 8000.0
        new_o = old_o - amt if tx_type == "PAYMENT" else old_o + amt
        lines.append(
            f"{(i % 18) + 1},{tx_type},{amt:.2f},C{100 + (i % 15)},{old_o:.2f},{new_o:.2f},M{200 + (i % 8)},200.00,{200.0 + amt:.2f},0,0"
        )
    for j in range(18):
        tx_type = "TRANSFER" if j % 2 == 0 else "CASH_OUT"
        amt = 40000.0 + j * 1500.0
        lines.append(
            f"{20 + (j % 4)},{tx_type},{amt:.2f},C{900 + j},{amt:.2f},0.00,C{950 + j},0.00,{amt:.2f},1,0"
        )
    return "\n".join(lines).encode("utf-8")


@pytest.fixture()
def isolated_quantum_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_dir = tmp_path / "models"
    db_file = tmp_path / "test_milestone3.db"
    monkeypatch.setattr(Settings, "models_dir", property(lambda _self: models_dir))
    monkeypatch.setattr(Settings, "data_raw_dir", property(lambda _self: tmp_path / "raw"))

    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    with TestClient(app) as client:
        yield client
    get_engine().dispose()


def test_quantum_feature_selection_and_circuit_construction() -> None:
    loaded = load_transactions_from_csv(_make_paysim_fixture_csv_bytes(), dataset_tag="QFM")
    feats = engineer_transaction_features(loaded.dataframe)
    y = loaded.dataframe["is_fraud_label"].to_numpy(dtype=int)

    selected_4, scores_4 = select_quantum_features(feats, y_train=y, num_qubits=4)
    selected_6, scores_6 = select_quantum_features(feats, y_train=y, num_qubits=6)
    assert len(selected_4) == 4
    assert len(selected_6) == 6
    assert len(scores_6) == 6

    fm, ansatz = build_quantum_circuits(num_qubits=6, feature_map_reps=1, ansatz_reps=3)
    assert fm.num_qubits == 6
    assert fm.num_parameters == 6
    assert ansatz.num_qubits == 6
    assert ansatz.num_parameters == 24


def test_quantum_vqc_aer_training_persistence_and_comparison(tmp_path: Path) -> None:
    loaded = load_transactions_from_csv(_make_paysim_fixture_csv_bytes(), dataset_tag="QCOMPARE")
    models_dir = tmp_path / "models"

    # Train classical baselines first
    c_report = train_classical_and_anomaly_suite(
        loaded.dataframe,
        models_dir=models_dir,
        test_size=0.25,
        tune_hyperparameters=False,
    )
    assert len(c_report["models"]) == 4

    # Train Quantum VQC on Qiskit Aer simulator
    q_report = train_quantum_vqc_pipeline(
        loaded.dataframe,
        models_dir=models_dir,
        test_size=0.25,
        num_qubits=4,
        shots=128,
        maxiter=20,
        train_subset_size=48,
        eval_subset_size=30,
    )

    assert q_report["is_hardware"] is False
    assert q_report["execution_backend"] == "qiskit_aer_simulator"
    assert len(q_report["loss_history"]) >= 15
    assert len(q_report["models"]) == 1
    q_metrics = q_report["models"][0]
    assert q_metrics["model_name"] == "quantum_vqc"
    assert q_metrics["model_type"] == "quantum"
    for metric_key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"):
        assert q_metrics[metric_key] is not None

    # Verify saved Quantum VQC loads and produces consistent probabilities + explanation
    reloaded = QuantumFraudVQC.load(models_dir)
    feats = engineer_transaction_features(loaded.dataframe)
    probs = reloaded.predict_proba(feats.iloc[:5])
    assert probs.shape == (5, 2)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), atol=1e-4)

    expl = reloaded.explain_prediction(feats.iloc[[-1]])
    assert expl["execution_backend"] in ("qiskit_shot_based_simulator", "qiskit_statevector_simulator")
    assert expl["is_hardware"] is False
    assert len(expl["qubit_encoding_and_sensitivity"]) == 4

    # Verify statevector mode with rx_ry gates and NFT optimizer also trains & reloads cleanly
    sv_dir = tmp_path / "models_sv"
    sv_report = train_quantum_vqc_pipeline(
        loaded.dataframe,
        models_dir=sv_dir,
        test_size=0.25,
        num_qubits=4,
        ansatz_reps=2,
        rotation_gates="rx_ry",
        optimizer_name="NFT",
        maxiter=20,
        simulation_mode="statevector",
        train_subset_size=40,
        eval_subset_size=24,
    )
    assert sv_report["simulation_mode"] == "statevector"
    assert sv_report["execution_backend"] == "qiskit_statevector_simulator"
    sv_reloaded = QuantumFraudVQC.load(sv_dir)
    assert sv_reloaded.simulation_mode == "statevector"
    assert sv_reloaded.predict_proba(feats.iloc[:3]).shape == (3, 2)

    # Verify classical vs quantum comparison
    comparison = build_model_comparison(models_dir)
    assert comparison["trained"] is True
    assert comparison["quantum_status"] == "qiskit_aer_simulator"
    assert len(comparison["models"]) == 5
    summary = comparison["comparison_summary"]
    assert summary["has_classical"] is True
    assert summary["has_quantum"] is True
    assert "deltas_quantum_minus_best_classical" in summary
    assert "experimental_verdict" in summary


def test_quantum_api_training_and_comparison_endpoints(isolated_quantum_client: TestClient) -> None:
    upload_resp = isolated_quantum_client.post(
        "/api/dataset/upload",
        files={"file": ("paysim_q.csv", io.BytesIO(_make_paysim_fixture_csv_bytes()), "text/csv")},
        data={"dataset_name": "Quantum Unit Test", "is_synthetic": "true"},
    )
    assert upload_resp.status_code == 201

    train_resp = isolated_quantum_client.post(
        "/api/models/train",
        json={
            "test_size": 0.25,
            "tune_hyperparameters": False,
            "include_classical": True,
            "include_quantum": True,
            "quantum_qubits": 4,
            "quantum_subset_size": 48,
            "quantum_eval_subset_size": 30,
            "quantum_simulation_mode": "shot_based",
            "quantum_shots": 128,
            "quantum_maxiter": 18,
        },
    )
    assert train_resp.status_code == 200
    train_data = train_resp.json()
    assert train_data["quantum_predictions_persisted"] == 90
    model_names = {m["model_name"] for m in train_data["models"]}
    assert model_names == {
        "random_forest",
        "xgboost",
        "logistic_regression",
        "isolation_forest",
        "quantum_vqc",
    }

    circuit_resp = isolated_quantum_client.get("/api/models/quantum-circuit")
    assert circuit_resp.status_code == 200
    circuit_data = circuit_resp.json()
    assert circuit_data["trained"] is True
    assert circuit_data["is_hardware"] is False
    assert circuit_data["architecture"]["num_qubits"] == 4
    assert len(circuit_data["loss_history"]) > 0

    comp_resp = isolated_quantum_client.get("/api/models/comparison")
    assert comp_resp.status_code == 200
    comp_data = comp_resp.json()
    assert comp_data["quantum_status"] == "qiskit_aer_simulator"
    assert len(comp_data["models"]) == 5
    assert comp_data["comparison_summary"]["has_quantum"] is True

    # Confirm quantum predictions stored in SQLite
    session_factory = get_session_factory()
    with session_factory() as db:
        q_preds = db.query(ModelPrediction).filter(ModelPrediction.model_name == "quantum_vqc").count()
        assert q_preds == 90
