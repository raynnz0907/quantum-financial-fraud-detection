"""Milestone 1 tests: dataset loading pipeline, SQLAlchemy schema, and FastAPI skeleton."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.database.session import configure_database, get_engine, init_db
from backend.app.main import app
from ml.preprocessing.data_loader import DatasetValidationError, load_transactions_from_csv


@pytest.fixture()
def test_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configure an isolated SQLite test database and return a FastAPI TestClient."""
    from backend.app.core.config import Settings

    monkeypatch.setattr(Settings, "data_raw_dir", property(lambda _self: tmp_path / "raw"))
    db_file = tmp_path / "test_milestone1.db"
    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    with TestClient(app) as client:
        yield client
    get_engine().dispose()


def test_load_paysim_csv_cleans_invalid_and_duplicates() -> None:
    csv_content = (
        "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud\n"
        "1,PAYMENT,1250.50,C1001,5000.0,3749.50,M2001,0.0,1250.50,0,0\n"
        "1,PAYMENT,1250.50,C1001,5000.0,3749.50,M2001,0.0,1250.50,0,0\n"  # exact duplicate
        "2,TRANSFER,-50.00,C1002,1000.0,1000.0,C2002,0.0,0.0,0,0\n"  # invalid negative amount
        "3,CASH_OUT,45000.00,C1003,45000.0,0.0,C2003,0.0,45000.0,1,0\n"
    ).encode("utf-8")

    loaded = load_transactions_from_csv(csv_content, dataset_tag="TEST", is_synthetic_default=True)
    assert loaded.report.source_format == "paysim"
    assert loaded.report.total_rows == 4
    assert loaded.report.duplicate_rows == 1
    assert loaded.report.invalid_rows == 1
    assert loaded.report.valid_rows == 2
    assert loaded.report.fraud_count == 1
    assert set(loaded.dataframe["transaction_type"]) == {"PAYMENT", "CASH_OUT"}


def test_load_minimal_unlabeled_csv_without_optional_fields() -> None:
    csv_content = (
        "sender_account,receiver_account,amount\n"
        "ACC_A,ACC_B,300.0\n"
        "ACC_B,ACC_C,295.0\n"
    ).encode("utf-8")

    loaded = load_transactions_from_csv(csv_content, dataset_tag="MIN")
    assert loaded.report.valid_rows == 2
    assert loaded.report.has_fraud_labels is False
    assert loaded.dataframe["is_fraud_label"].isna().all()
    assert loaded.dataframe["transaction_id"].str.startswith("MIN_TX_").all()


def test_load_malformed_csv_raises_validation_error() -> None:
    with pytest.raises(DatasetValidationError):
        load_transactions_from_csv(b"col1,col2\nfoo,bar\n")


def test_health_and_dataset_upload_and_query_endpoints(test_client: TestClient) -> None:
    health = test_client.get("/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "healthy"
    assert health_data["database_connected"] is True

    csv_bytes = (
        "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud\n"
        "1,PAYMENT,250.00,C101,1000.0,750.0,M201,0.0,250.0,0,0\n"
        "2,TRANSFER,18000.00,C102,18000.0,0.0,C202,0.0,18000.0,1,0\n"
        "3,CASH_OUT,18000.00,C202,18000.0,0.0,C302,0.0,18000.0,1,0\n"
    ).encode("utf-8")

    upload_resp = test_client.post(
        "/api/dataset/upload",
        files={"file": ("paysim_test.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"dataset_name": "Unit Test PaySim", "is_synthetic": "true"},
    )
    assert upload_resp.status_code == 201
    upload_data = upload_resp.json()
    assert upload_data["inserted_transactions"] == 3
    assert upload_data["accounts_upserted"] == 5

    summary_resp = test_client.get("/api/dataset/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_datasets"] == 1
    assert summary["total_transactions"] == 3
    assert summary["total_accounts"] == 5
    assert summary["total_fraud_labeled"] == 2

    tx_resp = test_client.get("/api/transactions")
    assert tx_resp.status_code == 200
    tx_data = tx_resp.json()
    assert tx_data["total"] == 3
    first_tx_id = tx_data["items"][0]["transaction_id"]

    suspicious_resp = test_client.get("/api/transactions/suspicious")
    assert suspicious_resp.status_code == 200
    assert suspicious_resp.json()["total"] == 2

    detail_resp = test_client.get(f"/api/transactions/{first_tx_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["transaction_id"] == first_tx_id

    accounts_resp = test_client.get("/api/accounts")
    assert accounts_resp.status_code == 200
    assert accounts_resp.json()["total"] == 5


def test_reject_non_csv_upload(test_client: TestClient) -> None:
    resp = test_client.post(
        "/api/dataset/upload",
        files={"file": ("malware.exe", io.BytesIO(b"MZ\x00\x00"), "application/octet-stream")},
    )
    assert resp.status_code == 400


def test_load_bundled_sample_dataset(test_client: TestClient) -> None:
    resp = test_client.post("/api/dataset/load-sample")
    assert resp.status_code == 201
    payload = resp.json()
    assert payload["inserted_transactions"] == 203
    assert payload["dataset"]["source_format"] == "paysim"
    assert payload["dataset"]["fraud_count"] == 23

    summary = test_client.get("/api/dataset/summary").json()
    assert summary["total_transactions"] == 203
    assert summary["total_fraud_labeled"] == 23

