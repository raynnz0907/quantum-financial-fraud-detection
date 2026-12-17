"""Integration tests for raw-file ingestion, multi-layer risk scoring, alerts, and enriched APIs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.session import configure_database, get_engine, init_db
from backend.app.main import app
from backend.app.services.graph_service import invalidate_graph_cache


def _write_test_raw_csv(path: Path) -> None:
    t0 = datetime(2026, 3, 1, 8, 0, tzinfo=timezone.utc)
    rows: list[dict] = []
    # 55 normal PaySim-like transactions
    for i in range(55):
        rows.append(
            {
                "step": (i % 12) + 1,
                "type": "PAYMENT",
                "amount": 110.0 + (i % 10) * 25.0,
                "nameOrig": f"C_NORM_{i % 10}",
                "oldbalanceOrg": 8000.0,
                "newbalanceOrig": 8000.0 - (110.0 + (i % 10) * 25.0),
                "nameDest": f"M_SHOP_{i % 5}",
                "oldbalanceDest": 100.0,
                "newbalanceDest": 210.0,
                "isFraud": 0,
            }
        )
    # 12 fraud + circular loop
    loop = [("C_X1", "C_X2", 45000.0), ("C_X2", "C_X3", 44500.0), ("C_X3", "C_X1", 44000.0)]
    for idx, (s, r, amt) in enumerate(loop):
        rows.append(
            {
                "step": 14 + idx,
                "type": "TRANSFER",
                "amount": amt,
                "nameOrig": s,
                "oldbalanceOrg": amt,
                "newbalanceOrig": 0.0,
                "nameDest": r,
                "oldbalanceDest": 0.0,
                "newbalanceDest": amt,
                "isFraud": 1,
            }
        )
    for j in range(9):
        amt = 35000.0 + j * 1000.0
        rows.append(
            {
                "step": 18 + (j % 4),
                "type": "CASH_OUT" if j % 2 == 0 else "TRANSFER",
                "amount": amt,
                "nameOrig": f"C_FR_{j}",
                "oldbalanceOrg": amt,
                "newbalanceOrig": 0.0,
                "nameDest": f"C_MULE_{j}",
                "oldbalanceDest": 0.0,
                "newbalanceDest": amt,
                "isFraud": 1,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture()
def fullstack_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    invalidate_graph_cache()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_test_raw_csv(raw_dir / "paysim_sample_real.csv")

    models_dir = tmp_path / "models"
    db_file = tmp_path / "test_milestone5.db"
    monkeypatch.setattr(Settings, "data_raw_dir", property(lambda _self: raw_dir))
    monkeypatch.setattr(Settings, "models_dir", property(lambda _self: models_dir))

    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    with TestClient(app) as client:
        yield client
    invalidate_graph_cache()
    get_engine().dispose()


def test_raw_load_train_detect_alerts_and_account_investigation(fullstack_api_client: TestClient) -> None:
    # 1. List raw files & load raw slice
    raw_files = fullstack_api_client.get("/api/dataset/raw-files").json()
    assert len(raw_files["files"]) == 1
    assert raw_files["files"][0]["filename"] == "paysim_sample_real.csv"

    load_resp = fullstack_api_client.post(
        "/api/dataset/load-raw",
        json={"filename": "paysim_sample_real.csv", "max_rows": 67, "is_synthetic": False},
    )
    assert load_resp.status_code == 201
    assert load_resp.json()["inserted_transactions"] == 67

    # 2. Train classical + anomaly suite
    train_resp = fullstack_api_client.post(
        "/api/models/train",
        json={"test_size": 0.2, "tune_hyperparameters": False, "include_quantum": False},
    )
    assert train_resp.status_code == 200

    # 3. Run multi-layer detection engine
    det_resp = fullstack_api_client.post("/api/detection/run", json={})
    assert det_resp.status_code == 200
    det_data = det_resp.json()
    assert det_data["transactions_scored"] == 67
    assert det_data["alerts_generated"] >= 1

    # 4. Inspect detection summary, config, alerts, and PATCH alert status
    summary = fullstack_api_client.get("/api/detection/summary").json()
    assert summary["total_transactions"] == 67
    assert summary["total_alerts"] == det_data["alerts_generated"]

    cfg_upd = fullstack_api_client.put("/api/detection/config", json={"low_max": 35}).json()
    assert cfg_upd["low_max"] == 35

    alerts = fullstack_api_client.get("/api/detection/alerts").json()
    assert alerts["total"] == det_data["alerts_generated"]
    first_alert = alerts["items"][0]
    assert len(first_alert["reasons"]) >= 1
    assert "shap_top_features" in first_alert["explanation"]

    patched = fullstack_api_client.patch(
        f"/api/detection/alerts/{first_alert['id']}",
        json={"status": "Under Investigation", "analyst_notes": "Escalated for AML review."},
    ).json()
    assert patched["status"] == "Under Investigation"
    assert patched["analyst_notes"] == "Escalated for AML review."

    # 5. CSV export works
    csv_resp = fullstack_api_client.get("/api/detection/export-csv")
    assert csv_resp.status_code == 200
    assert "Transaction ID" in csv_resp.text

    # 6. Enriched transaction & account detail endpoints match frontend expectations
    tx_list = fullstack_api_client.get("/api/transactions?risk_category=SUSPICIOUS").json()
    assert tx_list["total"] >= 1
    tx_detail = fullstack_api_client.get(
        f"/api/transactions/{first_alert['transaction_id']}"
    ).json()
    assert len(tx_detail["model_predictions"]) >= 3
    assert tx_detail["alert"] is not None

    acct_detail = fullstack_api_client.get(
        f"/api/accounts/{first_alert['sender_account_id']}"
    ).json()
    assert "risk_profile" in acct_detail
    assert "outgoing_transactions" in acct_detail
    assert "connected_accounts" in acct_detail

    net_resp = fullstack_api_client.get(
        f"/api/accounts/{first_alert['sender_account_id']}/network?hops=2"
    )
    assert net_resp.status_code == 200
    assert net_resp.json()["ego_graph"]["node_count"] >= 2
