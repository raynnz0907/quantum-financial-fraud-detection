"""Milestone 4 tests: NetworkX graph builder, pattern detectors, communities, and graph APIs."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.session import configure_database, get_engine, init_db
from backend.app.main import app
from backend.app.services.graph_service import invalidate_graph_cache
from graph.graph_metrics import compute_account_metrics, detect_communities, identify_degree_hubs
from graph.network_builder import build_transaction_graph, extract_ego_subgraph, serialize_graph_for_api
from graph.suspicious_patterns import (
    compute_graph_risk_signals,
    detect_circular_transactions,
    detect_layering_chains,
    detect_suspicious_intermediaries,
)


def _build_aml_topology_dataframe() -> pd.DataFrame:
    t0 = datetime(2026, 2, 1, 9, 0, tzinfo=timezone.utc)
    rows: list[dict] = []

    # 1. Circular laundering loop: C_LOOP1 -> C_LOOP2 -> C_LOOP3 -> C_LOOP1
    loop_edges = [
        ("C_LOOP1", "C_LOOP2", 40000.0, 1),
        ("C_LOOP2", "C_LOOP3", 39200.0, 2),
        ("C_LOOP3", "C_LOOP1", 38500.0, 3),
    ]
    for idx, (s, r, amt, step_m) in enumerate(loop_edges, start=1):
        rows.append(
            {
                "transaction_id": f"TX_LOOP_{idx}",
                "sender_account_id": s,
                "receiver_account_id": r,
                "amount": amt,
                "transaction_type": "TRANSFER",
                "timestamp": t0 + timedelta(minutes=step_m * 10),
                "is_fraud_label": 1,
            }
        )

    # 2. Suspicious intermediary funneling from 4 senders into C_MULE then draining out
    for idx in range(1, 5):
        rows.append(
            {
                "transaction_id": f"TX_FUNNEL_{idx}",
                "sender_account_id": f"C_SRC_{idx}",
                "receiver_account_id": "C_MULE",
                "amount": 10000.0,
                "transaction_type": "TRANSFER",
                "timestamp": t0 + timedelta(hours=1, minutes=idx * 5),
                "is_fraud_label": 1,
            }
        )
    rows.append(
        {
            "transaction_id": "TX_MULE_OUT",
            "sender_account_id": "C_MULE",
            "receiver_account_id": "C_CASHOUT_DEST",
            "amount": 39500.0,
            "transaction_type": "CASH_OUT",
            "timestamp": t0 + timedelta(hours=2),
            "is_fraud_label": 1,
        }
    )

    # 3. 3-hop layering chain: C_LAY_1 -> C_LAY_2 -> C_LAY_3 -> C_LAY_4
    layer_nodes = ["C_LAY_1", "C_LAY_2", "C_LAY_3", "C_LAY_4"]
    for i in range(len(layer_nodes) - 1):
        rows.append(
            {
                "transaction_id": f"TX_LAYER_{i + 1}",
                "sender_account_id": layer_nodes[i],
                "receiver_account_id": layer_nodes[i + 1],
                "amount": 25000.0 - i * 500.0,
                "transaction_type": "TRANSFER",
                "timestamp": t0 + timedelta(hours=3, minutes=i * 15),
                "is_fraud_label": 1,
            }
        )

    # 4. High-degree legitimate merchant M_RETAIL receiving payments from 6 distinct customers
    for idx in range(1, 7):
        rows.append(
            {
                "transaction_id": f"TX_MERCH_{idx}",
                "sender_account_id": f"C_BUYER_{idx}",
                "receiver_account_id": "M_RETAIL",
                "amount": 120.0 + idx * 15.0,
                "transaction_type": "PAYMENT",
                "timestamp": t0 + timedelta(hours=4, minutes=idx * 3),
                "is_fraud_label": 0,
            }
        )
    # Repeat payment on same edge to test edge weight aggregation
    rows.append(
        {
            "transaction_id": "TX_MERCH_REPEAT",
            "sender_account_id": "C_BUYER_1",
            "receiver_account_id": "M_RETAIL",
            "amount": 65.0,
            "transaction_type": "PAYMENT",
            "timestamp": t0 + timedelta(hours=5),
            "is_fraud_label": 0,
        }
    )

    return pd.DataFrame(rows)


@pytest.fixture()
def isolated_graph_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    invalidate_graph_cache()
    db_file = tmp_path / "test_milestone4.db"
    monkeypatch.setattr(Settings, "data_raw_dir", property(lambda _self: tmp_path / "raw"))
    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    with TestClient(app) as client:
        yield client
    invalidate_graph_cache()
    get_engine().dispose()


def test_directed_weighted_graph_and_edge_aggregation() -> None:
    df = _build_aml_topology_dataframe()
    G = build_transaction_graph(df)

    assert G.is_directed()
    assert G.has_edge("C_BUYER_1", "M_RETAIL")
    edge_data = G["C_BUYER_1"]["M_RETAIL"]
    assert edge_data["tx_count"] == 2
    assert edge_data["weight"] == 200.0  # 135.0 + 65.0
    assert edge_data["transaction_types"] == ["PAYMENT"]
    assert len(edge_data["timestamps"]) == 2


def test_circular_intermediary_layering_and_high_degree_non_guilt() -> None:
    df = _build_aml_topology_dataframe()
    G = build_transaction_graph(df)
    metrics = compute_account_metrics(G)
    comm_info = detect_communities(G)
    hubs = identify_degree_hubs(G, metrics, min_degree=3)
    signals = compute_graph_risk_signals(G, df, metrics)

    # Circular loop detected
    cycles = signals["circular_transactions"]
    assert len(cycles) >= 1
    assert any({"C_LOOP1", "C_LOOP2", "C_LOOP3"}.issubset(set(c["accounts"])) for c in cycles)

    # Suspicious intermediary detected
    intermediaries = signals["suspicious_intermediaries"]
    inter_ids = {item["account_id"] for item in intermediaries}
    assert "C_MULE" in inter_ids

    # Layering chain detected
    chains = signals["layering_chains"]
    assert any(c["path"] == ["C_LAY_1", "C_LAY_2", "C_LAY_3", "C_LAY_4"] for c in chains)

    # High-degree merchant hub appears in multi_sender_receivers, NOT flagged as suspicious solely by degree
    fan_in_ids = {item["account_id"] for item in hubs["multi_sender_receivers"]}
    assert "M_RETAIL" in fan_in_ids
    assert "M_RETAIL" not in inter_ids
    assert "M_RETAIL" not in signals["account_signals"]

    # Communities identified across disconnected topologies
    assert comm_info["community_count"] >= 4

    # Ego subgraph & API serialization check
    ego = extract_ego_subgraph(G, "C_MULE", depth=2, max_nodes=25)
    serialized = serialize_graph_for_api(
        ego,
        account_metrics=metrics,
        node_to_community=comm_info["node_to_community"],
        account_signals=signals["account_signals"],
        suspicious_edges=signals["suspicious_edges"],
        center_account_id="C_MULE",
    )
    assert serialized["node_count"] == 6
    assert any(n["id"] == "C_MULE" and n["is_center"] and n["is_suspicious"] for n in serialized["nodes"])


def test_graph_and_account_network_api_endpoints(isolated_graph_client: TestClient) -> None:
    df = _build_aml_topology_dataframe()
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    upload_resp = isolated_graph_client.post(
        "/api/dataset/upload",
        files={"file": ("aml_topology.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"dataset_name": "AML Graph Test", "is_synthetic": "true"},
    )
    assert upload_resp.status_code == 201

    overview = isolated_graph_client.get("/api/graph/overview").json()
    assert overview["has_data"] is True
    assert overview["total_nodes"] == 20
    assert overview["circular_loops_count"] >= 1
    assert overview["suspicious_intermediaries_count"] >= 1
    assert overview["layering_chains_count"] >= 1
    assert overview["graph"]["node_count"] == 12

    searched = isolated_graph_client.get("/api/graph/overview?max_nodes=8&search=C_MULE").json()
    assert searched["graph"]["node_count"] >= 5
    assert any(n["id"] == "C_MULE" for n in searched["graph"]["nodes"])

    patterns = isolated_graph_client.get("/api/graph/suspicious-patterns").json()
    assert patterns["has_data"] is True
    assert len(patterns["circular_transactions"]) >= 1
    assert len(patterns["suspicious_intermediaries"]) >= 1
    assert len(patterns["layering_chains"]) >= 1
    assert patterns["suspicious_graph"]["node_count"] >= 9

    mule_net = isolated_graph_client.get("/api/accounts/C_MULE/network").json()
    assert mule_net["account_id"] == "C_MULE"
    assert mule_net["is_suspicious"] is True
    assert len(mule_net["incoming_transactions"]) == 4
    assert len(mule_net["outgoing_transactions"]) == 1
    assert mule_net["ego_graph"]["node_count"] == 6

    # Non-fraud high-degree merchant should remain unsuspicious
    merch_net = isolated_graph_client.get("/api/accounts/M_RETAIL/network").json()
    assert merch_net["account_id"] == "M_RETAIL"
    assert merch_net["is_suspicious"] is False
    assert merch_net["degree_metrics"]["in_degree"] == 6
