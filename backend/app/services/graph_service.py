"""Service layer orchestrating NetworkX graph construction, caching, and API payloads."""

from __future__ import annotations

from typing import Any

import networkx as nx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.logging import get_logger
from backend.app.database.models import Account, Transaction
from backend.app.services.dataset_service import load_transactions_dataframe
from graph.graph_metrics import compute_account_metrics, detect_communities, identify_degree_hubs
from graph.network_builder import (
    build_transaction_graph,
    extract_ego_subgraph,
    select_overview_subgraph,
    serialize_graph_for_api,
)
from graph.suspicious_patterns import compute_graph_risk_signals

logger = get_logger(__name__)

# Lightweight in-process cache keyed by (engine_url, tx_count, max_tx_id)
_GRAPH_CACHE: dict[str, Any] = {
    "signature": None,
    "bundle": None,
}


def invalidate_graph_cache() -> None:
    """Clear the cached NetworkX graph bundle."""
    _GRAPH_CACHE["signature"] = None
    _GRAPH_CACHE["bundle"] = None


def _get_graph_signature(db: Session) -> tuple[str, int, int]:
    bind = db.get_bind()
    url = str(bind.url) if bind is not None else "unknown"
    cnt = db.scalar(select(func.count(Transaction.id))) or 0
    max_id = db.scalar(select(func.coalesce(func.max(Transaction.id), 0))) or 0
    return (url, int(cnt), int(max_id))


def get_or_build_graph_bundle(db: Session, *, force_rebuild: bool = False) -> dict[str, Any]:
    """Build or return cached NetworkX graph, metrics, communities, and pattern signals."""
    sig = _get_graph_signature(db)
    if not force_rebuild and _GRAPH_CACHE["signature"] == sig and _GRAPH_CACHE["bundle"] is not None:
        return _GRAPH_CACHE["bundle"]

    df = load_transactions_dataframe(db)
    if df.empty:
        empty_bundle = {
            "has_data": False,
            "df": df,
            "graph": nx.DiGraph(),
            "metrics": {},
            "communities": detect_communities(nx.DiGraph()),
            "hubs": {"multi_sender_receivers": [], "multi_destination_senders": [], "top_centrality_accounts": []},
            "patterns": {
                "circular_transactions": [],
                "suspicious_intermediaries": [],
                "layering_chains": [],
                "account_signals": {},
                "suspicious_edges": set(),
                "transaction_paths": {},
            },
        }
        _GRAPH_CACHE["signature"] = sig
        _GRAPH_CACHE["bundle"] = empty_bundle
        return empty_bundle

    G = build_transaction_graph(df)
    metrics = compute_account_metrics(G)
    communities = detect_communities(G)
    hubs = identify_degree_hubs(G, metrics)
    patterns = compute_graph_risk_signals(G, df, metrics)

    bundle = {
        "has_data": True,
        "df": df,
        "graph": G,
        "metrics": metrics,
        "communities": communities,
        "hubs": hubs,
        "patterns": patterns,
    }
    _GRAPH_CACHE["signature"] = sig
    _GRAPH_CACHE["bundle"] = bundle
    logger.info(
        "Built transaction graph: nodes=%d, edges=%d, cycles=%d, intermediaries=%d, layering=%d",
        G.number_of_nodes(),
        G.number_of_edges(),
        len(patterns["circular_transactions"]),
        len(patterns["suspicious_intermediaries"]),
        len(patterns["layering_chains"]),
    )
    return bundle


def get_graph_overview_payload(
    db: Session,
    *,
    max_nodes: int = 12,
    only_suspicious: bool = False,
    search: str | None = None,
) -> dict[str, Any]:
    """Build API-ready response for GET /api/graph/overview."""
    bundle = get_or_build_graph_bundle(db)
    G: nx.DiGraph = bundle["graph"]
    metrics = bundle["metrics"]
    communities = bundle["communities"]
    hubs = bundle["hubs"]
    patterns = bundle["patterns"]

    if not bundle["has_data"]:
        return {
            "has_data": False,
            "total_nodes": 0,
            "total_edges": 0,
            "total_volume": 0.0,
            "weakly_connected_components": 0,
            "strongly_connected_components": 0,
            "non_trivial_sccs": 0,
            "community_count": 0,
            "circular_loops_count": 0,
            "suspicious_intermediaries_count": 0,
            "layering_chains_count": 0,
            "communities": [],
            "multi_sender_receivers": [],
            "multi_destination_senders": [],
            "top_centrality_accounts": [],
            "graph": {"node_count": 0, "edge_count": 0, "nodes": [], "edges": []},
        }

    sub = select_overview_subgraph(
        G,
        account_signals=patterns["account_signals"],
        max_nodes=max_nodes,
        only_suspicious=only_suspicious,
        search=search,
    )
    serialized = serialize_graph_for_api(
        sub,
        account_metrics=metrics,
        node_to_community=communities["node_to_community"],
        account_signals=patterns["account_signals"],
        suspicious_edges=patterns["suspicious_edges"],
        cycle_edges=patterns.get("cycle_edges"),
    )
    total_volume = round(sum(float(d.get("weight", 0.0)) for _, _, d in G.edges(data=True)), 2)

    return {
        "has_data": True,
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "total_volume": total_volume,
        "weakly_connected_components": communities["weakly_connected_components"],
        "strongly_connected_components": communities["strongly_connected_components"],
        "non_trivial_sccs": communities["non_trivial_sccs"],
        "community_count": communities["community_count"],
        "circular_loops_count": len(patterns["circular_transactions"]),
        "suspicious_intermediaries_count": len(patterns["suspicious_intermediaries"]),
        "layering_chains_count": len(patterns["layering_chains"]),
        "communities": communities["communities"],
        "multi_sender_receivers": hubs["multi_sender_receivers"],
        "multi_destination_senders": hubs["multi_destination_senders"],
        "top_centrality_accounts": hubs["top_centrality_accounts"],
        "graph": serialized,
    }


def get_suspicious_patterns_payload(db: Session, *, max_nodes: int = 100) -> dict[str, Any]:
    """Build API-ready response for GET /api/graph/suspicious-patterns."""
    bundle = get_or_build_graph_bundle(db)
    G: nx.DiGraph = bundle["graph"]
    metrics = bundle["metrics"]
    communities = bundle["communities"]
    patterns = bundle["patterns"]

    if not bundle["has_data"]:
        return {
            "has_data": False,
            "circular_transactions": [],
            "suspicious_intermediaries": [],
            "layering_chains": [],
            "suspicious_accounts_count": 0,
            "suspicious_graph": {"node_count": 0, "edge_count": 0, "nodes": [], "edges": []},
        }

    # Build a focused subgraph containing the nodes from circular, intermediary, and layering detections
    seed_nodes: list[str] = []
    for cyc in patterns["circular_transactions"]:
        seed_nodes.extend(cyc["accounts"])
    for inter in patterns["suspicious_intermediaries"]:
        seed_nodes.append(inter["account_id"])
        seed_nodes.extend(inter.get("incoming_accounts", [])[:10])
        seed_nodes.extend(inter.get("outgoing_accounts", [])[:10])
    for chain in patterns["layering_chains"]:
        seed_nodes.extend(chain["path"])

    unique_seeds = []
    seen: set[str] = set()
    for n in seed_nodes:
        if n in G and n not in seen:
            seen.add(n)
            unique_seeds.append(n)
        if len(unique_seeds) >= max_nodes:
            break

    susp_sub = G.subgraph(unique_seeds).copy() if unique_seeds else nx.DiGraph()
    serialized = serialize_graph_for_api(
        susp_sub,
        account_metrics=metrics,
        node_to_community=communities["node_to_community"],
        account_signals=patterns["account_signals"],
        suspicious_edges=patterns["suspicious_edges"],
        cycle_edges=patterns.get("cycle_edges"),
    )

    return {
        "has_data": True,
        "circular_transactions": patterns["circular_transactions"],
        "suspicious_intermediaries": patterns["suspicious_intermediaries"],
        "layering_chains": patterns["layering_chains"],
        "suspicious_accounts_count": len(patterns["account_signals"]),
        "suspicious_graph": serialized,
    }


def get_account_network_payload(
    db: Session,
    account_id: str,
    *,
    depth: int = 2,
    max_nodes: int = 60,
) -> dict[str, Any] | None:
    """Build API-ready ego-network, incoming/outgoing transactions, and suspicious relationships."""
    acct = db.scalar(select(Account).where(Account.account_id == account_id))
    if acct is None:
        return None

    bundle = get_or_build_graph_bundle(db)
    G: nx.DiGraph = bundle["graph"]
    metrics = bundle["metrics"]
    communities = bundle["communities"]
    patterns = bundle["patterns"]

    ego = extract_ego_subgraph(G, account_id, depth=depth, max_nodes=max_nodes)
    serialized = serialize_graph_for_api(
        ego,
        account_metrics=metrics,
        node_to_community=communities["node_to_community"],
        account_signals=patterns["account_signals"],
        suspicious_edges=patterns["suspicious_edges"],
        cycle_edges=patterns.get("cycle_edges"),
        center_account_id=account_id,
    )

    incoming_txs = db.scalars(
        select(Transaction)
        .where(Transaction.receiver_account_id == account_id)
        .order_by(Transaction.timestamp.desc())
        .limit(50)
    ).all()
    outgoing_txs = db.scalars(
        select(Transaction)
        .where(Transaction.sender_account_id == account_id)
        .order_by(Transaction.timestamp.desc())
        .limit(50)
    ).all()

    connected: list[dict[str, Any]] = []
    if account_id in G:
        for pred in G.predecessors(account_id):
            edge = G[pred][account_id]
            connected.append(
                {
                    "account_id": pred,
                    "direction": "incoming",
                    "total_amount": round(float(edge.get("weight", 0.0)), 2),
                    "tx_count": int(edge.get("tx_count", 1)),
                    "transaction_types": list(edge.get("transaction_types", [])),
                    "is_suspicious": (pred, account_id) in patterns["suspicious_edges"],
                }
            )
        for succ in G.successors(account_id):
            edge = G[account_id][succ]
            connected.append(
                {
                    "account_id": succ,
                    "direction": "outgoing",
                    "total_amount": round(float(edge.get("weight", 0.0)), 2),
                    "tx_count": int(edge.get("tx_count", 1)),
                    "transaction_types": list(edge.get("transaction_types", [])),
                    "is_suspicious": (account_id, succ) in patterns["suspicious_edges"],
                }
            )
        connected.sort(key=lambda item: item["total_amount"], reverse=True)

    sig = patterns["account_signals"].get(account_id, {})
    return {
        "account_id": acct.account_id,
        "account_type": acct.account_type,
        "community_id": communities["node_to_community"].get(account_id),
        "degree_metrics": metrics.get(account_id, {}),
        "graph_risk_score": round(float(sig.get("graph_risk_score", 0.0)), 4),
        "is_suspicious": bool(sig.get("is_suspicious", False)),
        "indicators": list(sig.get("indicators", [])),
        "suspicious_paths": list(sig.get("suspicious_paths", [])),
        "connected_accounts": connected,
        "incoming_transactions": [
            {
                "transaction_id": tx.transaction_id,
                "sender_account_id": tx.sender_account_id,
                "amount": tx.amount,
                "transaction_type": tx.transaction_type,
                "timestamp": tx.timestamp.isoformat(),
                "is_fraud_label": tx.is_fraud_label,
            }
            for tx in incoming_txs
        ],
        "outgoing_transactions": [
            {
                "transaction_id": tx.transaction_id,
                "receiver_account_id": tx.receiver_account_id,
                "amount": tx.amount,
                "transaction_type": tx.transaction_type,
                "timestamp": tx.timestamp.isoformat(),
                "is_fraud_label": tx.is_fraud_label,
            }
            for tx in outgoing_txs
        ],
        "ego_graph": serialized,
    }
