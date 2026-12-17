"""Directed weighted financial transaction network builder using NetworkX."""

from __future__ import annotations

from collections import deque
from typing import Any

import networkx as nx
import pandas as pd


def _infer_account_role(account_id: str) -> str:
    upper = account_id.upper()
    if upper.startswith("M") or "MERCH" in upper:
        return "MERCHANT"
    if "INTERMEDIARY" in upper or "MULE" in upper:
        return "INTERMEDIARY"
    return "CUSTOMER"


def build_transaction_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Construct a directed weighted NetworkX graph from normalized transactions.

    - Nodes represent financial accounts with aggregate sent/received statistics.
    - Directed edges represent money transfers weighted by total transferred amount,
      storing transaction timestamps, counts, transaction types, and transaction IDs.
    """
    G = nx.DiGraph()
    if df.empty:
        return G

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values("timestamp")

    node_stats: dict[str, dict[str, Any]] = {}
    edge_stats: dict[tuple[str, str], dict[str, Any]] = {}

    for row in work.itertuples(index=False):
        sender = str(row.sender_account_id)
        receiver = str(row.receiver_account_id)
        amount = float(row.amount)
        tx_type = str(getattr(row, "transaction_type", "TRANSFER")).upper()
        tx_id = str(getattr(row, "transaction_id", ""))
        ts_val = row.timestamp
        ts_iso = ts_val.isoformat() if hasattr(ts_val, "isoformat") else str(ts_val)
        fraud_val = getattr(row, "is_fraud_label", None)
        is_fraud = int(fraud_val == 1) if fraud_val is not None and not pd.isna(fraud_val) else 0

        s_node = node_stats.get(sender)
        if s_node is None:
            node_stats[sender] = {
                "account_id": sender,
                "account_type": _infer_account_role(sender),
                "total_sent": amount,
                "total_received": 0.0,
                "tx_count_out": 1,
                "tx_count_in": 0,
                "first_seen_at": ts_iso,
                "last_seen_at": ts_iso,
            }
        else:
            s_node["total_sent"] += amount
            s_node["tx_count_out"] += 1
            s_node["last_seen_at"] = ts_iso

        r_node = node_stats.get(receiver)
        if r_node is None:
            node_stats[receiver] = {
                "account_id": receiver,
                "account_type": _infer_account_role(receiver),
                "total_sent": 0.0,
                "total_received": amount,
                "tx_count_out": 0,
                "tx_count_in": 1,
                "first_seen_at": ts_iso,
                "last_seen_at": ts_iso,
            }
        else:
            r_node["total_received"] += amount
            r_node["tx_count_in"] += 1
            r_node["last_seen_at"] = ts_iso

        key = (sender, receiver)
        edge = edge_stats.get(key)
        if edge is None:
            edge_stats[key] = {
                "weight": amount,
                "tx_count": 1,
                "max_amount": amount,
                "min_amount": amount,
                "transaction_types": {tx_type},
                "timestamps": [ts_iso],
                "first_timestamp": ts_iso,
                "last_timestamp": ts_iso,
                "transaction_ids": [tx_id] if tx_id else [],
                "fraud_tx_count": is_fraud,
            }
        else:
            edge["weight"] += amount
            edge["tx_count"] += 1
            edge["max_amount"] = max(edge["max_amount"], amount)
            edge["min_amount"] = min(edge["min_amount"], amount)
            edge["transaction_types"].add(tx_type)
            if len(edge["timestamps"]) < 25:
                edge["timestamps"].append(ts_iso)
            edge["last_timestamp"] = ts_iso
            if tx_id and len(edge["transaction_ids"]) < 25:
                edge["transaction_ids"].append(tx_id)
            edge["fraud_tx_count"] += is_fraud

    for acc_id, attrs in node_stats.items():
        attrs["total_sent"] = round(float(attrs["total_sent"]), 2)
        attrs["total_received"] = round(float(attrs["total_received"]), 2)
        G.add_node(acc_id, **attrs)

    for (sender, receiver), attrs in edge_stats.items():
        tx_cnt = int(attrs["tx_count"])
        total_w = round(float(attrs["weight"]), 2)
        G.add_edge(
            sender,
            receiver,
            weight=total_w,
            tx_count=tx_cnt,
            avg_amount=round(total_w / max(tx_cnt, 1), 2),
            max_amount=round(float(attrs["max_amount"]), 2),
            min_amount=round(float(attrs["min_amount"]), 2),
            transaction_types=sorted(attrs["transaction_types"]),
            timestamps=attrs["timestamps"],
            first_timestamp=attrs["first_timestamp"],
            last_timestamp=attrs["last_timestamp"],
            transaction_ids=attrs["transaction_ids"],
            fraud_tx_count=int(attrs["fraud_tx_count"]),
        )

    return G


def extract_ego_subgraph(
    G: nx.DiGraph,
    account_id: str,
    *,
    depth: int = 2,
    max_nodes: int = 80,
) -> nx.DiGraph:
    """Extract a bounded directed ego-subgraph centered around `account_id`."""
    if account_id not in G:
        return nx.DiGraph()

    visited: set[str] = {account_id}
    queue: deque[tuple[str, int]] = deque([(account_id, 0)])

    while queue and len(visited) < max_nodes:
        node, dist = queue.popleft()
        if dist >= depth:
            continue

        # Prioritize highest-weight neighbors (both incoming and outgoing)
        neighbors: list[tuple[str, float]] = []
        for succ in G.successors(node):
            neighbors.append((succ, float(G[node][succ].get("weight", 0.0))))
        for pred in G.predecessors(node):
            neighbors.append((pred, float(G[pred][node].get("weight", 0.0))))
        neighbors.sort(key=lambda item: item[1], reverse=True)

        for nb, _ in neighbors:
            if nb not in visited:
                visited.add(nb)
                queue.append((nb, dist + 1))
                if len(visited) >= max_nodes:
                    break

    return G.subgraph(visited).copy()


def select_overview_subgraph(
    G: nx.DiGraph,
    *,
    account_signals: dict[str, dict[str, Any]] | None = None,
    max_nodes: int = 12,
    only_suspicious: bool = False,
    search: str | None = None,
) -> nx.DiGraph:
    """Select a bounded, connected subgraph for clean interactive dashboard visualization.

    - When `search` is provided (supports comma-separated account IDs or partial substrings),
      anchors on matching accounts and expands their highest-weight counterparties.
    - Otherwise, anchors on top suspicious/hub accounts and expands connected neighbors so
      every displayed node participates in visible money-flow edges.
    """
    if G.number_of_nodes() == 0:
        return nx.DiGraph()

    if G.number_of_nodes() <= max_nodes and not only_suspicious and not (search and search.strip()):
        return G.copy()

    signals = account_signals or {}

    def _node_priority(n: str) -> float:
        return (
            float(signals.get(n, {}).get("graph_risk_score", 0.0)) * 100.0
            + float(G.in_degree(n) + G.out_degree(n)) * 2.5
            + float(G.nodes[n].get("total_sent", 0.0) + G.nodes[n].get("total_received", 0.0)) / 1e5
        )

    def _expand_from_seeds(seeds: list[str], limit: int) -> nx.DiGraph:
        selected: set[str] = set()
        queue: deque[str] = deque()
        for s in seeds:
            if s in G and s not in selected:
                selected.add(s)
                queue.append(s)
            if len(selected) >= limit:
                break

        while queue and len(selected) < limit:
            curr = queue.popleft()
            neighbors: list[tuple[str, float]] = []
            for succ in G.successors(curr):
                neighbors.append((succ, float(G[curr][succ].get("weight", 0.0)) + _node_priority(succ) * 1000.0))
            for pred in G.predecessors(curr):
                neighbors.append((pred, float(G[pred][curr].get("weight", 0.0)) + _node_priority(pred) * 1000.0))
            neighbors.sort(key=lambda item: item[1], reverse=True)
            for nb, _ in neighbors:
                if nb not in selected:
                    selected.add(nb)
                    queue.append(nb)
                    if len(selected) >= limit:
                        break
        return G.subgraph(selected).copy()

    # 1. Explicit account search (e.g. "811ED7DF0" or "C100, M200")
    if search and search.strip():
        terms = [t.strip().lower() for t in search.split(",") if t.strip()]
        exact_matches: list[str] = []
        partial_matches: list[str] = []
        for node in G.nodes():
            low = node.lower()
            if any(low == term for term in terms):
                exact_matches.append(node)
            elif any(term in low for term in terms):
                partial_matches.append(node)

        exact_matches.sort(key=_node_priority, reverse=True)
        partial_matches.sort(key=_node_priority, reverse=True)
        matched_seeds = (exact_matches + partial_matches)[:max_nodes]
        if not matched_seeds:
            return nx.DiGraph()
        return _expand_from_seeds(matched_seeds, max_nodes)

    # 2. Suspicious-only filter
    if only_suspicious and signals:
        susp_seeds = [
            node
            for node, sig in sorted(
                signals.items(),
                key=lambda item: float(item[1].get("graph_risk_score", 0.0)),
                reverse=True,
            )
            if node in G and float(sig.get("graph_risk_score", 0.0)) > 0.0
        ]
        if susp_seeds:
            return _expand_from_seeds(susp_seeds[: max(2, max_nodes // 3)], max_nodes)

    # 3. Default compact overview: seed from top connected suspicious/hub node(s) and expand
    ranked_nodes = sorted(
        (n for n in G.nodes() if (G.in_degree(n) + G.out_degree(n)) >= 1),
        key=_node_priority,
        reverse=True,
    )
    if not ranked_nodes:
        return nx.DiGraph()

    # Start with top 2 seeds from distinct clusters if available, then expand neighbors
    top_seeds: list[str] = [ranked_nodes[0]]
    first_neighbors = set(G.successors(ranked_nodes[0])) | set(G.predecessors(ranked_nodes[0]))
    if max_nodes >= 10:
        for cand in ranked_nodes[1:]:
            if cand not in first_neighbors:
                top_seeds.append(cand)
                break

    sub = _expand_from_seeds(top_seeds, max_nodes)
    # If graph had small disconnected components, top up with highest ranked nodes
    if sub.number_of_nodes() < min(max_nodes, G.number_of_nodes()):
        chosen = set(sub.nodes())
        for n in ranked_nodes:
            if n not in chosen:
                chosen.add(n)
            if len(chosen) >= max_nodes:
                break
        sub = G.subgraph(chosen).copy()
    return sub


def serialize_graph_for_api(
    subgraph: nx.DiGraph,
    *,
    account_metrics: dict[str, dict[str, Any]] | None = None,
    node_to_community: dict[str, int] | None = None,
    account_signals: dict[str, dict[str, Any]] | None = None,
    suspicious_edges: set[tuple[str, str]] | None = None,
    cycle_edges: set[tuple[str, str]] | None = None,
    center_account_id: str | None = None,
) -> dict[str, Any]:
    """Convert a NetworkX DiGraph into API-ready node and edge lists for interactive UI."""
    metrics_map = account_metrics or {}
    comm_map = node_to_community or {}
    signal_map = account_signals or {}
    susp_edge_set = suspicious_edges or set()
    cycle_edge_set = cycle_edges or set()

    nodes_out: list[dict[str, Any]] = []
    for node_id, attrs in subgraph.nodes(data=True):
        m = metrics_map.get(node_id, {})
        sig = signal_map.get(node_id, {})
        g_score = round(float(sig.get("graph_risk_score", 0.0)), 4)
        nodes_out.append(
            {
                "id": node_id,
                "label": node_id,
                "account_type": attrs.get("account_type", "CUSTOMER"),
                "total_sent": round(float(attrs.get("total_sent", 0.0)), 2),
                "total_received": round(float(attrs.get("total_received", 0.0)), 2),
                "tx_count_out": int(attrs.get("tx_count_out", 0)),
                "tx_count_in": int(attrs.get("tx_count_in", 0)),
                "in_degree": int(m.get("in_degree", subgraph.in_degree(node_id))),
                "out_degree": int(m.get("out_degree", subgraph.out_degree(node_id))),
                "pagerank": round(float(m.get("pagerank", 0.0)), 6),
                "betweenness_centrality": round(float(m.get("betweenness_centrality", 0.0)), 6),
                "community_id": comm_map.get(node_id),
                "graph_risk_score": g_score,
                "is_suspicious": bool(sig.get("is_suspicious", False)),
                "indicators": list(sig.get("indicators", [])),
                "is_center": node_id == center_account_id,
            }
        )

    edges_out: list[dict[str, Any]] = []
    for u, v, attrs in subgraph.edges(data=True):
        is_cycle_edge = (u, v) in cycle_edge_set
        is_susp_edge = is_cycle_edge or (u, v) in susp_edge_set or int(attrs.get("fraud_tx_count", 0)) > 0
        edges_out.append(
            {
                "id": f"{u}->{v}",
                "source": u,
                "target": v,
                "weight": round(float(attrs.get("weight", 0.0)), 2),
                "tx_count": int(attrs.get("tx_count", 1)),
                "avg_amount": round(float(attrs.get("avg_amount", attrs.get("weight", 0.0))), 2),
                "transaction_types": list(attrs.get("transaction_types", [])),
                "first_timestamp": attrs.get("first_timestamp"),
                "last_timestamp": attrs.get("last_timestamp"),
                "timestamps": list(attrs.get("timestamps", [])),
                "transaction_ids": list(attrs.get("transaction_ids", [])),
                "in_cycle": is_cycle_edge,
                "is_suspicious": is_susp_edge,
            }
        )

    return {
        "node_count": len(nodes_out),
        "edge_count": len(edges_out),
        "nodes": nodes_out,
        "edges": edges_out,
    }
