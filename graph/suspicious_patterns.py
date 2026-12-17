"""Graph-based suspicious pattern detectors: cycles, intermediaries, funneling, and layering."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx
import pandas as pd


def detect_circular_transactions(
    G: nx.DiGraph,
    *,
    max_cycle_length: int = 6,
    max_cycles: int = 30,
) -> list[dict[str, Any]]:
    """Detect directed circular transaction loops (A -> B -> ... -> A) inside SCCs."""
    if G.number_of_nodes() == 0:
        return []

    cycles_found: list[dict[str, Any]] = []
    sccs = [c for c in nx.strongly_connected_components(G) if len(c) >= 2]
    sccs.sort(key=len, reverse=True)

    for comp in sccs:
        # Cap individual SCC expansion if huge
        sub = G.subgraph(comp)
        for cycle in nx.simple_cycles(sub, length_bound=max_cycle_length):
            if len(cycle) < 2:
                continue
            closed_path = cycle + [cycle[0]]
            edge_weights = [
                float(G[closed_path[i]][closed_path[i + 1]].get("weight", 0.0))
                for i in range(len(cycle))
            ]
            total_amt = round(sum(edge_weights), 2)
            min_amt = round(min(edge_weights), 2) if edge_weights else 0.0
            max_amt = max(edge_weights) if edge_weights else 1.0
            retention_ratio = round(min_amt / max(max_amt, 1.0), 4)
            tx_ids: list[str] = []
            for i in range(len(cycle)):
                tx_ids.extend(G[closed_path[i]][closed_path[i + 1]].get("transaction_ids", [])[:3])

            cycles_found.append(
                {
                    "cycle_id": f"CYCLE_{len(cycles_found) + 1:03d}",
                    "length": len(cycle),
                    "accounts": cycle,
                    "path": closed_path,
                    "total_cycled_amount": total_amt,
                    "bottleneck_amount": min_amt,
                    "amount_retention_ratio": retention_ratio,
                    "transaction_ids": tx_ids,
                    "reason": f"Circular fund movement loop across {len(cycle)} accounts",
                }
            )
            if len(cycles_found) >= max_cycles:
                break
        if len(cycles_found) >= max_cycles:
            break

    cycles_found.sort(key=lambda c: c["total_cycled_amount"], reverse=True)
    return cycles_found


def detect_suspicious_intermediaries(
    G: nx.DiGraph,
    metrics: dict[str, dict[str, Any]],
    *,
    min_pass_through_ratio: float = 0.45,
    top_k: int = 25,
) -> list[dict[str, Any]]:
    """Detect intermediary / mule accounts using pass-through flow + structural bridging.

    Avoids flagging accounts solely for high degree: requires both incoming AND outgoing
    flows with substantial pass-through balance or multi-source funneling into cash-out/transfer.
    """
    intermediaries: list[dict[str, Any]] = []

    for node, m in metrics.items():
        in_deg = int(m["in_degree"])
        out_deg = int(m["out_degree"])
        in_vol = float(m["in_volume"])
        out_vol = float(m["out_volume"])
        if in_deg == 0 or out_deg == 0 or in_vol <= 0 or out_vol <= 0:
            continue

        pass_through_ratio = min(in_vol, out_vol) / max(in_vol, out_vol)
        if pass_through_ratio < min_pass_through_ratio:
            continue

        # Check transaction types leaving the account (TRANSFER / CASH_OUT indicates pass-through/drain)
        out_types: set[str] = set()
        for succ in G.successors(node):
            out_types.update(G[node][succ].get("transaction_types", []))

        has_funnel_in = in_deg >= 2
        has_scatter_out = out_deg >= 2
        has_bridge_centrality = float(m["betweenness_centrality"]) > 0.0
        has_drain_type = bool(out_types & {"TRANSFER", "CASH_OUT"})

        # Require structural intermediary evidence beyond simple 1-in 1-out normal payments
        if not (has_funnel_in or has_scatter_out or (has_bridge_centrality and has_drain_type)):
            continue

        # Legitimate merchants typically have high in_deg and zero/low out_deg, or very low pass-through
        account_type = G.nodes[node].get("account_type", "CUSTOMER")
        if account_type == "MERCHANT" and not has_drain_type and pass_through_ratio < 0.7:
            continue

        score = 0.35 * pass_through_ratio
        if has_funnel_in:
            score += min(0.25, 0.07 * in_deg)
        if has_scatter_out:
            score += min(0.20, 0.06 * out_deg)
        if has_drain_type:
            score += 0.15
        if has_bridge_centrality:
            score += min(0.15, float(m["betweenness_centrality"]) * 5.0)
        score = round(min(1.0, score), 4)

        reasons: list[str] = [
            f"High pass-through flow ratio ({pass_through_ratio:.2f}) between incoming and outgoing transfers"
        ]
        if has_funnel_in:
            reasons.append(f"Receives funds from {in_deg} distinct sender accounts")
        if has_scatter_out:
            reasons.append(f"Distributes funds to {out_deg} destination accounts")
        if has_drain_type:
            reasons.append(f"Outgoing activity uses {', '.join(sorted(out_types & {'TRANSFER', 'CASH_OUT'}))}")

        intermediaries.append(
            {
                "account_id": node,
                "account_type": account_type,
                "intermediary_score": score,
                "in_degree": in_deg,
                "out_degree": out_deg,
                "in_volume": round(in_vol, 2),
                "out_volume": round(out_vol, 2),
                "pass_through_ratio": round(pass_through_ratio, 4),
                "betweenness_centrality": m["betweenness_centrality"],
                "incoming_accounts": list(G.predecessors(node))[:15],
                "outgoing_accounts": list(G.successors(node))[:15],
                "reasons": reasons,
            }
        )

    intermediaries.sort(key=lambda item: (item["intermediary_score"], item["in_volume"]), reverse=True)
    return intermediaries[:top_k]


def detect_layering_chains(
    G: nx.DiGraph,
    df: pd.DataFrame,
    *,
    min_hops: int = 3,
    max_hops: int = 5,
    max_chains: int = 25,
) -> list[dict[str, Any]]:
    """Detect sequential multi-hop money movement chains (A -> B -> C -> D...) obscuring origin.

    Checks temporal ordering (t_i <= t_{i+1}) and amount preservation (0.45 <= a_{i+1}/a_i <= 1.25).
    """
    if G.number_of_nodes() == 0 or df.empty:
        return []

    # Candidate edges are TRANSFER/CASH_OUT or edges where endpoints have pass-through structure
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)

    # Index outgoing transfers by sender account for fast bounded DFS
    out_edges: dict[str, list[tuple[str, float, pd.Timestamp, str, str]]] = defaultdict(list)
    for row in work.itertuples(index=False):
        sender = str(row.sender_account_id)
        receiver = str(row.receiver_account_id)
        if sender == receiver:
            continue
        # Require sender or receiver to participate in at least 2 total directed edges to avoid trivial leaf scans
        if (G.in_degree(sender) + G.out_degree(sender)) < 2 and (G.in_degree(receiver) + G.out_degree(receiver)) < 2:
            continue
        tx_type = str(getattr(row, "transaction_type", "TRANSFER")).upper()
        if tx_type in ("PAYMENT", "CASH_IN"):
            continue
        out_edges[sender].append(
            (receiver, float(row.amount), row.timestamp, str(row.transaction_id), tx_type)
        )

    for sender in out_edges:
        out_edges[sender].sort(key=lambda item: item[2])

    chains: list[dict[str, Any]] = []
    seen_node_paths: set[tuple[str, ...]] = set()

    # Start DFS only from origin nodes or intermediary chain starters with outgoing edges
    candidate_starters = sorted(
        out_edges.keys(),
        key=lambda acc: (G.out_degree(acc) + G.in_degree(acc), G.nodes[acc].get("total_sent", 0.0)),
        reverse=True,
    )[:300]

    for start_acc in candidate_starters:
        if len(chains) >= max_chains:
            break
        for recv1, amt1, ts1, txid1, _ in out_edges[start_acc][:10]:
            if len(chains) >= max_chains:
                break
            stack: list[tuple[list[str], list[float], pd.Timestamp, list[str]]] = [
                ([start_acc, recv1], [amt1], ts1, [txid1])
            ]
            while stack and len(chains) < max_chains:
                path, amts, last_ts, tx_ids = stack.pop()
                hops = len(path) - 1
                if hops >= min_hops:
                    key = tuple(path)
                    if key not in seen_node_paths:
                        seen_node_paths.add(key)
                        chains.append(
                            {
                                "chain_id": f"LAYER_{len(chains) + 1:03d}",
                                "hops": hops,
                                "path": path,
                                "amounts": [round(a, 2) for a in amts],
                                "initial_amount": round(amts[0], 2),
                                "final_amount": round(amts[-1], 2),
                                "retention_ratio": round(amts[-1] / max(amts[0], 1.0), 4),
                                "transaction_ids": tx_ids,
                                "reason": f"{hops}-hop sequential layering flow across {len(path)} accounts",
                            }
                        )
                        continue
                if hops >= max_hops:
                    continue

                curr = path[-1]
                prev_amt = amts[-1]
                for nxt, nxt_amt, nxt_ts, nxt_txid, _ in out_edges.get(curr, [])[:8]:
                    if nxt in path:
                        continue
                    if nxt_ts < last_ts:
                        continue
                    ratio = nxt_amt / max(prev_amt, 1.0)
                    if 0.45 <= ratio <= 1.25:
                        stack.append(
                            (path + [nxt], amts + [nxt_amt], nxt_ts, tx_ids + [nxt_txid])
                        )

    chains.sort(key=lambda c: (c["hops"], c["initial_amount"]), reverse=True)
    return chains[:max_chains]


def compute_graph_risk_signals(
    G: nx.DiGraph,
    df: pd.DataFrame,
    metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Combine circular, intermediary, and layering detections into account/tx graph risk signals."""
    cycles = detect_circular_transactions(G)
    intermediaries = detect_suspicious_intermediaries(G, metrics)
    layering_chains = detect_layering_chains(G, df)

    account_signals: dict[str, dict[str, Any]] = {}
    suspicious_edges: set[tuple[str, str]] = set()
    cycle_edges: set[tuple[str, str]] = set()
    tx_to_paths: dict[str, list[list[str]]] = defaultdict(list)

    def _ensure_acc(acc_id: str) -> dict[str, Any]:
        sig = account_signals.get(acc_id)
        if sig is None:
            sig = {
                "graph_risk_score": 0.0,
                "is_suspicious": False,
                "indicators": [],
                "suspicious_paths": [],
            }
            account_signals[acc_id] = sig
        return sig

    # 1. Circular loops
    for cyc in cycles:
        path = cyc["path"]
        for i in range(len(path) - 1):
            edge_pair = (path[i], path[i + 1])
            suspicious_edges.add(edge_pair)
            cycle_edges.add(edge_pair)
        for tx_id in cyc["transaction_ids"]:
            tx_to_paths[tx_id].append(path)
        for acc in cyc["accounts"]:
            sig = _ensure_acc(acc)
            sig["graph_risk_score"] = min(1.0, sig["graph_risk_score"] + 0.55)
            sig["is_suspicious"] = True
            msg = f"Involved in circular transaction loop ({' -> '.join(path)})"
            if msg not in sig["indicators"]:
                sig["indicators"].append(msg)
            if path not in sig["suspicious_paths"]:
                sig["suspicious_paths"].append(path)

    # 2. Suspicious intermediaries
    for inter in intermediaries:
        acc = inter["account_id"]
        sig = _ensure_acc(acc)
        sig["graph_risk_score"] = min(1.0, max(sig["graph_risk_score"], float(inter["intermediary_score"])))
        sig["is_suspicious"] = True
        for reason in inter["reasons"]:
            if reason not in sig["indicators"]:
                sig["indicators"].append(reason)
        for src in inter["incoming_accounts"]:
            if G.has_edge(src, acc):
                suspicious_edges.add((src, acc))
        for dst in inter["outgoing_accounts"]:
            if G.has_edge(acc, dst):
                suspicious_edges.add((acc, dst))

    # 3. Layering chains
    for chain in layering_chains:
        path = chain["path"]
        for i in range(len(path) - 1):
            suspicious_edges.add((path[i], path[i + 1]))
        for tx_id in chain["transaction_ids"]:
            tx_to_paths[tx_id].append(path)
        for acc in path:
            sig = _ensure_acc(acc)
            sig["graph_risk_score"] = min(1.0, sig["graph_risk_score"] + 0.40)
            sig["is_suspicious"] = True
            msg = f"Part of {chain['hops']}-hop layering chain ({' -> '.join(path)})"
            if msg not in sig["indicators"]:
                sig["indicators"].append(msg)
            if path not in sig["suspicious_paths"]:
                sig["suspicious_paths"].append(path)

    return {
        "circular_transactions": cycles,
        "suspicious_intermediaries": intermediaries,
        "layering_chains": layering_chains,
        "account_signals": account_signals,
        "suspicious_edges": suspicious_edges,
        "cycle_edges": cycle_edges,
        "transaction_paths": dict(tx_to_paths),
    }
