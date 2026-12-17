"""Node degree, centrality, hub identification, and community detection metrics."""

from __future__ import annotations

from typing import Any

import networkx as nx


def compute_account_metrics(
    G: nx.DiGraph,
    *,
    betweenness_exact_threshold: int = 400,
    betweenness_sample_k: int = 150,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute degree, weighted volume, PageRank, and scalable betweenness centrality."""
    n = G.number_of_nodes()
    if n == 0:
        return {}

    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    in_vol = dict(G.in_degree(weight="weight"))
    out_vol = dict(G.out_degree(weight="weight"))
    denom = max(n - 1, 1)

    try:
        pagerank = nx.pagerank(G, weight="weight", max_iter=50, tol=1e-4)
    except nx.PowerIterationFailedConvergence:
        pagerank = {node: 1.0 / n for node in G.nodes()}

    # Compute betweenness on the connected active core so 50k+ transaction graphs stay fast
    betweenness: dict[str, float] = {node: 0.0 for node in G.nodes()}
    if n <= betweenness_exact_threshold:
        betweenness = nx.betweenness_centrality(G, normalized=True)
    else:
        # Only nodes with degree >= 2 can ever lie on an intermediate shortest path
        active_nodes = [node for node in G.nodes() if (in_deg[node] + out_deg[node]) >= 2]
        if len(active_nodes) >= 3:
            core = G.subgraph(active_nodes)
            if core.number_of_nodes() <= betweenness_exact_threshold:
                core_btw = nx.betweenness_centrality(core, normalized=True)
            else:
                k = min(betweenness_sample_k, core.number_of_nodes())
                core_btw = nx.betweenness_centrality(core, k=k, normalized=True, seed=seed)
            betweenness.update(core_btw)

    metrics: dict[str, dict[str, Any]] = {}
    for node in G.nodes():
        ind = int(in_deg.get(node, 0))
        outd = int(out_deg.get(node, 0))
        inv = float(in_vol.get(node, 0.0))
        outv = float(out_vol.get(node, 0.0))
        metrics[node] = {
            "account_id": node,
            "in_degree": ind,
            "out_degree": outd,
            "total_degree": ind + outd,
            "in_volume": round(inv, 2),
            "out_volume": round(outv, 2),
            "total_volume": round(inv + outv, 2),
            "in_degree_centrality": round(ind / denom, 6),
            "out_degree_centrality": round(outd / denom, 6),
            "pagerank": round(float(pagerank.get(node, 0.0)), 6),
            "betweenness_centrality": round(float(betweenness.get(node, 0.0)), 6),
        }
    return metrics


def detect_communities(
    G: nx.DiGraph,
    *,
    max_communities: int = 25,
) -> dict[str, Any]:
    """Identify weakly connected components and modularity communities of accounts."""
    if G.number_of_nodes() == 0:
        return {
            "weakly_connected_components": 0,
            "strongly_connected_components": 0,
            "non_trivial_sccs": 0,
            "community_count": 0,
            "node_to_community": {},
            "communities": [],
        }

    wccs = list(nx.weakly_connected_components(G))
    sccs = list(nx.strongly_connected_components(G))
    non_trivial_sccs = [c for c in sccs if len(c) >= 2]

    undirected = G.to_undirected()
    node_to_comm: dict[str, int] = {}
    communities_list: list[dict[str, Any]] = []

    # Run greedy modularity on components with >= 3 nodes (keeps large PaySim graphs fast and clean)
    comm_idx = 0
    if undirected.number_of_nodes() <= 4000 and undirected.number_of_edges() > 0:
        raw_comms = list(nx.community.greedy_modularity_communities(undirected, weight="weight"))
        raw_comms.sort(key=len, reverse=True)
        for members in raw_comms:
            cid = comm_idx
            comm_idx += 1
            for m in members:
                node_to_comm[m] = cid
            if len(communities_list) < max_communities:
                sub = G.subgraph(members)
                total_vol = sum(float(d.get("weight", 0.0)) for _, _, d in sub.edges(data=True))
                communities_list.append(
                    {
                        "community_id": cid,
                        "size": len(members),
                        "edge_count": sub.number_of_edges(),
                        "total_volume": round(total_vol, 2),
                        "sample_accounts": sorted(members)[:10],
                    }
                )
    else:
        # On massive sparse graphs, partition non-trivial WCCs (>= 3 nodes) with greedy modularity
        sorted_wccs = sorted(wccs, key=len, reverse=True)
        for comp in sorted_wccs:
            if len(comp) >= 3:
                comp_undir = undirected.subgraph(comp)
                if len(comp) >= 5 and comp_undir.number_of_edges() > 0:
                    sub_comms = list(
                        nx.community.greedy_modularity_communities(comp_undir, weight="weight")
                    )
                else:
                    sub_comms = [comp]
                for members in sorted(sub_comms, key=len, reverse=True):
                    cid = comm_idx
                    comm_idx += 1
                    for m in members:
                        node_to_comm[m] = cid
                    if len(communities_list) < max_communities:
                        sub = G.subgraph(members)
                        total_vol = sum(
                            float(d.get("weight", 0.0)) for _, _, d in sub.edges(data=True)
                        )
                        communities_list.append(
                            {
                                "community_id": cid,
                                "size": len(members),
                                "edge_count": sub.number_of_edges(),
                                "total_volume": round(total_vol, 2),
                                "sample_accounts": sorted(members)[:10],
                            }
                        )
            else:
                cid = comm_idx
                comm_idx += 1
                for m in comp:
                    node_to_comm[m] = cid

    return {
        "weakly_connected_components": len(wccs),
        "strongly_connected_components": len(sccs),
        "non_trivial_sccs": len(non_trivial_sccs),
        "community_count": comm_idx,
        "node_to_community": node_to_comm,
        "communities": communities_list,
    }


def identify_degree_hubs(
    G: nx.DiGraph,
    metrics: dict[str, dict[str, Any]],
    *,
    min_degree: int = 2,
    top_k: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    """Identify multi-sender receiver hubs and multi-destination sender hubs.

    Note: High degree or centrality alone does NOT indicate fraud (e.g., merchants/payroll hubs).
    """
    fan_in_candidates = [
        {
            "account_id": node,
            "account_type": G.nodes[node].get("account_type", "CUSTOMER"),
            "unique_senders": m["in_degree"],
            "out_degree": m["out_degree"],
            "in_volume": m["in_volume"],
            "out_volume": m["out_volume"],
            "pagerank": m["pagerank"],
            "note": "High fan-in structural hub; requires behavioural/flow checks before flagging.",
        }
        for node, m in metrics.items()
        if m["in_degree"] >= min_degree
    ]
    fan_in_candidates.sort(key=lambda item: (item["unique_senders"], item["in_volume"]), reverse=True)

    fan_out_candidates = [
        {
            "account_id": node,
            "account_type": G.nodes[node].get("account_type", "CUSTOMER"),
            "unique_receivers": m["out_degree"],
            "in_degree": m["in_degree"],
            "out_volume": m["out_volume"],
            "in_volume": m["in_volume"],
            "pagerank": m["pagerank"],
            "note": "High fan-out structural hub; requires behavioural/flow checks before flagging.",
        }
        for node, m in metrics.items()
        if m["out_degree"] >= min_degree
    ]
    fan_out_candidates.sort(key=lambda item: (item["unique_receivers"], item["out_volume"]), reverse=True)

    top_centrality = sorted(
        metrics.values(),
        key=lambda m: (m["betweenness_centrality"], m["pagerank"], m["total_degree"]),
        reverse=True,
    )[:top_k]

    return {
        "multi_sender_receivers": fan_in_candidates[:top_k],
        "multi_destination_senders": fan_out_candidates[:top_k],
        "top_centrality_accounts": top_centrality,
    }
