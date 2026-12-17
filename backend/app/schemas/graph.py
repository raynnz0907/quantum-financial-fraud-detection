"""Pydantic schemas for NetworkX transaction graph analytics and account ego-networks."""

from typing import Any

from pydantic import BaseModel, Field


class GraphNodeSchema(BaseModel):
    id: str
    label: str
    account_type: str
    total_sent: float
    total_received: float
    tx_count_out: int
    tx_count_in: int
    in_degree: int
    out_degree: int
    pagerank: float
    betweenness_centrality: float
    community_id: int | None = None
    graph_risk_score: float = 0.0
    is_suspicious: bool = False
    indicators: list[str] = Field(default_factory=list)
    is_center: bool = False


class GraphEdgeSchema(BaseModel):
    id: str
    source: str
    target: str
    weight: float
    tx_count: int
    avg_amount: float
    transaction_types: list[str] = Field(default_factory=list)
    first_timestamp: str | None = None
    last_timestamp: str | None = None
    timestamps: list[str] = Field(default_factory=list)
    transaction_ids: list[str] = Field(default_factory=list)
    in_cycle: bool = False
    is_suspicious: bool = False


class InteractiveGraphPayloadSchema(BaseModel):
    node_count: int
    edge_count: int
    nodes: list[GraphNodeSchema] = Field(default_factory=list)
    edges: list[GraphEdgeSchema] = Field(default_factory=list)


class CommunitySummarySchema(BaseModel):
    community_id: int
    size: int
    edge_count: int
    total_volume: float
    sample_accounts: list[str] = Field(default_factory=list)


class GraphOverviewResponse(BaseModel):
    has_data: bool
    total_nodes: int
    total_edges: int
    total_volume: float
    weakly_connected_components: int
    strongly_connected_components: int
    non_trivial_sccs: int
    community_count: int
    circular_loops_count: int
    suspicious_intermediaries_count: int
    layering_chains_count: int
    communities: list[CommunitySummarySchema] = Field(default_factory=list)
    multi_sender_receivers: list[dict[str, Any]] = Field(default_factory=list)
    multi_destination_senders: list[dict[str, Any]] = Field(default_factory=list)
    top_centrality_accounts: list[dict[str, Any]] = Field(default_factory=list)
    graph: InteractiveGraphPayloadSchema
    governance_note: str = (
        "High node degree or centrality alone does not classify an account as fraudulent."
    )


class GraphSuspiciousPatternsResponse(BaseModel):
    has_data: bool
    circular_transactions: list[dict[str, Any]] = Field(default_factory=list)
    suspicious_intermediaries: list[dict[str, Any]] = Field(default_factory=list)
    layering_chains: list[dict[str, Any]] = Field(default_factory=list)
    suspicious_accounts_count: int = 0
    suspicious_graph: InteractiveGraphPayloadSchema


class AccountNetworkResponse(BaseModel):
    account_id: str
    account_type: str
    community_id: int | None = None
    degree_metrics: dict[str, Any] = Field(default_factory=dict)
    graph_risk_score: float = 0.0
    is_suspicious: bool = False
    indicators: list[str] = Field(default_factory=list)
    suspicious_paths: list[list[str]] = Field(default_factory=list)
    connected_accounts: list[dict[str, Any]] = Field(default_factory=list)
    incoming_transactions: list[dict[str, Any]] = Field(default_factory=list)
    outgoing_transactions: list[dict[str, Any]] = Field(default_factory=list)
    ego_graph: InteractiveGraphPayloadSchema
