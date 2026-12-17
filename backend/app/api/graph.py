"""Graph analytics API routes powered by NetworkX."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.schemas.graph import GraphOverviewResponse, GraphSuspiciousPatternsResponse
from backend.app.services.graph_service import (
    get_graph_overview_payload,
    get_suspicious_patterns_payload,
)

router = APIRouter(prefix="/graph", tags=["Graph Analytics"])


@router.get("/overview", response_model=GraphOverviewResponse)
def graph_overview(
    max_nodes: int = Query(default=12, ge=3, le=300),
    only_suspicious: bool = Query(default=False),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> GraphOverviewResponse:
    """Return transaction network summary, communities, centrality hubs, and interactive graph nodes/edges."""
    payload = get_graph_overview_payload(
        db,
        max_nodes=max_nodes,
        only_suspicious=only_suspicious,
        search=search,
    )
    return GraphOverviewResponse(**payload)


@router.get("/suspicious-patterns", response_model=GraphSuspiciousPatternsResponse)
def graph_suspicious_patterns(
    max_nodes: int = Query(default=100, ge=10, le=300),
    db: Session = Depends(get_db),
) -> GraphSuspiciousPatternsResponse:
    """Return detected circular loops, suspicious intermediaries, layering chains, and subgraph data."""
    payload = get_suspicious_patterns_payload(db, max_nodes=max_nodes)
    return GraphSuspiciousPatternsResponse(**payload)
