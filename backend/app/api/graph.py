"""Graph analytics API routes (skeleton for NetworkX milestone)."""

from fastapi import APIRouter

from backend.app.schemas.common import MilestoneStubResponse

router = APIRouter(prefix="/graph", tags=["Graph Analytics"])


@router.get("/overview", response_model=MilestoneStubResponse)
def graph_overview() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Transaction network overview will be enabled in the Graph Analysis milestone.",
        endpoint="/api/graph/overview",
    )


@router.get("/suspicious-patterns", response_model=MilestoneStubResponse)
def graph_suspicious_patterns() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Circular & layering pattern detection will be enabled in the Graph Analysis milestone.",
        endpoint="/api/graph/suspicious-patterns",
    )
