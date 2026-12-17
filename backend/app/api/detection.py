"""Fraud detection and alert API routes (skeleton for scoring milestone)."""

from fastapi import APIRouter, Depends

from backend.app.core.security import verify_api_key
from backend.app.schemas.common import MilestoneStubResponse

router = APIRouter(prefix="/detection", tags=["Fraud Detection"])


@router.post("/run", response_model=MilestoneStubResponse, dependencies=[Depends(verify_api_key)])
def run_detection() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Multi-layer fraud risk scoring pipeline will be enabled after ML & Graph milestones.",
        endpoint="/api/detection/run",
    )


@router.get("/alerts", response_model=MilestoneStubResponse)
def list_alerts() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Explainable fraud alerts will be populated once detection scoring is enabled.",
        endpoint="/api/detection/alerts",
    )


@router.get("/summary", response_model=MilestoneStubResponse)
def detection_summary() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Detection summary will be populated once detection scoring is enabled.",
        endpoint="/api/detection/summary",
    )
