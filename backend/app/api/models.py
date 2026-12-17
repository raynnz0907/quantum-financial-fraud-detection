"""Machine learning training and comparison routes (skeleton for ML milestones)."""

from fastapi import APIRouter, Depends

from backend.app.core.security import verify_api_key
from backend.app.schemas.common import MilestoneStubResponse

router = APIRouter(prefix="/models", tags=["Machine Learning"])


@router.get("/performance", response_model=MilestoneStubResponse)
def get_model_performance() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Model performance metrics will be available after Classical & Quantum ML milestones.",
        endpoint="/api/models/performance",
    )


@router.get("/comparison", response_model=MilestoneStubResponse)
def get_model_comparison() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Classical vs. Quantum VQC comparison will be available after Quantum ML milestone.",
        endpoint="/api/models/comparison",
    )


@router.post("/train", response_model=MilestoneStubResponse, dependencies=[Depends(verify_api_key)])
def train_models() -> MilestoneStubResponse:
    return MilestoneStubResponse(
        status="pending_milestone",
        message="Model training endpoint will be wired in Classical & Quantum ML milestones.",
        endpoint="/api/models/train",
    )
