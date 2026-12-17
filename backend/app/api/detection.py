"""Fraud detection, explainable alert management, and threshold config API routes."""

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.app.core.security import verify_api_key
from backend.app.database.session import get_db
from backend.app.schemas.detection import (
    DetectionSummaryResponse,
    FraudAlertItemSchema,
    FraudAlertListResponse,
    RunDetectionRequest,
    RunDetectionResponse,
    ThresholdConfigSchema,
    ThresholdConfigUpdateRequest,
    UpdateAlertRequest,
)
from backend.app.services.detection_service import (
    export_alerts_csv,
    get_detection_config,
    get_detection_summary,
    list_fraud_alerts,
    run_multi_layer_detection,
    update_detection_config,
    update_fraud_alert,
)

router = APIRouter(prefix="/detection", tags=["Fraud Detection"])


@router.post(
    "/run",
    response_model=RunDetectionResponse,
    dependencies=[Depends(verify_api_key)],
)
def run_detection(
    payload: RunDetectionRequest = Body(default_factory=RunDetectionRequest),
    db: Session = Depends(get_db),
) -> RunDetectionResponse:
    """Execute unified multi-layer risk scoring and generate explainable AML alerts."""
    try:
        result = run_multi_layer_detection(
            db,
            low_max=payload.low_max,
            medium_max=payload.medium_max,
            anomaly_threshold=payload.anomaly_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return RunDetectionResponse(**result)


@router.get("/alerts", response_model=FraudAlertListResponse)
def get_alerts(
    status_filter: str | None = Query(default=None, alias="status"),
    severity: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> FraudAlertListResponse:
    """List explainable fraud & AML alerts sorted by risk score."""
    data = list_fraud_alerts(db, status_filter=status_filter, severity_filter=severity, limit=limit)
    return FraudAlertListResponse(**data)


@router.patch(
    "/alerts/{alert_id}",
    response_model=FraudAlertItemSchema,
    dependencies=[Depends(verify_api_key)],
)
def patch_alert(
    alert_id: int,
    payload: UpdateAlertRequest,
    db: Session = Depends(get_db),
) -> FraudAlertItemSchema:
    """Update analyst investigation status or notes for a fraud alert."""
    updated = update_fraud_alert(
        db,
        alert_id,
        status_value=payload.status,
        analyst_notes=payload.analyst_notes,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert id {alert_id} not found.",
        )
    return FraudAlertItemSchema(**updated)


@router.get("/summary", response_model=DetectionSummaryResponse)
def detection_summary(db: Session = Depends(get_db)) -> DetectionSummaryResponse:
    """Return aggregate risk scoring, alert, and volume trend summary."""
    return DetectionSummaryResponse(**get_detection_summary(db))


@router.get("/config", response_model=ThresholdConfigSchema)
def read_detection_config() -> ThresholdConfigSchema:
    """Return current risk tier and quantum simulation configuration."""
    return ThresholdConfigSchema(**get_detection_config())


@router.put(
    "/config",
    response_model=ThresholdConfigSchema,
    dependencies=[Depends(verify_api_key)],
)
def save_detection_config(payload: ThresholdConfigUpdateRequest) -> ThresholdConfigSchema:
    """Persist updated risk scoring and quantum simulation configuration."""
    updated = update_detection_config(payload.model_dump())
    return ThresholdConfigSchema(**updated)


@router.get("/export-csv")
def download_alerts_csv(db: Session = Depends(get_db)) -> Response:
    """Export all generated fraud alerts as a downloadable CSV report."""
    csv_text = export_alerts_csv(db)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="finintel_fraud_alerts_report.csv"'},
    )
