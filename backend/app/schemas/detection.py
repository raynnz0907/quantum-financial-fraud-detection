"""Pydantic schemas for multi-layer fraud risk scoring, alerts, and configuration."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ThresholdConfigSchema(BaseModel):
    low_max: int = Field(default=39, ge=10, le=60)
    medium_max: int = Field(default=69, ge=30, le=95)
    anomaly_threshold: float = Field(default=0.65, ge=0.05, le=0.99)
    quantum_max_qubits: int = Field(default=8, ge=4, le=12)
    quantum_subset_size: int = Field(default=400, ge=20, le=1000)


class ThresholdConfigUpdateRequest(BaseModel):
    low_max: int | None = Field(default=None, ge=10, le=60)
    medium_max: int | None = Field(default=None, ge=30, le=95)
    anomaly_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    quantum_max_qubits: int | None = Field(default=None, ge=4, le=12)
    quantum_subset_size: int | None = Field(default=None, ge=20, le=1000)


class RunDetectionRequest(BaseModel):
    low_max: int | None = Field(default=None, ge=10, le=60)
    medium_max: int | None = Field(default=None, ge=30, le=95)
    anomaly_threshold: float | None = Field(default=None, ge=0.05, le=0.99)


class RunDetectionResponse(BaseModel):
    transactions_scored: int
    alerts_generated: int
    high_risk_transactions: int
    medium_risk_transactions: int
    high_risk_accounts: int
    thresholds: ThresholdConfigSchema


class FraudAlertItemSchema(BaseModel):
    id: int
    transaction_id: str
    account_id: str | None = None
    sender_account_id: str
    receiver_account_id: str
    amount: float
    transaction_type: str
    timestamp: datetime
    risk_score: float
    risk_category: str
    severity: str
    status: str
    reasons: list[str] = Field(default_factory=list)
    explanation: dict[str, Any] = Field(default_factory=dict)
    transaction_path: list[str] = Field(default_factory=list)
    analyst_notes: str | None = None
    created_at: datetime
    updated_at: datetime


class FraudAlertListResponse(BaseModel):
    total: int
    items: list[FraudAlertItemSchema] = Field(default_factory=list)


class UpdateAlertRequest(BaseModel):
    status: Literal["New", "Under Investigation", "Reviewed", "Resolved"] | None = None
    analyst_notes: str | None = Field(default=None, max_length=2000)


class VolumeTrendPointSchema(BaseModel):
    period: str
    total_volume: float
    tx_count: int
    suspicious_count: int


class DetectionSummaryResponse(BaseModel):
    total_transactions: int
    total_accounts: int
    total_volume: float
    suspicious_transactions: int
    high_risk_accounts: int
    medium_risk_accounts: int
    low_risk_accounts: int
    total_alerts: int
    high_alerts: int
    medium_alerts: int
    open_alerts: int
    detection_rate_pct: float
    volume_trends: list[VolumeTrendPointSchema] = Field(default_factory=list)
    thresholds: ThresholdConfigSchema
