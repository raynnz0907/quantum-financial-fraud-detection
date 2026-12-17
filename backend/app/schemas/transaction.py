"""Pydantic schemas for transaction endpoints."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TransactionItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_id: str
    dataset_id: int | None = None
    sender_account_id: str
    receiver_account_id: str
    amount: float
    transaction_type: str
    timestamp: datetime
    status: str
    is_fraud_label: int | None = None
    is_synthetic: bool
    risk_score: float | None = None
    risk_category: str | None = None
    is_suspicious: bool = False


class TransactionModelPredictionSchema(BaseModel):
    model_name: str
    model_type: str
    predicted_label: int
    probability_score: float | None = None
    anomaly_score: float | None = None
    graph_score: float | None = None
    execution_backend: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TransactionAlertSummarySchema(BaseModel):
    id: int
    risk_score: float
    severity: str
    status: str
    reasons: list[str] = Field(default_factory=list)
    explanation: dict[str, Any] = Field(default_factory=dict)
    transaction_path: list[str] = Field(default_factory=list)


class TransactionDetailResponse(TransactionItem):
    old_balance_orig: float | None = None
    new_balance_orig: float | None = None
    old_balance_dest: float | None = None
    new_balance_dest: float | None = None
    created_at: datetime
    model_predictions: list[TransactionModelPredictionSchema] = Field(default_factory=list)
    alert: TransactionAlertSummarySchema | None = None


class TransactionListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[TransactionItem]
