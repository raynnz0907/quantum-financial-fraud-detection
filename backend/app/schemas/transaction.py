"""Pydantic schemas for transaction endpoints."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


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


class TransactionDetailResponse(TransactionItem):
    old_balance_orig: float | None = None
    new_balance_orig: float | None = None
    old_balance_dest: float | None = None
    new_balance_dest: float | None = None
    created_at: datetime


class TransactionListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[TransactionItem]
