"""Pydantic schemas for dataset upload and summary endpoints."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DatasetQualityReportSchema(BaseModel):
    source_format: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    duplicate_rows: int
    missing_values_count: int
    missing_by_column: dict[str, int] = Field(default_factory=dict)
    fraud_count: int = 0
    has_fraud_labels: bool = False
    date_range_start: datetime | None = None
    date_range_end: datetime | None = None
    column_mapping: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class DatasetInfoSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    filename: str
    source_format: str
    is_synthetic: bool
    total_rows: int
    valid_rows: int
    invalid_rows: int
    duplicate_rows: int
    missing_values_count: int
    fraud_count: int
    date_range_start: datetime | None = None
    date_range_end: datetime | None = None
    created_at: datetime


class DatasetUploadResponse(BaseModel):
    dataset: DatasetInfoSchema
    inserted_transactions: int
    skipped_existing_transactions: int
    accounts_upserted: int
    quality_report: DatasetQualityReportSchema


class DatasetSummaryResponse(BaseModel):
    total_datasets: int
    total_transactions: int
    total_accounts: int
    total_fraud_labeled: int
    total_volume: float
    transaction_type_breakdown: dict[str, int]
    latest_dataset: DatasetInfoSchema | None = None
    datasets: list[DatasetInfoSchema] = Field(default_factory=list)
    database_backend: str


class RawFileItemSchema(BaseModel):
    filename: str
    size_mb: float


class RawFilesResponse(BaseModel):
    files: list[RawFileItemSchema] = Field(default_factory=list)


class LoadRawDatasetRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    max_rows: int = Field(default=25000, ge=10, le=100000)
    dataset_name: str | None = None
    is_synthetic: bool = False
    replace_existing: bool = False
