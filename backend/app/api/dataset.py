"""Dataset upload, raw dataset ingestion, and summary API routes."""

from typing import Any

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.core.security import read_validated_csv_upload, verify_api_key
from backend.app.database.session import get_db
from backend.app.schemas.dataset import DatasetSummaryResponse, DatasetUploadResponse
from backend.app.services.dataset_service import (
    get_dataset_summary,
    ingest_csv_dataset,
    ingest_raw_dataset_subset,
    list_raw_dataset_files,
)
from ml.preprocessing.data_loader import DatasetValidationError

router = APIRouter(prefix="/dataset", tags=["Dataset"])


class LoadRawDatasetRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    max_rows: int = Field(default=5000, ge=100, le=100000)
    dataset_name: str | None = None
    is_synthetic: bool = True


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: str | None = Form(default=None),
    is_synthetic: bool = Form(default=False),
    db: Session = Depends(get_db),
) -> DatasetUploadResponse:
    """Upload, validate, and ingest a CSV transaction dataset."""
    safe_name, raw_bytes = await read_validated_csv_upload(file)
    try:
        result = ingest_csv_dataset(
            db,
            filename=safe_name,
            raw_bytes=raw_bytes,
            dataset_name=dataset_name,
            is_synthetic=is_synthetic,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return DatasetUploadResponse(**result)


@router.get("/raw-files")
def get_raw_datasets() -> dict[str, list[dict[str, Any]]]:
    """List raw CSV datasets available in data/raw/."""
    return {"files": list_raw_dataset_files()}


@router.post(
    "/load-raw",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
def load_raw_dataset(
    payload: LoadRawDatasetRequest = Body(...),
    db: Session = Depends(get_db),
) -> DatasetUploadResponse:
    """Ingest a stratified slice from a dataset in data/raw/ into the database."""
    try:
        result = ingest_raw_dataset_subset(
            db,
            filename=payload.filename,
            max_rows=payload.max_rows,
            dataset_name=payload.dataset_name,
            is_synthetic=payload.is_synthetic,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return DatasetUploadResponse(**result)


@router.get("/summary", response_model=DatasetSummaryResponse)
def dataset_summary(db: Session = Depends(get_db)) -> DatasetSummaryResponse:
    """Return aggregate summary across ingested datasets and transactions."""
    summary = get_dataset_summary(db)
    return DatasetSummaryResponse(**summary)
