"""Dataset upload and summary API routes."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.core.security import read_validated_csv_upload, verify_api_key
from backend.app.database.session import get_db
from backend.app.schemas.dataset import DatasetSummaryResponse, DatasetUploadResponse
from backend.app.services.dataset_service import (
    get_dataset_summary,
    ingest_csv_dataset,
    reset_database_data,
)
from ml.preprocessing.data_loader import DatasetValidationError

router = APIRouter(prefix="/dataset", tags=["Dataset"])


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
    max_rows: int | None = Form(default=None, ge=10),
    replace_existing: bool = Form(default=False),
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
            max_rows=max_rows,
            replace_existing=replace_existing,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return DatasetUploadResponse(**result)


@router.post(
    "/reset",
    dependencies=[Depends(verify_api_key)],
)
def clear_datasets(db: Session = Depends(get_db)) -> dict:
    """Clear all ingested datasets, transactions, accounts, predictions, and alerts."""
    deleted = reset_database_data(db)
    return {"status": "cleared", "deleted": deleted}


@router.get("/summary", response_model=DatasetSummaryResponse)
def dataset_summary(db: Session = Depends(get_db)) -> DatasetSummaryResponse:
    """Return aggregate summary across ingested datasets and transactions."""
    summary = get_dataset_summary(db)
    return DatasetSummaryResponse(**summary)
