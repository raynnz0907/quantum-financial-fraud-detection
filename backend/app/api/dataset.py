"""Dataset upload, raw-file ingestion, and summary API routes."""

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.security import read_validated_csv_upload, verify_api_key
from backend.app.database.session import get_db
from backend.app.schemas.dataset import (
    DatasetSummaryResponse,
    DatasetUploadResponse,
    LoadRawDatasetRequest,
    RawFileItemSchema,
    RawFilesResponse,
)
from backend.app.services.dataset_service import (
    get_dataset_summary,
    ingest_csv_dataset,
    reset_database_data,
)
from ml.preprocessing.data_loader import DatasetValidationError

router = APIRouter(prefix="/dataset", tags=["Dataset"])


@router.get("/raw-files", response_model=RawFilesResponse)
def list_raw_files() -> RawFilesResponse:
    """List CSV datasets available in data/raw/ for stratified ingestion."""
    settings = get_settings()
    raw_dir = settings.data_raw_dir
    if not raw_dir.exists():
        return RawFilesResponse(files=[])

    files = [
        RawFileItemSchema(
            filename=p.name,
            size_mb=round(p.stat().st_size / (1024 * 1024), 2),
        )
        for p in sorted(raw_dir.glob("*.csv"), key=lambda item: item.name.lower())
        if p.is_file()
    ]
    return RawFilesResponse(files=files)


@router.post(
    "/load-raw",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
def load_raw_dataset(
    payload: LoadRawDatasetRequest,
    db: Session = Depends(get_db),
) -> DatasetUploadResponse:
    """Ingest a stratified slice from a CSV file located inside data/raw/."""
    settings = get_settings()
    raw_dir = settings.data_raw_dir.resolve()
    safe_name = Path(payload.filename).name
    target_path = (raw_dir / safe_name).resolve()

    if target_path.parent != raw_dir or not target_path.exists() or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Raw CSV '{safe_name}' not found in data/raw/.",
        )

    try:
        result = ingest_csv_dataset(
            db,
            filename=safe_name,
            source_path=target_path,
            dataset_name=payload.dataset_name or f"{target_path.stem} ({payload.max_rows:,})",
            is_synthetic=payload.is_synthetic,
            save_raw_copy=False,
            max_rows=payload.max_rows,
            replace_existing=payload.replace_existing,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return DatasetUploadResponse(**result)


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
