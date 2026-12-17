"""Security utilities: API key verification and upload validation."""

import re
import secrets
from pathlib import Path

from fastapi import Header, HTTPException, UploadFile, status

from backend.app.core.config import get_settings

ALLOWED_UPLOAD_EXTENSIONS = {".csv"}
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


async def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce API key authentication on protected routes when enabled."""
    settings = get_settings()
    if not settings.api_auth_enabled:
        return

    if not settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API authentication is enabled, but API_KEY is not configured.",
        )

    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def sanitize_upload_filename(filename: str | None) -> str:
    """Strip directory traversal components and unsafe characters from an upload filename."""
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    base_name = Path(filename).name
    cleaned = SAFE_FILENAME_RE.sub("_", base_name).strip("._")
    if not cleaned:
        cleaned = "uploaded_dataset.csv"

    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext or 'none'}'. Only .csv files are accepted.",
        )
    return cleaned


async def read_validated_csv_upload(file: UploadFile) -> tuple[str, bytes]:
    """Validate uploaded CSV filename, non-empty content, and size limit."""
    settings = get_settings()
    safe_name = sanitize_upload_filename(file.filename)

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty.",
        )

    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    # Reject binary payloads with null bytes early
    if b"\x00" in content[:4096]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file appears to be binary rather than a valid CSV text file.",
        )

    return safe_name, content
