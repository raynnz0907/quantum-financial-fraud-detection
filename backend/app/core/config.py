"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized application configuration."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Quantum Financial Fraud & AML Detection Platform"
    app_env: str = "development"
    debug: bool = True
    log_level: str = "INFO"

    # Security
    api_auth_enabled: bool = False
    api_key: str = Field(default="", description="API key required when api_auth_enabled is True.")
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    # Database (SQLite primary by default; configurable via DATABASE_URL)
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'quantum_fraud.db').as_posix()}"

    # Dataset & Uploads
    max_upload_size_mb: int = 600
    default_timezone: str = "UTC"

    # Scoring & Quantum Simulation Defaults (tuned 8-qubit configuration)
    anomaly_threshold: float = 0.65
    risk_low_max: int = 39
    risk_medium_max: int = 69
    quantum_max_qubits: int = 8
    quantum_subset_size: int = 400

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper().strip() or "INFO"

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def configured_database_url(self) -> str:
        url = self.database_url.strip()
        if not url:
            return f"sqlite:///{(PROJECT_ROOT / 'data' / 'quantum_fraud.db').as_posix()}"
        if url.startswith("sqlite:///./"):
            rel_path = url.replace("sqlite:///./", "", 1)
            return f"sqlite:///{(PROJECT_ROOT / rel_path).as_posix()}"
        return url

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def data_raw_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "raw"

    @property
    def data_processed_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "processed"

    @property
    def data_samples_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "samples"

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / "models"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
