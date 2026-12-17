"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.router import api_router
from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger, setup_logging
from backend.app.database.session import (
    check_db_connection,
    get_active_backend,
    get_engine,
    init_db,
)
from backend.app.schemas.common import HealthResponse

settings = get_settings()
setup_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database connectivity and schema on startup."""
    logger.info("Starting %s (%s)...", settings.app_name, settings.app_env)
    get_engine()
    init_db()
    yield
    logger.info("Shutting down %s.", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description=(
        "Full-stack financial fraud detection and AML monitoring platform combining "
        "classical ML, Qiskit Aer quantum ML, NetworkX graph analytics, and Isolation Forest anomaly detection."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    """Root metadata endpoint."""
    return {
        "name": settings.app_name,
        "version": "0.1.0",
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Service and database health probe."""
    db_ok = check_db_connection()
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        database_connected=db_ok,
        database_backend=get_active_backend(),
    )
