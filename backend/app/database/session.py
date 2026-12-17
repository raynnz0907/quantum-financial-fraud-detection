"""SQLAlchemy database engine, session management, and PostgreSQL connectivity."""

from collections.abc import Generator
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Declarative base class for all ORM models."""


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None
_active_backend: str = "uninitialized"


def _build_engine(database_url: str) -> Engine:
    connect_args: dict[str, Any] = {}
    is_sqlite = database_url.startswith("sqlite")
    if is_sqlite:
        db_path = database_url.replace("sqlite:///", "", 1)
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        connect_args["check_same_thread"] = False

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    return engine


def configure_database(database_url: str | None = None) -> Engine:
    """Initialize SQLAlchemy engine using SQLite (or explicit DATABASE_URL)."""
    global _engine, _SessionLocal, _active_backend
    settings = get_settings()

    if _engine is not None:
        _engine.dispose()

    target_url = database_url or settings.configured_database_url
    _engine = _build_engine(target_url)
    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    _active_backend = "sqlite" if target_url.startswith("sqlite") else "sqlalchemy"
    logger.info("Configured %s database backend.", _active_backend)
    return _engine


def get_engine() -> Engine:
    """Return the active SQLAlchemy engine, initializing it lazily if needed."""
    global _engine
    if _engine is None:
        return configure_database()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the active sessionmaker factory."""
    global _SessionLocal
    if _SessionLocal is None:
        configure_database()
    assert _SessionLocal is not None
    return _SessionLocal


def get_active_backend() -> str:
    """Return a label describing the active database backend."""
    return _active_backend


def init_db() -> None:
    """Create database tables if they do not already exist."""
    import backend.app.database.models  # noqa: F401  Ensure all ORM models are registered

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("Database schema verified (%s).", _active_backend)


def check_db_connection() -> bool:
    """Run a lightweight connectivity check against the active database."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError as exc:
        logger.error("Database health check failed: %s", exc)
        return False


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
