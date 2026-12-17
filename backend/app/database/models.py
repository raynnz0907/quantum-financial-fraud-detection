"""SQLAlchemy ORM models for accounts, transactions, alerts, predictions, and datasets."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class DatasetInfo(Base):
    """Metadata and data-quality summary for uploaded or loaded datasets."""

    __tablename__ = "dataset_info"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    source_format: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    valid_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    invalid_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duplicate_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    missing_values_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fraud_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    date_range_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    date_range_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    column_mapping: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    quality_report: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    transactions: Mapped[list["Transaction"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
    )


class Account(Base):
    """Financial accounts participating in transactions."""

    __tablename__ = "accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    account_type: Mapped[str] = mapped_column(String(32), default="CUSTOMER", nullable=False)
    total_sent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_received: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    tx_count_out: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tx_count_in: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_tx_amount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    first_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    risk_score_record: Mapped["AccountRiskScore | None"] = relationship(
        back_populates="account",
        uselist=False,
        cascade="all, delete-orphan",
    )
    alerts: Mapped[list["FraudAlert"]] = relationship(back_populates="account")


class Transaction(Base):
    """Normalized financial transaction records."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    dataset_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("dataset_info.id", ondelete="CASCADE"), index=True, nullable=True
    )
    sender_account_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("accounts.account_id"), index=True, nullable=False
    )
    receiver_account_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("accounts.account_id"), index=True, nullable=False
    )
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    transaction_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="COMPLETED", nullable=False)
    is_fraud_label: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    old_balance_orig: Mapped[float | None] = mapped_column(Float, nullable=True)
    new_balance_orig: Mapped[float | None] = mapped_column(Float, nullable=True)
    old_balance_dest: Mapped[float | None] = mapped_column(Float, nullable=True)
    new_balance_dest: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset: Mapped["DatasetInfo | None"] = relationship(back_populates="transactions")
    alerts: Mapped[list["FraudAlert"]] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
    )
    predictions: Mapped[list["ModelPrediction"]] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
    )


class FraudAlert(Base):
    """Explainable fraud and AML alerts generated by the multi-layer risk engine."""

    __tablename__ = "fraud_alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("transactions.transaction_id", ondelete="CASCADE"), index=True, nullable=False
    )
    account_id: Mapped[str | None] = mapped_column(
        String(128), ForeignKey("accounts.account_id"), index=True, nullable=True
    )
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(32), default="MEDIUM", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="New", index=True, nullable=False)
    reasons: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    explanation: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    transaction_path: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    transaction: Mapped["Transaction"] = relationship(back_populates="alerts")
    account: Mapped["Account | None"] = relationship(back_populates="alerts")


class ModelPrediction(Base):
    """Model-level predictions (classical, quantum, anomaly, graph) per transaction."""

    __tablename__ = "model_predictions"
    __table_args__ = (
        UniqueConstraint("transaction_id", "model_name", name="uq_tx_model_prediction"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("transactions.transaction_id", ondelete="CASCADE"), index=True, nullable=False
    )
    model_name: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False)
    probability_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    graph_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    execution_backend: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    transaction: Mapped["Transaction"] = relationship(back_populates="predictions")


class AccountRiskScore(Base):
    """Aggregated risk score and factor breakdown per account."""

    __tablename__ = "account_risk_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("accounts.account_id", ondelete="CASCADE"), unique=True, index=True, nullable=False
    )
    risk_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(32), default="LOW", index=True, nullable=False)
    classical_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    quantum_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    graph_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    alert_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    factors: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    account: Mapped["Account"] = relationship(back_populates="risk_score_record")
