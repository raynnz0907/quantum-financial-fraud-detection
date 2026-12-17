"""Dataset loading, schema normalization, and data-quality validation pipeline."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_BASE_TIMESTAMP = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

CANONICAL_ALIASES: dict[str, list[str]] = {
    "transaction_id": ["transaction_id", "tx_id", "id", "txn_id", "trans_id"],
    "sender_account_id": [
        "sender_account_id",
        "sender_account",
        "sender",
        "nameorig",
        "from_account",
        "source_account",
        "orig_account",
        "account",
        "sender_id",
    ],
    "receiver_account_id": [
        "receiver_account_id",
        "receiver_account",
        "receiver",
        "namedest",
        "to_account",
        "dest_account",
        "destination_account",
        "account.1",
        "receiver_id",
    ],
    "amount": [
        "amount",
        "transaction_amount",
        "tx_amount",
        "value",
        "amount paid",
        "amount_paid",
        "amount received",
        "amount_received",
    ],
    "transaction_type": [
        "transaction_type",
        "type",
        "tx_type",
        "category",
        "payment format",
        "payment_format",
    ],
    "timestamp": ["timestamp", "transaction_timestamp", "tx_timestamp", "date", "datetime", "created_at"],
    "step": ["step", "time_step", "hour_step", "time"],
    "status": ["status", "transaction_status", "tx_status", "state"],
    "is_fraud_label": [
        "is_fraud_label",
        "isfraud",
        "is_fraud",
        "fraud",
        "class",
        "label",
        "is laundering",
        "is_laundering",
    ],
    "old_balance_orig": ["oldbalanceorg", "old_balance_orig", "sender_old_balance"],
    "new_balance_orig": ["newbalanceorig", "new_balance_orig", "sender_new_balance"],
    "old_balance_dest": ["oldbalancedest", "old_balance_dest", "receiver_old_balance"],
    "new_balance_dest": ["newbalancedest", "new_balance_dest", "receiver_new_balance"],
    "is_synthetic": ["is_synthetic", "synthetic"],
}


class DatasetValidationError(ValueError):
    """Raised when a CSV file cannot be parsed or lacks essential transaction fields."""


@dataclass
class DatasetQualityReport:
    """Summary of validation and cleaning applied during dataset ingestion."""

    source_format: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    duplicate_rows: int
    missing_values_count: int
    missing_by_column: dict[str, int] = field(default_factory=dict)
    fraud_count: int = 0
    has_fraud_labels: bool = False
    date_range_start: datetime | None = None
    date_range_end: datetime | None = None
    column_mapping: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "invalid_rows": self.invalid_rows,
            "duplicate_rows": self.duplicate_rows,
            "missing_values_count": self.missing_values_count,
            "missing_by_column": self.missing_by_column,
            "fraud_count": self.fraud_count,
            "has_fraud_labels": self.has_fraud_labels,
            "date_range_start": self.date_range_start.isoformat() if self.date_range_start else None,
            "date_range_end": self.date_range_end.isoformat() if self.date_range_end else None,
            "column_mapping": self.column_mapping,
            "warnings": self.warnings,
        }


@dataclass
class LoadedDataset:
    """Normalized transaction dataframe paired with its validation report."""

    dataframe: pd.DataFrame
    report: DatasetQualityReport


def _detect_column_mapping(columns: list[str]) -> dict[str, str]:
    """Map raw CSV headers (case-insensitive) to canonical schema names."""
    lowered = {col.strip().lower(): col for col in columns}
    mapping: dict[str, str] = {}
    for canonical, aliases in CANONICAL_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                mapping[canonical] = lowered[alias]
                break
    return mapping


def _detect_source_format(mapping: dict[str, str], raw_columns: list[str]) -> str:
    lowered_cols = {c.strip().lower() for c in raw_columns}
    if {"nameorig", "namedest", "step"}.issubset(lowered_cols):
        return "paysim"
    if {"v1", "v2", "amount", "class"}.issubset(lowered_cols):
        return "credit_card_fraud"
    if {"is laundering", "payment format"}.issubset(lowered_cols) or {
        "is_laundering",
        "payment_format",
    }.issubset(lowered_cols):
        return "ibm_aml"
    if {"sender_account_id", "receiver_account_id", "amount"}.issubset(set(mapping.keys())):
        return "standard_aml"
    return "custom_csv"


def _parse_timestamps(
    df: pd.DataFrame,
    mapping: dict[str, str],
    base_timestamp: datetime,
    warnings: list[str],
) -> pd.Series:
    """Convert timestamp or PaySim step column into timezone-aware UTC datetimes."""
    if "timestamp" in mapping:
        raw_ts = df[mapping["timestamp"]]
        parsed = pd.to_datetime(raw_ts, errors="coerce", utc=True)
        invalid_ts_count = int(parsed.isna().sum())
        if invalid_ts_count > 0:
            warnings.append(
                f"{invalid_ts_count} rows had unparseable timestamps and were filled using sequential offsets."
            )
            fallback_series = pd.Series(
                [base_timestamp + timedelta(minutes=i) for i in range(len(df))],
                index=df.index,
            )
            parsed = parsed.fillna(fallback_series)
        return parsed

    if "step" in mapping:
        numeric_step = pd.to_numeric(df[mapping["step"]], errors="coerce").fillna(0)
        # PaySim steps represent hourly intervals; Credit Card Time represents seconds.
        is_seconds = numeric_step.max() > 2000
        unit = "s" if is_seconds else "h"
        deltas = pd.to_timedelta(numeric_step, unit=unit)
        return pd.Series(base_timestamp, index=df.index) + deltas

    warnings.append("No timestamp or step column found; generated synthetic sequential UTC timestamps.")
    return pd.Series([base_timestamp + timedelta(minutes=i) for i in range(len(df))], index=df.index)


def load_transactions_from_csv(
    source: str | Path | bytes | io.IOBase,
    *,
    dataset_tag: str = "DS",
    is_synthetic_default: bool = False,
    base_timestamp: datetime = DEFAULT_BASE_TIMESTAMP,
    max_rows: int | None = None,
    random_state: int = 42,
) -> LoadedDataset:
    """Load, validate, and normalize a transaction CSV into the canonical platform schema."""
    try:
        if isinstance(source, bytes):
            raw_df = pd.read_csv(io.BytesIO(source))
        elif isinstance(source, (str, Path)):
            raw_df = pd.read_csv(source)
        else:
            raw_df = pd.read_csv(source)
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse CSV file: {exc}") from exc

    if raw_df.empty:
        raise DatasetValidationError("CSV file contains zero transaction rows.")

    raw_df.columns = [str(col).strip() for col in raw_df.columns]
    total_rows = int(len(raw_df))
    missing_by_col = {col: int(cnt) for col, cnt in raw_df.isna().sum().items() if int(cnt) > 0}
    missing_values_count = int(sum(missing_by_col.values()))

    mapping = _detect_column_mapping(list(raw_df.columns))
    source_format = _detect_source_format(mapping, list(raw_df.columns))
    warnings: list[str] = []

    if "amount" not in mapping:
        raise DatasetValidationError(
            "CSV must include an amount column (e.g., 'amount' or 'transaction_amount')."
        )

    # Deduplicate identical raw rows first
    deduped_df = raw_df.drop_duplicates().copy()
    duplicate_rows = total_rows - int(len(deduped_df))

    # Build canonical columns
    normalized = pd.DataFrame(index=deduped_df.index)

    # Amount validation
    amounts = pd.to_numeric(deduped_df[mapping["amount"]], errors="coerce")
    valid_amount_mask = amounts.notna() & np.isfinite(amounts) & (amounts > 0)
    invalid_amount_rows = int((~valid_amount_mask).sum())
    if invalid_amount_rows > 0:
        warnings.append(f"Removed {invalid_amount_rows} rows with invalid, zero, or negative amounts.")

    deduped_df = deduped_df.loc[valid_amount_mask].copy()
    normalized = normalized.loc[valid_amount_mask].copy()
    normalized["amount"] = amounts.loc[valid_amount_mask].astype(float)

    if normalized.empty:
        raise DatasetValidationError("No valid transaction rows remain after amount validation.")

    # Sender and receiver accounts
    if "sender_account_id" in mapping:
        sender_series = deduped_df[mapping["sender_account_id"]].fillna("").astype(str).str.strip()
    else:
        warnings.append("No sender account column found; generated fallback cardholder account IDs.")
        sender_series = pd.Series(
            [f"CARD_ORIG_{i % 250:04d}" for i in range(len(deduped_df))],
            index=deduped_df.index,
        )

    if "receiver_account_id" in mapping:
        receiver_series = deduped_df[mapping["receiver_account_id"]].fillna("").astype(str).str.strip()
    else:
        warnings.append("No receiver account column found; generated fallback merchant account IDs.")
        receiver_series = pd.Series(
            [f"MERCH_DEST_{i % 100:04d}" for i in range(len(deduped_df))],
            index=deduped_df.index,
        )

    valid_accounts_mask = (sender_series != "") & (receiver_series != "")
    invalid_account_rows = int((~valid_accounts_mask).sum())
    if invalid_account_rows > 0:
        warnings.append(f"Removed {invalid_account_rows} rows missing sender or receiver account ID.")
        deduped_df = deduped_df.loc[valid_accounts_mask].copy()
        normalized = normalized.loc[valid_accounts_mask].copy()
        sender_series = sender_series.loc[valid_accounts_mask]
        receiver_series = receiver_series.loc[valid_accounts_mask]

    if normalized.empty:
        raise DatasetValidationError("No valid transaction rows remain after account validation.")

    normalized["sender_account_id"] = sender_series
    normalized["receiver_account_id"] = receiver_series

    # Transaction ID
    if "transaction_id" in mapping:
        tx_ids = deduped_df[mapping["transaction_id"]].fillna("").astype(str).str.strip()
        empty_mask = tx_ids == ""
        if empty_mask.any():
            tx_ids.loc[empty_mask] = [f"{dataset_tag}_TX_{idx:07d}" for idx in range(int(empty_mask.sum()))]
        normalized["transaction_id"] = tx_ids
        # Deduplicate duplicate transaction_id values
        before_tx_dedup = len(normalized)
        normalized = normalized.drop_duplicates(subset=["transaction_id"], keep="first").copy()
        deduped_df = deduped_df.loc[normalized.index].copy()
        duplicate_rows += before_tx_dedup - len(normalized)
    else:
        normalized["transaction_id"] = [
            f"{dataset_tag}_TX_{idx:07d}" for idx in range(1, len(deduped_df) + 1)
        ]

    # Transaction Type
    if "transaction_type" in mapping:
        tx_type = deduped_df[mapping["transaction_type"]].fillna("UNKNOWN").astype(str).str.strip().str.upper()
        tx_type = tx_type.replace("", "UNKNOWN")
        normalized["transaction_type"] = tx_type
    else:
        normalized["transaction_type"] = "CARD_PAYMENT" if source_format == "credit_card_fraud" else "TRANSFER"

    # Timestamp
    normalized["timestamp"] = _parse_timestamps(deduped_df, mapping, base_timestamp, warnings)

    # Status
    if "status" in mapping:
        status_series = deduped_df[mapping["status"]].fillna("COMPLETED").astype(str).str.strip().str.upper()
        normalized["status"] = status_series.replace("", "COMPLETED")
    else:
        normalized["status"] = "COMPLETED"

    # Fraud label (optional)
    has_fraud_labels = "is_fraud_label" in mapping
    if has_fraud_labels:
        fraud_vals = pd.to_numeric(deduped_df[mapping["is_fraud_label"]], errors="coerce")
        normalized["is_fraud_label"] = fraud_vals.map(lambda v: int(v > 0) if pd.notna(v) else None)
        fraud_count = int((normalized["is_fraud_label"] == 1).sum())
    else:
        normalized["is_fraud_label"] = None
        fraud_count = 0

    # Optional PaySim balance columns
    for bal_col in ("old_balance_orig", "new_balance_orig", "old_balance_dest", "new_balance_dest"):
        if bal_col in mapping:
            normalized[bal_col] = pd.to_numeric(deduped_df[mapping[bal_col]], errors="coerce")
        else:
            normalized[bal_col] = None

    # Synthetic marker
    if "is_synthetic" in mapping:
        normalized["is_synthetic"] = deduped_df[mapping["is_synthetic"]].astype(bool)
    else:
        normalized["is_synthetic"] = bool(is_synthetic_default)

    normalized = normalized.sort_values("timestamp").reset_index(drop=True)

    if max_rows is not None and max_rows > 0 and len(normalized) > max_rows:
        if has_fraud_labels and normalized["is_fraud_label"].notna().any():
            fraud_df = normalized.loc[normalized["is_fraud_label"] == 1]
            normal_df = normalized.loc[normalized["is_fraud_label"] != 1]
            max_fraud = min(len(fraud_df), max_rows // 2)
            fraud_sample = (
                fraud_df.sample(n=max_fraud, random_state=random_state)
                if len(fraud_df) > max_fraud
                else fraud_df
            )
            remaining = max_rows - len(fraud_sample)
            normal_sample = (
                normal_df.sample(n=remaining, random_state=random_state)
                if len(normal_df) > remaining
                else normal_df
            )
            normalized = (
                pd.concat([fraud_sample, normal_sample], ignore_index=True)
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            warnings.append(
                f"Stratified-sampled {len(normalized)} rows (preserving {len(fraud_sample)} fraud cases) "
                f"from {total_rows} total rows due to max_rows={max_rows}."
            )
        else:
            normalized = (
                normalized.sample(n=max_rows, random_state=random_state)
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            warnings.append(f"Sampled {len(normalized)} rows from {total_rows} total rows due to max_rows={max_rows}.")

    valid_rows = int(len(normalized))
    if has_fraud_labels:
        fraud_count = int((normalized["is_fraud_label"] == 1).sum())
    invalid_rows = invalid_amount_rows + invalid_account_rows

    date_min = normalized["timestamp"].min().to_pydatetime() if valid_rows > 0 else None
    date_max = normalized["timestamp"].max().to_pydatetime() if valid_rows > 0 else None

    report = DatasetQualityReport(
        source_format=source_format,
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        duplicate_rows=duplicate_rows,
        missing_values_count=missing_values_count,
        missing_by_column=missing_by_col,
        fraud_count=fraud_count,
        has_fraud_labels=has_fraud_labels,
        date_range_start=date_min,
        date_range_end=date_max,
        column_mapping=mapping,
        warnings=warnings,
    )

    return LoadedDataset(dataframe=normalized, report=report)
