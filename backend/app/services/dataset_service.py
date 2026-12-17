"""Service layer for dataset ingestion, validation, and transaction querying."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.database.models import (
    Account,
    AccountRiskScore,
    DatasetInfo,
    FraudAlert,
    ModelPrediction,
    Transaction,
)
from backend.app.database.session import get_active_backend
from ml.preprocessing.data_loader import LoadedDataset, load_transactions_from_csv

logger = get_logger(__name__)


def reset_database_data(db: Session) -> dict[str, int]:
    """Delete all ingested datasets, transactions, accounts, predictions, and alerts."""
    from backend.app.services.graph_service import invalidate_graph_cache

    deleted_alerts = db.execute(delete(FraudAlert)).rowcount or 0
    deleted_preds = db.execute(delete(ModelPrediction)).rowcount or 0
    deleted_risks = db.execute(delete(AccountRiskScore)).rowcount or 0
    deleted_txs = db.execute(delete(Transaction)).rowcount or 0
    deleted_accts = db.execute(delete(Account)).rowcount or 0
    deleted_ds = db.execute(delete(DatasetInfo)).rowcount or 0
    db.commit()
    invalidate_graph_cache()
    return {
        "datasets": int(deleted_ds),
        "transactions": int(deleted_txs),
        "accounts": int(deleted_accts),
        "predictions": int(deleted_preds),
        "alerts": int(deleted_alerts),
        "account_risk_scores": int(deleted_risks),
    }


def _infer_account_type(account_id: str) -> str:
    upper = account_id.upper()
    if upper.startswith("M") or "MERCH" in upper:
        return "MERCHANT"
    if "INTERMEDIARY" in upper or "MULE" in upper:
        return "INTERMEDIARY"
    return "CUSTOMER"


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _clean_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    return int(val)


def ingest_csv_dataset(
    db: Session,
    *,
    filename: str,
    raw_bytes: bytes | None = None,
    source_path: Path | None = None,
    dataset_name: str | None = None,
    is_synthetic: bool = False,
    save_raw_copy: bool = True,
    max_rows: int | None = None,
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Load, validate, and persist a CSV dataset along with its accounts and transactions."""
    if raw_bytes is None and source_path is None:
        raise ValueError("Either raw_bytes or source_path must be provided.")

    settings = get_settings()
    if replace_existing:
        reset_database_data(db)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dataset_tag = f"DS_{stamp}_{uuid4().hex[:4].upper()}"

    if save_raw_copy and raw_bytes is not None:
        settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = settings.data_raw_dir / f"{stamp}_{Path(filename).name}"
        raw_path.write_bytes(raw_bytes)

    loaded: LoadedDataset = load_transactions_from_csv(
        source_path if source_path is not None else raw_bytes,  # type: ignore[arg-type]
        dataset_tag=dataset_tag,
        is_synthetic_default=is_synthetic,
        max_rows=max_rows,
    )
    df = loaded.dataframe
    report = loaded.report

    dataset_record = DatasetInfo(
        name=dataset_name or Path(filename).stem,
        filename=filename,
        source_format=report.source_format,
        is_synthetic=bool(is_synthetic or df["is_synthetic"].any()),
        total_rows=report.total_rows,
        valid_rows=report.valid_rows,
        invalid_rows=report.invalid_rows,
        duplicate_rows=report.duplicate_rows,
        missing_values_count=report.missing_values_count,
        fraud_count=report.fraud_count,
        date_range_start=report.date_range_start,
        date_range_end=report.date_range_end,
        column_mapping=report.column_mapping,
        quality_report=report.to_dict(),
    )
    db.add(dataset_record)
    db.flush()

    # Skip transactions whose transaction_id already exists in the database
    incoming_tx_ids = df["transaction_id"].tolist()
    existing_tx_ids: set[str] = set()
    chunk_size = 500
    for i in range(0, len(incoming_tx_ids), chunk_size):
        chunk = incoming_tx_ids[i : i + chunk_size]
        rows = db.scalars(
            select(Transaction.transaction_id).where(Transaction.transaction_id.in_(chunk))
        ).all()
        existing_tx_ids.update(rows)

    new_df = df.loc[~df["transaction_id"].isin(existing_tx_ids)].copy()
    skipped_existing = len(df) - len(new_df)

    # Upsert accounts referenced by new transactions
    accounts_upserted = 0
    if not new_df.empty:
        all_account_ids = sorted(
            set(new_df["sender_account_id"].tolist()) | set(new_df["receiver_account_id"].tolist())
        )
        existing_accounts: dict[str, Account] = {}
        for i in range(0, len(all_account_ids), chunk_size):
            chunk = all_account_ids[i : i + chunk_size]
            for acct in db.scalars(select(Account).where(Account.account_id.in_(chunk))).all():
                existing_accounts[acct.account_id] = acct

        # Pre-aggregate sender and receiver stats for batch efficiency
        sender_agg = new_df.groupby("sender_account_id").agg(
            total_sent=("amount", "sum"),
            tx_count_out=("amount", "count"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            is_synth=("is_synthetic", "max"),
        )
        receiver_agg = new_df.groupby("receiver_account_id").agg(
            total_received=("amount", "sum"),
            tx_count_in=("amount", "count"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            is_synth=("is_synthetic", "max"),
        )

        new_accounts: list[Account] = []
        for acct_id in all_account_ids:
            s_row = sender_agg.loc[acct_id] if acct_id in sender_agg.index else None
            r_row = receiver_agg.loc[acct_id] if acct_id in receiver_agg.index else None

            sent_amt = float(s_row["total_sent"]) if s_row is not None else 0.0
            out_cnt = int(s_row["tx_count_out"]) if s_row is not None else 0
            recv_amt = float(r_row["total_received"]) if r_row is not None else 0.0
            in_cnt = int(r_row["tx_count_in"]) if r_row is not None else 0

            timestamps = []
            if s_row is not None:
                timestamps.extend([s_row["first_seen"].to_pydatetime(), s_row["last_seen"].to_pydatetime()])
            if r_row is not None:
                timestamps.extend([r_row["first_seen"].to_pydatetime(), r_row["last_seen"].to_pydatetime()])
            min_ts = min(timestamps) if timestamps else None
            max_ts = max(timestamps) if timestamps else None

            synth_flag = bool(
                (s_row["is_synth"] if s_row is not None else False)
                or (r_row["is_synth"] if r_row is not None else False)
            )

            if acct_id in existing_accounts:
                acct = existing_accounts[acct_id]
                acct.total_sent += sent_amt
                acct.total_received += recv_amt
                acct.tx_count_out += out_cnt
                acct.tx_count_in += in_cnt
                total_cnt = acct.tx_count_out + acct.tx_count_in
                acct.avg_tx_amount = (acct.total_sent + acct.total_received) / total_cnt if total_cnt > 0 else 0.0
                if min_ts and (acct.first_seen_at is None or min_ts < acct.first_seen_at):
                    acct.first_seen_at = min_ts
                if max_ts and (acct.last_seen_at is None or max_ts > acct.last_seen_at):
                    acct.last_seen_at = max_ts
            else:
                total_cnt = out_cnt + in_cnt
                acct = Account(
                    account_id=acct_id,
                    account_type=_infer_account_type(acct_id),
                    total_sent=sent_amt,
                    total_received=recv_amt,
                    tx_count_out=out_cnt,
                    tx_count_in=in_cnt,
                    avg_tx_amount=(sent_amt + recv_amt) / total_cnt if total_cnt > 0 else 0.0,
                    is_synthetic=synth_flag,
                    first_seen_at=min_ts,
                    last_seen_at=max_ts,
                )
                new_accounts.append(acct)
            accounts_upserted += 1

        if new_accounts:
            db.add_all(new_accounts)
            db.flush()

        tx_records = [
            Transaction(
                transaction_id=str(row["transaction_id"]),
                dataset_id=dataset_record.id,
                sender_account_id=str(row["sender_account_id"]),
                receiver_account_id=str(row["receiver_account_id"]),
                amount=float(row["amount"]),
                transaction_type=str(row["transaction_type"]),
                timestamp=row["timestamp"].to_pydatetime(),
                status=str(row["status"]),
                is_fraud_label=_clean_int(row["is_fraud_label"]),
                old_balance_orig=_clean_float(row["old_balance_orig"]),
                new_balance_orig=_clean_float(row["new_balance_orig"]),
                old_balance_dest=_clean_float(row["old_balance_dest"]),
                new_balance_dest=_clean_float(row["new_balance_dest"]),
                is_synthetic=bool(row["is_synthetic"]),
            )
            for row in new_df.to_dict(orient="records")
        ]
        db.add_all(tx_records)

    db.commit()
    db.refresh(dataset_record)

    logger.info(
        "Ingested dataset '%s' (id=%s): inserted=%d, skipped=%d, accounts=%d",
        dataset_record.filename,
        dataset_record.id,
        len(new_df),
        skipped_existing,
        accounts_upserted,
    )

    return {
        "dataset": dataset_record,
        "inserted_transactions": int(len(new_df)),
        "skipped_existing_transactions": int(skipped_existing),
        "accounts_upserted": int(accounts_upserted),
        "quality_report": report.to_dict(),
    }


def get_dataset_summary(db: Session) -> dict[str, Any]:
    """Return aggregate statistics across ingested datasets, accounts, and transactions."""
    datasets = db.scalars(select(DatasetInfo).order_by(DatasetInfo.created_at.desc())).all()
    total_transactions = db.scalar(select(func.count(Transaction.id))) or 0
    total_accounts = db.scalar(select(func.count(Account.id))) or 0
    total_fraud_labeled = (
        db.scalar(select(func.count(Transaction.id)).where(Transaction.is_fraud_label == 1)) or 0
    )
    total_volume = db.scalar(select(func.coalesce(func.sum(Transaction.amount), 0.0))) or 0.0

    type_rows = db.execute(
        select(Transaction.transaction_type, func.count(Transaction.id)).group_by(
            Transaction.transaction_type
        )
    ).all()
    type_breakdown = {str(tx_type): int(cnt) for tx_type, cnt in type_rows}

    return {
        "total_datasets": len(datasets),
        "total_transactions": int(total_transactions),
        "total_accounts": int(total_accounts),
        "total_fraud_labeled": int(total_fraud_labeled),
        "total_volume": float(total_volume),
        "transaction_type_breakdown": type_breakdown,
        "latest_dataset": datasets[0] if datasets else None,
        "datasets": list(datasets),
        "database_backend": get_active_backend(),
    }


def list_transactions(
    db: Session,
    *,
    limit: int = 50,
    offset: int = 0,
    transaction_id: str | None = None,
    sender_account_id: str | None = None,
    receiver_account_id: str | None = None,
    transaction_type: str | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    only_labeled_fraud: bool = False,
) -> tuple[int, list[Transaction]]:
    """Query transactions with pagination and optional filters."""
    query = select(Transaction)
    count_query = select(func.count(Transaction.id))

    conditions = []
    if transaction_id:
        conditions.append(Transaction.transaction_id.ilike(f"%{transaction_id.strip()}%"))
    if sender_account_id:
        conditions.append(Transaction.sender_account_id.ilike(f"%{sender_account_id.strip()}%"))
    if receiver_account_id:
        conditions.append(Transaction.receiver_account_id.ilike(f"%{receiver_account_id.strip()}%"))
    if transaction_type:
        conditions.append(Transaction.transaction_type == transaction_type.strip().upper())
    if min_amount is not None:
        conditions.append(Transaction.amount >= min_amount)
    if max_amount is not None:
        conditions.append(Transaction.amount <= max_amount)
    if only_labeled_fraud:
        conditions.append(Transaction.is_fraud_label == 1)

    if conditions:
        query = query.where(*conditions)
        count_query = count_query.where(*conditions)

    total = db.scalar(count_query) or 0
    items = db.scalars(
        query.order_by(Transaction.timestamp.desc(), Transaction.id.desc()).offset(offset).limit(limit)
    ).all()
    return int(total), list(items)


def get_transaction_by_id(db: Session, transaction_id: str) -> Transaction | None:
    """Fetch a single transaction by its canonical transaction_id."""
    return db.scalar(select(Transaction).where(Transaction.transaction_id == transaction_id))


def load_transactions_dataframe(db: Session) -> pd.DataFrame:
    """Load all persisted transactions into a pandas DataFrame ordered chronologically."""
    rows = db.scalars(select(Transaction).order_by(Transaction.timestamp.asc(), Transaction.id.asc())).all()
    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(
        [
            {
                "transaction_id": tx.transaction_id,
                "sender_account_id": tx.sender_account_id,
                "receiver_account_id": tx.receiver_account_id,
                "amount": tx.amount,
                "transaction_type": tx.transaction_type,
                "timestamp": tx.timestamp,
                "status": tx.status,
                "is_fraud_label": tx.is_fraud_label,
                "old_balance_orig": tx.old_balance_orig,
                "new_balance_orig": tx.new_balance_orig,
                "old_balance_dest": tx.old_balance_dest,
                "new_balance_dest": tx.new_balance_dest,
                "is_synthetic": tx.is_synthetic,
            }
            for tx in rows
        ]
    )
