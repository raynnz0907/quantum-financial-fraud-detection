"""Transaction querying API routes with unified risk and model explainability details."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models import FraudAlert, ModelPrediction, Transaction
from backend.app.database.session import get_db
from backend.app.schemas.transaction import (
    TransactionAlertSummarySchema,
    TransactionDetailResponse,
    TransactionItem,
    TransactionListResponse,
    TransactionModelPredictionSchema,
)
from backend.app.services.dataset_service import get_transaction_by_id

router = APIRouter(prefix="/transactions", tags=["Transactions"])


def _enrich_transaction_items(db: Session, txs: list[Transaction]) -> list[TransactionItem]:
    if not txs:
        return []
    tx_ids = [t.transaction_id for t in txs]
    alerts = db.scalars(select(FraudAlert).where(FraudAlert.transaction_id.in_(tx_ids))).all()
    alert_map = {a.transaction_id: a for a in alerts}

    # Also check high-probability predictions if detection hasn't been run yet
    xgb_preds = db.scalars(
        select(ModelPrediction).where(
            ModelPrediction.transaction_id.in_(tx_ids),
            ModelPrediction.model_name == "xgboost",
        )
    ).all()
    xgb_map = {p.transaction_id: p for p in xgb_preds}

    out: list[TransactionItem] = []
    for tx in txs:
        al = alert_map.get(tx.transaction_id)
        xgb = xgb_map.get(tx.transaction_id)
        if al is not None:
            r_score: float | None = float(al.risk_score)
            r_cat: str | None = al.risk_category
            is_susp = al.risk_category in ("MEDIUM", "HIGH")
        elif xgb is not None and xgb.probability_score is not None:
            r_score = round(float(xgb.probability_score) * 100.0, 2)
            r_cat = "HIGH" if r_score >= 70 else ("MEDIUM" if r_score >= 40 else "LOW")
            is_susp = r_cat in ("MEDIUM", "HIGH")
        else:
            r_score = None
            r_cat = None
            is_susp = tx.is_fraud_label == 1

        out.append(
            TransactionItem(
                id=tx.id,
                transaction_id=tx.transaction_id,
                dataset_id=tx.dataset_id,
                sender_account_id=tx.sender_account_id,
                receiver_account_id=tx.receiver_account_id,
                amount=tx.amount,
                transaction_type=tx.transaction_type,
                timestamp=tx.timestamp,
                status=tx.status,
                is_fraud_label=tx.is_fraud_label,
                is_synthetic=tx.is_synthetic,
                risk_score=r_score,
                risk_category=r_cat,
                is_suspicious=is_susp,
            )
        )
    return out


@router.get("", response_model=TransactionListResponse)
def get_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    transaction_id: str | None = Query(default=None),
    sender_account_id: str | None = Query(default=None),
    receiver_account_id: str | None = Query(default=None),
    transaction_type: str | None = Query(default=None),
    risk_category: str | None = Query(default=None),
    min_amount: float | None = Query(default=None, ge=0),
    max_amount: float | None = Query(default=None, ge=0),
    db: Session = Depends(get_db),
) -> TransactionListResponse:
    """Return paginated, filterable transaction records with risk indicators."""
    query = select(Transaction)
    count_query = select(func.count(Transaction.id))

    conditions = []
    if transaction_id:
        conditions.append(Transaction.transaction_id.ilike(f"%{transaction_id.strip()}%"))
    if sender_account_id:
        conditions.append(Transaction.sender_account_id.ilike(f"%{sender_account_id.strip()}%"))
    if receiver_account_id:
        conditions.append(Transaction.receiver_account_id.ilike(f"%{receiver_account_id.strip()}%"))
    if transaction_type and transaction_type.strip().upper() != "ALL":
        conditions.append(Transaction.transaction_type == transaction_type.strip().upper())
    if min_amount is not None:
        conditions.append(Transaction.amount >= min_amount)
    if max_amount is not None:
        conditions.append(Transaction.amount <= max_amount)

    rc = risk_category.strip().upper() if risk_category else "ALL"
    if rc == "SUSPICIOUS":
        alert_subq = select(FraudAlert.transaction_id)
        conditions.append(
            (Transaction.transaction_id.in_(alert_subq)) | (Transaction.is_fraud_label == 1)
        )
    elif rc in ("HIGH", "MEDIUM"):
        alert_subq = select(FraudAlert.transaction_id).where(FraudAlert.risk_category == rc)
        conditions.append(Transaction.transaction_id.in_(alert_subq))
    elif rc == "LOW":
        alert_subq = select(FraudAlert.transaction_id)
        conditions.append(~Transaction.transaction_id.in_(alert_subq))

    if conditions:
        query = query.where(*conditions)
        count_query = count_query.where(*conditions)

    total = db.scalar(count_query) or 0
    rows = db.scalars(
        query.order_by(Transaction.timestamp.desc(), Transaction.id.desc()).offset(offset).limit(limit)
    ).all()
    items = _enrich_transaction_items(db, list(rows))
    return TransactionListResponse(total=int(total), limit=limit, offset=offset, items=items)


@router.get("/suspicious", response_model=TransactionListResponse)
def get_suspicious_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> TransactionListResponse:
    """Return transactions flagged by alerts or labeled as fraud."""
    alert_subq = select(FraudAlert.transaction_id)
    cond = (Transaction.transaction_id.in_(alert_subq)) | (Transaction.is_fraud_label == 1)
    total = db.scalar(select(func.count(Transaction.id)).where(cond)) or 0
    rows = db.scalars(
        select(Transaction)
        .where(cond)
        .order_by(Transaction.timestamp.desc(), Transaction.id.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    items = _enrich_transaction_items(db, list(rows))
    return TransactionListResponse(total=int(total), limit=limit, offset=offset, items=items)


@router.get("/{transaction_id}", response_model=TransactionDetailResponse)
def get_transaction(
    transaction_id: str,
    db: Session = Depends(get_db),
) -> TransactionDetailResponse:
    """Retrieve full details, model predictions, and alert explanation for a transaction."""
    tx = get_transaction_by_id(db, transaction_id)
    if tx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction '{transaction_id}' not found.",
        )

    enriched = _enrich_transaction_items(db, [tx])[0]
    preds = db.scalars(
        select(ModelPrediction).where(ModelPrediction.transaction_id == transaction_id)
    ).all()
    al = db.scalar(select(FraudAlert).where(FraudAlert.transaction_id == transaction_id))

    return TransactionDetailResponse(
        **enriched.model_dump(),
        old_balance_orig=tx.old_balance_orig,
        new_balance_orig=tx.new_balance_orig,
        old_balance_dest=tx.old_balance_dest,
        new_balance_dest=tx.new_balance_dest,
        created_at=tx.created_at,
        model_predictions=[
            TransactionModelPredictionSchema(
                model_name=p.model_name,
                model_type=p.model_type,
                predicted_label=p.predicted_label,
                probability_score=p.probability_score,
                anomaly_score=p.anomaly_score,
                graph_score=p.graph_score,
                execution_backend=p.execution_backend,
                metadata=p.metadata_json or {},
            )
            for p in preds
        ],
        alert=(
            TransactionAlertSummarySchema(
                id=al.id,
                risk_score=al.risk_score,
                severity=al.severity,
                status=al.status,
                reasons=al.reasons or [],
                explanation=al.explanation or {},
                transaction_path=al.transaction_path or [],
            )
            if al is not None
            else None
        ),
    )
