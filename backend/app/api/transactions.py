"""Transaction querying API routes."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.schemas.transaction import TransactionDetailResponse, TransactionListResponse
from backend.app.services.dataset_service import get_transaction_by_id, list_transactions

router = APIRouter(prefix="/transactions", tags=["Transactions"])


@router.get("", response_model=TransactionListResponse)
def get_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    transaction_id: str | None = Query(default=None),
    sender_account_id: str | None = Query(default=None),
    receiver_account_id: str | None = Query(default=None),
    transaction_type: str | None = Query(default=None),
    min_amount: float | None = Query(default=None, ge=0),
    max_amount: float | None = Query(default=None, ge=0),
    db: Session = Depends(get_db),
) -> TransactionListResponse:
    """Return paginated, filterable transaction records."""
    total, items = list_transactions(
        db,
        limit=limit,
        offset=offset,
        transaction_id=transaction_id,
        sender_account_id=sender_account_id,
        receiver_account_id=receiver_account_id,
        transaction_type=transaction_type,
        min_amount=min_amount,
        max_amount=max_amount,
    )
    return TransactionListResponse(total=total, limit=limit, offset=offset, items=items)


@router.get("/suspicious", response_model=TransactionListResponse)
def get_suspicious_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> TransactionListResponse:
    """Return transactions flagged as suspicious or labeled as fraud."""
    total, items = list_transactions(
        db,
        limit=limit,
        offset=offset,
        only_labeled_fraud=True,
    )
    return TransactionListResponse(total=total, limit=limit, offset=offset, items=items)


@router.get("/{transaction_id}", response_model=TransactionDetailResponse)
def get_transaction(
    transaction_id: str,
    db: Session = Depends(get_db),
) -> TransactionDetailResponse:
    """Retrieve full details for a single transaction by ID."""
    tx = get_transaction_by_id(db, transaction_id)
    if tx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction '{transaction_id}' not found.",
        )
    return TransactionDetailResponse.model_validate(tx)
