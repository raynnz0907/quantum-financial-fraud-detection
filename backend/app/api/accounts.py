"""Account inspection API routes (expanded in graph & scoring milestones)."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models import Account, Transaction
from backend.app.database.session import get_db
from backend.app.schemas.common import MilestoneStubResponse

router = APIRouter(prefix="/accounts", tags=["Accounts"])


@router.get("")
def list_accounts(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    """List ingested financial accounts with aggregate activity metrics."""
    total = db.scalar(select(func.count(Account.id))) or 0
    accounts = db.scalars(
        select(Account)
        .order_by((Account.total_sent + Account.total_received).desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return {
        "total": int(total),
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "account_id": acct.account_id,
                "account_type": acct.account_type,
                "total_sent": acct.total_sent,
                "total_received": acct.total_received,
                "tx_count_out": acct.tx_count_out,
                "tx_count_in": acct.tx_count_in,
                "avg_tx_amount": acct.avg_tx_amount,
                "is_synthetic": acct.is_synthetic,
                "first_seen_at": acct.first_seen_at,
                "last_seen_at": acct.last_seen_at,
            }
            for acct in accounts
        ],
    }


@router.get("/{account_id}")
def get_account(account_id: str, db: Session = Depends(get_db)) -> dict:
    """Retrieve account profile and recent incoming/outgoing transactions."""
    acct = db.scalar(select(Account).where(Account.account_id == account_id))
    if acct is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Account '{account_id}' not found.",
        )

    outgoing = db.scalars(
        select(Transaction)
        .where(Transaction.sender_account_id == account_id)
        .order_by(Transaction.timestamp.desc())
        .limit(25)
    ).all()
    incoming = db.scalars(
        select(Transaction)
        .where(Transaction.receiver_account_id == account_id)
        .order_by(Transaction.timestamp.desc())
        .limit(25)
    ).all()

    return {
        "account_id": acct.account_id,
        "account_type": acct.account_type,
        "total_sent": acct.total_sent,
        "total_received": acct.total_received,
        "tx_count_out": acct.tx_count_out,
        "tx_count_in": acct.tx_count_in,
        "avg_tx_amount": acct.avg_tx_amount,
        "is_synthetic": acct.is_synthetic,
        "first_seen_at": acct.first_seen_at,
        "last_seen_at": acct.last_seen_at,
        "recent_outgoing_count": len(outgoing),
        "recent_incoming_count": len(incoming),
    }


@router.get("/{account_id}/network", response_model=MilestoneStubResponse)
def get_account_network(account_id: str) -> MilestoneStubResponse:
    """Placeholder for NetworkX ego-graph endpoint (implemented in Graph Analysis milestone)."""
    return MilestoneStubResponse(
        status="pending_milestone",
        message=f"Account network graph for '{account_id}' will be enabled in the Graph Analysis milestone.",
        endpoint=f"/api/accounts/{account_id}/network",
    )
