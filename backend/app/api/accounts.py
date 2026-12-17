"""Account inspection, risk profiling, and NetworkX ego-graph API routes."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models import Account, AccountRiskScore, FraudAlert, Transaction
from backend.app.database.session import get_db
from backend.app.schemas.graph import AccountNetworkResponse
from backend.app.services.graph_service import get_account_network_payload

router = APIRouter(prefix="/accounts", tags=["Accounts"])


@router.get("")
def list_accounts(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None),
    risk_category: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """List ingested financial accounts with aggregate activity and risk score metadata."""
    query = select(Account, AccountRiskScore).outerjoin(
        AccountRiskScore, Account.account_id == AccountRiskScore.account_id
    )
    count_query = select(func.count(Account.id)).outerjoin(
        AccountRiskScore, Account.account_id == AccountRiskScore.account_id
    )

    conditions = []
    if search:
        pattern = f"%{search.strip()}%"
        conditions.append(Account.account_id.ilike(pattern))
    if risk_category and risk_category.strip().upper() != "ALL":
        conditions.append(AccountRiskScore.risk_category == risk_category.strip().upper())

    if conditions:
        query = query.where(*conditions)
        count_query = count_query.where(*conditions)

    total = db.scalar(count_query) or 0
    rows = db.execute(
        query.order_by(
            func.coalesce(AccountRiskScore.risk_score, 0.0).desc(),
            (Account.total_sent + Account.total_received).desc(),
        )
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
                "risk_score": float(rs.risk_score) if rs else 0.0,
                "risk_category": rs.risk_category if rs else "LOW",
                "alert_count": int(rs.alert_count) if rs else 0,
            }
            for acct, rs in rows
        ],
    }


@router.get("/{account_id}")
def get_account(account_id: str, db: Session = Depends(get_db)) -> dict:
    """Retrieve full account profile, transactions, counterparties, risk profile, and alerts."""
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

    net = get_account_network_payload(db, account_id, depth=1, max_nodes=30)
    rs = db.scalar(select(AccountRiskScore).where(AccountRiskScore.account_id == account_id))
    alerts = db.scalars(
        select(FraudAlert)
        .where(FraudAlert.account_id == account_id)
        .order_by(FraudAlert.risk_score.desc(), FraudAlert.id.desc())
        .limit(25)
    ).all()

    # Merge incoming/outgoing counterparties into INCOMING / OUTGOING / BIDIRECTIONAL entries
    cp_map: dict[str, dict] = {}
    for entry in (net["connected_accounts"] if net else []):
        cid = entry["account_id"]
        direction = entry["direction"].upper()
        if cid not in cp_map:
            cp_map[cid] = {
                "account_id": cid,
                "direction": direction,
                "tx_count": int(entry["tx_count"]),
                "total_amount": float(entry["total_amount"]),
            }
        else:
            cp_map[cid]["direction"] = "BIDIRECTIONAL"
            cp_map[cid]["tx_count"] += int(entry["tx_count"])
            cp_map[cid]["total_amount"] = round(
                cp_map[cid]["total_amount"] + float(entry["total_amount"]), 2
            )

    risk_score_val = float(rs.risk_score) if rs else round((net["graph_risk_score"] if net else 0.0) * 100.0, 2)
    risk_cat = rs.risk_category if rs else ("HIGH" if risk_score_val >= 70 else ("MEDIUM" if risk_score_val >= 40 else "LOW"))
    graph_score_pct = float(rs.graph_score) if rs else round((net["graph_risk_score"] if net else 0.0) * 100.0, 2)
    factors = list(rs.factors or []) if rs else list(net["indicators"] if net else [])

    def _serialize_tx(t: Transaction) -> dict:
        return {
            "id": t.id,
            "transaction_id": t.transaction_id,
            "dataset_id": t.dataset_id,
            "sender_account_id": t.sender_account_id,
            "receiver_account_id": t.receiver_account_id,
            "amount": t.amount,
            "transaction_type": t.transaction_type,
            "timestamp": t.timestamp.isoformat(),
            "status": t.status,
            "is_fraud_label": t.is_fraud_label,
            "is_synthetic": t.is_synthetic,
            "risk_score": None,
            "risk_category": None,
            "is_suspicious": t.is_fraud_label == 1,
        }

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
        "risk_score": risk_score_val,
        "risk_category": risk_cat,
        "alert_count": int(rs.alert_count) if rs else len(alerts),
        "community_id": net["community_id"] if net else None,
        "graph_risk_score": net["graph_risk_score"] if net else 0.0,
        "graph_indicators": net["indicators"] if net else [],
        "connected_accounts_count": len(cp_map),
        "connected_accounts": sorted(cp_map.values(), key=lambda x: x["total_amount"], reverse=True),
        "outgoing_transactions": [_serialize_tx(t) for t in outgoing],
        "incoming_transactions": [_serialize_tx(t) for t in incoming],
        "risk_profile": {
            "risk_score": risk_score_val,
            "risk_category": risk_cat,
            "classical_score": float(rs.classical_score) if rs else 0.0,
            "quantum_score": float(rs.quantum_score) if rs else 0.0,
            "anomaly_score": float(rs.anomaly_score) if rs else 0.0,
            "graph_score": graph_score_pct,
            "alert_count": int(rs.alert_count) if rs else len(alerts),
            "factors": factors,
        },
        "alerts": [
            {
                "id": al.id,
                "transaction_id": al.transaction_id,
                "risk_score": al.risk_score,
                "severity": al.severity,
                "status": al.status,
                "reasons": al.reasons or [],
                "created_at": al.created_at.isoformat(),
            }
            for al in alerts
        ],
    }


@router.get("/{account_id}/network", response_model=AccountNetworkResponse)
def get_account_network(
    account_id: str,
    depth: int = Query(default=2, ge=1, le=3),
    hops: int | None = Query(default=None, ge=1, le=3),
    max_nodes: int = Query(default=60, ge=5, le=200),
    db: Session = Depends(get_db),
) -> AccountNetworkResponse:
    """Return interactive NetworkX ego-graph, transactions, and suspicious paths for an account."""
    effective_depth = hops if hops is not None else depth
    payload = get_account_network_payload(db, account_id, depth=effective_depth, max_nodes=max_nodes)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Account '{account_id}' not found.",
        )
    return AccountNetworkResponse(**payload)
