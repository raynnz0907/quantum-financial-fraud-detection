"""Multi-layer fraud & AML risk scoring engine combining Classical ML, Quantum VQC, Isolation Forest, and NetworkX."""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.database.models import (
    Account,
    AccountRiskScore,
    FraudAlert,
    ModelPrediction,
    Transaction,
)
from backend.app.services.dataset_service import load_transactions_dataframe
from backend.app.services.graph_service import get_or_build_graph_bundle
from backend.app.services.ml_service import _persist_classical_predictions

logger = get_logger(__name__)

CLASSICAL_RELIABILITY_WEIGHTS: dict[str, float] = {
    "xgboost": 0.55,
    "random_forest": 0.30,
    "logistic_regression": 0.15,
}


def _config_file_path() -> Path:
    return get_settings().models_dir / "detection_config.json"


def get_detection_config() -> dict[str, Any]:
    """Load persisted threshold config or return environment defaults."""
    settings = get_settings()
    defaults = {
        "low_max": int(settings.risk_low_max),
        "medium_max": int(settings.risk_medium_max),
        "anomaly_threshold": float(settings.anomaly_threshold),
        "quantum_max_qubits": int(settings.quantum_max_qubits),
        "quantum_subset_size": int(settings.quantum_subset_size),
    }
    cfg_path = _config_file_path()
    if cfg_path.exists():
        try:
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            defaults.update({k: saved[k] for k in defaults if k in saved})
        except Exception:
            pass
    if defaults["medium_max"] <= defaults["low_max"]:
        defaults["medium_max"] = min(95, defaults["low_max"] + 20)
    return defaults


def update_detection_config(updates: dict[str, Any]) -> dict[str, Any]:
    """Persist updated threshold & quantum configuration."""
    current = get_detection_config()
    for key, val in updates.items():
        if val is not None and key in current:
            current[key] = val
    if current["medium_max"] <= current["low_max"]:
        current["medium_max"] = min(95, int(current["low_max"]) + 10)

    cfg_path = _config_file_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def categorize_risk(score: float, *, low_max: int, medium_max: int) -> str:
    if score > medium_max:
        return "HIGH"
    if score > low_max:
        return "MEDIUM"
    return "LOW"


def _compute_batch_shap_for_flagged(
    flagged_df: pd.DataFrame,
    models_dir: Path,
    *,
    max_shap_rows: int = 250,
) -> dict[str, list[dict[str, float | str]]]:
    """Compute SHAP top-5 feature attributions for flagged transactions using saved XGBoost/RF."""
    if flagged_df.empty:
        return {}

    prep_path = models_dir / "preprocessor.joblib"
    xgb_path = models_dir / "xgboost.joblib"
    rf_path = models_dir / "random_forest.joblib"
    if not prep_path.exists() or (not xgb_path.exists() and not rf_path.exists()):
        return {}

    import joblib
    from ml.preprocessing.pipeline import TransactionPreprocessor

    preprocessor = TransactionPreprocessor.load(prep_path)
    model = joblib.load(xgb_path if xgb_path.exists() else rf_path)

    subset = flagged_df.head(max_shap_rows).copy()
    _, X_unscaled = preprocessor.transform(subset)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_unscaled)

    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        vals = arr[:, :, 1] if arr.ndim == 3 and arr.shape[2] > 1 else (arr[:, :, 0] if arr.ndim == 3 else arr)

    feature_names = list(X_unscaled.columns)
    tx_ids = subset["transaction_id"].astype(str).tolist()
    result: dict[str, list[dict[str, float | str]]] = {}

    for row_idx, tx_id in enumerate(tx_ids):
        row_vals = vals[row_idx]
        contribs = [
            {
                "feature": feature_names[f_idx],
                "shap_value": round(float(row_vals[f_idx]), 5),
                "feature_value": round(float(X_unscaled.iloc[row_idx, f_idx]), 5),
            }
            for f_idx in range(len(feature_names))
        ]
        contribs.sort(key=lambda item: abs(float(item["shap_value"])), reverse=True)
        result[tx_id] = contribs[:5]
    return result


def run_multi_layer_detection(
    db: Session,
    *,
    low_max: int | None = None,
    medium_max: int | None = None,
    anomaly_threshold: float | None = None,
) -> dict[str, Any]:
    """Combine Classical ML, Quantum VQC, Isolation Forest, and Graph signals into 0-100 risk scores and alerts."""
    settings = get_settings()
    cfg = get_detection_config()
    if low_max is not None:
        cfg["low_max"] = int(low_max)
    if medium_max is not None:
        cfg["medium_max"] = int(medium_max)
    if anomaly_threshold is not None:
        cfg["anomaly_threshold"] = float(anomaly_threshold)
    update_detection_config(cfg)

    df = load_transactions_dataframe(db)
    if df.empty:
        raise ValueError("No transactions in database. Upload or load a dataset first.")

    # Ensure classical & anomaly predictions exist for all stored transactions if models are saved
    existing_pred_txs = db.scalar(
        select(func.count(func.distinct(ModelPrediction.transaction_id))).where(
            ModelPrediction.model_name == "xgboost"
        )
    ) or 0
    if existing_pred_txs < len(df) and (settings.models_dir / "preprocessor.joblib").exists():
        _persist_classical_predictions(db, df, settings.models_dir)

    # Load all ModelPrediction rows indexed by transaction_id
    pred_rows = db.scalars(select(ModelPrediction)).all()
    preds_by_tx: dict[str, dict[str, ModelPrediction]] = defaultdict(dict)
    for pr in pred_rows:
        preds_by_tx[pr.transaction_id][pr.model_name] = pr

    # Build/fetch NetworkX graph analytics signals
    graph_bundle = get_or_build_graph_bundle(db)
    patterns = graph_bundle["patterns"]
    account_signals: dict[str, dict[str, Any]] = patterns.get("account_signals", {})
    tx_paths_map: dict[str, list[list[str]]] = patterns.get("transaction_paths", {})

    # Preserve existing analyst notes & statuses for previously alerted transactions
    existing_alerts = db.scalars(select(FraudAlert)).all()
    preserved_state = {
        al.transaction_id: {"status": al.status, "analyst_notes": al.analyst_notes}
        for al in existing_alerts
    }

    amount_p95 = float(np.percentile(df["amount"].to_numpy(dtype=float), 95)) if len(df) > 5 else 10000.0
    amount_p95 = max(amount_p95, 5000.0)

    scored_rows: list[dict[str, Any]] = []
    high_tx_count = 0
    med_tx_count = 0

    # Accumulate per-account max/weighted signals for AccountRiskScore
    acct_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "scores": [],
            "classical": [],
            "quantum": [],
            "anomaly": [],
            "graph": [],
            "alert_count": 0,
            "factors": [],
        }
    )

    for row in df.itertuples(index=False):
        tx_id = str(row.transaction_id)
        sender = str(row.sender_account_id)
        receiver = str(row.receiver_account_id)
        amount = float(row.amount)
        tx_type = str(row.transaction_type)

        tx_preds = preds_by_tx.get(tx_id, {})

        # 1. Calibrated classical probability
        c_num = 0.0
        c_den = 0.0
        best_c_prob = 0.0
        best_c_name = ""
        for m_name, m_w in CLASSICAL_RELIABILITY_WEIGHTS.items():
            mp = tx_preds.get(m_name)
            if mp is not None and mp.probability_score is not None:
                prob = float(mp.probability_score)
                c_num += m_w * prob
                c_den += m_w
                if prob > best_c_prob:
                    best_c_prob = prob
                    best_c_name = m_name
        classical_prob = (c_num / c_den) if c_den > 0 else None

        # 2. Quantum VQC probability (when evaluated on this transaction)
        q_mp = tx_preds.get("quantum_vqc")
        quantum_prob = float(q_mp.probability_score) if q_mp is not None and q_mp.probability_score is not None else None

        # 3. Behavioural Anomaly score (Isolation Forest)
        a_mp = tx_preds.get("isolation_forest")
        anomaly_score = float(a_mp.anomaly_score) if a_mp is not None and a_mp.anomaly_score is not None else 0.0
        anomaly_meta = (a_mp.metadata_json or {}) if a_mp is not None else {}

        # 4. Graph suspicious signal (sender / receiver / path)
        s_sig = account_signals.get(sender, {})
        r_sig = account_signals.get(receiver, {})
        tx_paths = tx_paths_map.get(tx_id, [])
        base_graph = max(
            float(s_sig.get("graph_risk_score", 0.0)),
            float(r_sig.get("graph_risk_score", 0.0)),
        )
        if tx_paths:
            base_graph = max(base_graph, 0.75)
        graph_score = min(1.0, base_graph)

        # Combine available signals with documented reliability weighting
        weighted_parts: list[tuple[float, float]] = []
        if classical_prob is not None:
            weighted_parts.append((0.45, classical_prob))
        if quantum_prob is not None:
            weighted_parts.append((0.20, quantum_prob))
        if a_mp is not None:
            weighted_parts.append((0.20, anomaly_score))
        weighted_parts.append((0.15, graph_score))

        total_w = sum(w for w, _ in weighted_parts) or 1.0
        combined_0_1 = sum(w * val for w, val in weighted_parts) / total_w
        risk_score = round(min(100.0, max(0.0, combined_0_1 * 100.0)), 2)
        risk_cat = categorize_risk(risk_score, low_max=cfg["low_max"], medium_max=cfg["medium_max"])

        reasons: list[str] = []
        if classical_prob is not None and classical_prob >= 0.55:
            reasons.append(f"High predicted fraud probability ({best_c_name}: {best_c_prob * 100:.1f}%)")
        if quantum_prob is not None and quantum_prob >= 0.50:
            reasons.append(f"Quantum VQC (Qiskit Aer) flagged suspicious pattern ({quantum_prob * 100:.1f}%)")
        if anomaly_score >= cfg["anomaly_threshold"]:
            anom_reasons = anomaly_meta.get("reasons") or ["Abnormal transaction behaviour (Isolation Forest)"]
            reasons.extend(anom_reasons[:2])
        if graph_score >= 0.35:
            g_ind = list(s_sig.get("indicators", [])) + list(r_sig.get("indicators", []))
            if g_ind:
                reasons.append(g_ind[0])
            else:
                reasons.append("Suspicious transaction network topology indicator")
        if amount >= amount_p95 and risk_cat != "LOW":
            reasons.append(f"Unusually large {tx_type} transfer (${amount:,.2f})")
        if not reasons and risk_cat != "LOW":
            reasons.append("Elevated multi-layer combined fraud risk score")

        tx_path = tx_paths[0] if tx_paths else [sender, receiver]

        is_alert = risk_cat in ("MEDIUM", "HIGH")
        if risk_cat == "HIGH":
            high_tx_count += 1
        elif risk_cat == "MEDIUM":
            med_tx_count += 1

        # Record account risk stats
        for acct_id in (sender, receiver):
            st = acct_stats[acct_id]
            st["scores"].append(risk_score)
            st["classical"].append((classical_prob or 0.0) * 100.0)
            st["quantum"].append((quantum_prob if quantum_prob is not None else (classical_prob or 0.0)) * 100.0)
            st["anomaly"].append(anomaly_score * 100.0)
            st["graph"].append(graph_score * 100.0)
            if is_alert:
                st["alert_count"] += 1
                for r in reasons[:2]:
                    if r not in st["factors"] and len(st["factors"]) < 6:
                        st["factors"].append(r)

        if is_alert:
            scored_rows.append(
                {
                    "transaction_id": tx_id,
                    "account_id": sender,
                    "risk_score": risk_score,
                    "risk_category": risk_cat,
                    "severity": risk_cat,
                    "reasons": reasons,
                    "classical_prob": round(classical_prob, 4) if classical_prob is not None else None,
                    "quantum_prob": round(quantum_prob, 4) if quantum_prob is not None else None,
                    "anomaly_score": round(anomaly_score, 4),
                    "graph_score": round(graph_score, 4),
                    "transaction_path": tx_path,
                }
            )

    # Sort alerts by highest risk score first and compute SHAP attributions for top alerts
    scored_rows.sort(key=lambda item: item["risk_score"], reverse=True)
    top_alert_ids = [item["transaction_id"] for item in scored_rows[:250]]
    flagged_subset_df = df.loc[df["transaction_id"].isin(top_alert_ids)].copy()
    shap_by_tx = _compute_batch_shap_for_flagged(flagged_subset_df, settings.models_dir)

    # Persist FraudAlerts (replace previous run while keeping analyst notes/status)
    db.execute(delete(FraudAlert))
    alert_records: list[FraudAlert] = []
    for item in scored_rows:
        tx_id = item["transaction_id"]
        prev = preserved_state.get(tx_id, {})
        alert_records.append(
            FraudAlert(
                transaction_id=tx_id,
                account_id=item["account_id"],
                risk_score=item["risk_score"],
                risk_category=item["risk_category"],
                severity=item["severity"],
                status=prev.get("status", "New"),
                reasons=item["reasons"],
                explanation={
                    "classical_probability": item["classical_prob"],
                    "quantum_probability": item["quantum_prob"],
                    "anomaly_score": item["anomaly_score"],
                    "graph_score": item["graph_score"],
                    "shap_top_features": shap_by_tx.get(tx_id, []),
                    "advisory": (
                        "Generated for human AML investigation only; do not automatically block accounts."
                    ),
                },
                transaction_path=item["transaction_path"],
                analyst_notes=prev.get("analyst_notes"),
            )
        )
    if alert_records:
        db.add_all(alert_records)

    # Persist AccountRiskScore for every account in SQLite
    db.execute(delete(AccountRiskScore))
    all_accounts = db.scalars(select(Account.account_id)).all()
    acct_records: list[AccountRiskScore] = []
    high_risk_accounts = 0

    for acct_id in all_accounts:
        st = acct_stats.get(acct_id)
        if not st or not st["scores"]:
            acct_records.append(
                AccountRiskScore(
                    account_id=acct_id,
                    risk_score=0.0,
                    risk_category="LOW",
                    classical_score=0.0,
                    quantum_score=0.0,
                    anomaly_score=0.0,
                    graph_score=0.0,
                    alert_count=0,
                    factors=[],
                )
            )
            continue

        max_s = max(st["scores"])
        mean_s = float(np.mean(st["scores"]))
        # Account risk blends peak suspicious transaction (70%) and mean activity (30%)
        acct_score = round(0.70 * max_s + 0.30 * mean_s, 2)
        acct_cat = categorize_risk(acct_score, low_max=cfg["low_max"], medium_max=cfg["medium_max"])
        if acct_cat == "HIGH":
            high_risk_accounts += 1

        acct_records.append(
            AccountRiskScore(
                account_id=acct_id,
                risk_score=acct_score,
                risk_category=acct_cat,
                classical_score=round(float(max(st["classical"])), 2),
                quantum_score=round(float(max(st["quantum"])), 2),
                anomaly_score=round(float(max(st["anomaly"])), 2),
                graph_score=round(float(max(st["graph"])), 2),
                alert_count=int(st["alert_count"]),
                factors=st["factors"],
            )
        )

    if acct_records:
        db.add_all(acct_records)
    db.commit()

    logger.info(
        "Risk detection completed: scored=%d, alerts=%d, high_tx=%d, med_tx=%d, high_accounts=%d",
        len(df),
        len(alert_records),
        high_tx_count,
        med_tx_count,
        high_risk_accounts,
    )
    return {
        "transactions_scored": int(len(df)),
        "alerts_generated": int(len(alert_records)),
        "high_risk_transactions": int(high_tx_count),
        "medium_risk_transactions": int(med_tx_count),
        "high_risk_accounts": int(high_risk_accounts),
        "thresholds": cfg,
    }


def list_fraud_alerts(
    db: Session,
    *,
    status_filter: str | None = None,
    severity_filter: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Query FraudAlert joined with Transaction details."""
    query = (
        select(FraudAlert, Transaction)
        .join(Transaction, FraudAlert.transaction_id == Transaction.transaction_id)
    )
    count_query = select(func.count(FraudAlert.id))

    conditions = []
    if status_filter and status_filter.upper() != "ALL":
        conditions.append(FraudAlert.status == status_filter)
    if severity_filter and severity_filter.upper() != "ALL":
        conditions.append(FraudAlert.severity == severity_filter.upper())

    if conditions:
        query = query.where(*conditions)
        count_query = count_query.where(*conditions)

    total = db.scalar(count_query) or 0
    rows = db.execute(
        query.order_by(FraudAlert.risk_score.desc(), FraudAlert.id.desc()).limit(limit)
    ).all()

    items = [
        {
            "id": al.id,
            "transaction_id": al.transaction_id,
            "account_id": al.account_id,
            "sender_account_id": tx.sender_account_id,
            "receiver_account_id": tx.receiver_account_id,
            "amount": tx.amount,
            "transaction_type": tx.transaction_type,
            "timestamp": tx.timestamp,
            "risk_score": al.risk_score,
            "risk_category": al.risk_category,
            "severity": al.severity,
            "status": al.status,
            "reasons": al.reasons or [],
            "explanation": al.explanation or {},
            "transaction_path": al.transaction_path or [],
            "analyst_notes": al.analyst_notes,
            "created_at": al.created_at,
            "updated_at": al.updated_at,
        }
        for al, tx in rows
    ]
    return {"total": int(total), "items": items}


def update_fraud_alert(
    db: Session,
    alert_id: int,
    *,
    status_value: str | None = None,
    analyst_notes: str | None = None,
) -> dict[str, Any] | None:
    """Update analyst investigation status or notes on a FraudAlert."""
    row = db.execute(
        select(FraudAlert, Transaction)
        .join(Transaction, FraudAlert.transaction_id == Transaction.transaction_id)
        .where(FraudAlert.id == alert_id)
    ).first()
    if row is None:
        return None

    al, tx = row
    if status_value is not None:
        al.status = status_value
    if analyst_notes is not None:
        al.analyst_notes = analyst_notes
    al.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(al)

    return {
        "id": al.id,
        "transaction_id": al.transaction_id,
        "account_id": al.account_id,
        "sender_account_id": tx.sender_account_id,
        "receiver_account_id": tx.receiver_account_id,
        "amount": tx.amount,
        "transaction_type": tx.transaction_type,
        "timestamp": tx.timestamp,
        "risk_score": al.risk_score,
        "risk_category": al.risk_category,
        "severity": al.severity,
        "status": al.status,
        "reasons": al.reasons or [],
        "explanation": al.explanation or {},
        "transaction_path": al.transaction_path or [],
        "analyst_notes": al.analyst_notes,
        "created_at": al.created_at,
        "updated_at": al.updated_at,
    }


def get_detection_summary(db: Session) -> dict[str, Any]:
    """Compute live detection summary KPIs and time-bucketed volume trends from SQLite."""
    cfg = get_detection_config()
    total_tx = db.scalar(select(func.count(Transaction.id))) or 0
    total_accts = db.scalar(select(func.count(Account.id))) or 0
    total_vol = db.scalar(select(func.coalesce(func.sum(Transaction.amount), 0.0))) or 0.0

    total_alerts = db.scalar(select(func.count(FraudAlert.id))) or 0
    high_alerts = db.scalar(select(func.count(FraudAlert.id)).where(FraudAlert.severity == "HIGH")) or 0
    med_alerts = db.scalar(select(func.count(FraudAlert.id)).where(FraudAlert.severity == "MEDIUM")) or 0
    open_alerts = (
        db.scalar(
            select(func.count(FraudAlert.id)).where(
                FraudAlert.status.in_(["New", "Under Investigation"])
            )
        )
        or 0
    )

    high_accts = (
        db.scalar(select(func.count(AccountRiskScore.id)).where(AccountRiskScore.risk_category == "HIGH"))
        or 0
    )
    med_accts = (
        db.scalar(select(func.count(AccountRiskScore.id)).where(AccountRiskScore.risk_category == "MEDIUM"))
        or 0
    )
    low_accts = max(0, int(total_accts) - int(high_accts) - int(med_accts))

    labeled_fraud = (
        db.scalar(select(func.count(Transaction.id)).where(Transaction.is_fraud_label == 1)) or 0
    )
    suspicious_tx = int(total_alerts) if total_alerts > 0 else int(labeled_fraud)
    detection_rate = round((suspicious_tx / total_tx) * 100.0, 2) if total_tx > 0 else 0.0

    # Time-bucketed trends (max ~24 buckets across time span)
    volume_trends: list[dict[str, Any]] = []
    if total_tx > 0:
        alert_tx_ids = set(db.scalars(select(FraudAlert.transaction_id)).all())
        tx_rows = db.execute(
            select(Transaction.transaction_id, Transaction.timestamp, Transaction.amount, Transaction.is_fraud_label)
            .order_by(Transaction.timestamp.asc())
        ).all()
        if tx_rows:
            df_t = pd.DataFrame(
                tx_rows,
                columns=["transaction_id", "timestamp", "amount", "is_fraud_label"],
            )
            df_t["timestamp"] = pd.to_datetime(df_t["timestamp"], utc=True)
            df_t["is_susp"] = df_t.apply(
                lambda r: (r["transaction_id"] in alert_tx_ids) if alert_tx_ids else (r["is_fraud_label"] == 1),
                axis=1,
            )
            span_hours = max(
                (df_t["timestamp"].max() - df_t["timestamp"].min()).total_seconds() / 3600.0,
                1.0,
            )
            freq = "D" if span_hours > 96 else ("6h" if span_hours > 24 else "h")
            df_t["period"] = df_t["timestamp"].dt.floor(freq).dt.strftime("%m-%d %H:%M" if freq != "D" else "%Y-%m-%d")
            grouped = df_t.groupby("period", sort=False).agg(
                total_volume=("amount", "sum"),
                tx_count=("amount", "count"),
                suspicious_count=("is_susp", "sum"),
            )
            # Downsample to <= 30 points if needed
            if len(grouped) > 30:
                step = max(1, len(grouped) // 30)
                grouped = grouped.iloc[::step]
            volume_trends = [
                {
                    "period": str(period),
                    "total_volume": round(float(row["total_volume"]), 2),
                    "tx_count": int(row["tx_count"]),
                    "suspicious_count": int(row["suspicious_count"]),
                }
                for period, row in grouped.iterrows()
            ]

    return {
        "total_transactions": int(total_tx),
        "total_accounts": int(total_accts),
        "total_volume": round(float(total_vol), 2),
        "suspicious_transactions": int(suspicious_tx),
        "high_risk_accounts": int(high_accts),
        "medium_risk_accounts": int(med_accts),
        "low_risk_accounts": int(low_accts),
        "total_alerts": int(total_alerts),
        "high_alerts": int(high_alerts),
        "medium_alerts": int(med_alerts),
        "open_alerts": int(open_alerts),
        "detection_rate_pct": detection_rate,
        "volume_trends": volume_trends,
        "thresholds": cfg,
    }


def export_alerts_csv(db: Session) -> str:
    """Export persisted FraudAlerts as CSV text."""
    data = list_fraud_alerts(db, limit=5000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Alert ID",
            "Transaction ID",
            "Sender Account",
            "Receiver Account",
            "Amount",
            "Type",
            "Timestamp",
            "Risk Score",
            "Severity",
            "Status",
            "Reasons",
            "Transaction Path",
            "Analyst Notes",
        ]
    )
    for item in data["items"]:
        writer.writerow(
            [
                item["id"],
                item["transaction_id"],
                item["sender_account_id"],
                item["receiver_account_id"],
                item["amount"],
                item["transaction_type"],
                item["timestamp"].isoformat() if hasattr(item["timestamp"], "isoformat") else item["timestamp"],
                item["risk_score"],
                item["severity"],
                item["status"],
                " | ".join(item["reasons"]),
                " -> ".join(item["transaction_path"]),
                item["analyst_notes"] or "",
            ]
        )
    return buf.getvalue()
