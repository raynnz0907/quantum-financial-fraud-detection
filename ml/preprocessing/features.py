"""Causal transaction & account-behaviour feature engineering (zero data leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURE_COLUMNS: list[str] = [
    "amount",
    "log_amount",
    "tx_frequency",
    "avg_tx_amount",
    "max_tx_amount",
    "min_tx_amount",
    "time_diff_prev_tx",
    "is_first_sender_tx",
    "unique_receivers",
    "unique_senders",
    "account_tx_volume",
    "tx_velocity",
    "amount_deviation_from_history",
    "hour_of_day",
    "is_transfer_or_cashout",
    "orig_balance_ratio",
    "orig_balance_drain_ratio",
    "dest_balance_delta",
]

BEHAVIOURAL_FEATURE_COLUMNS: list[str] = [
    "amount",
    "log_amount",
    "tx_frequency",
    "avg_tx_amount",
    "max_tx_amount",
    "min_tx_amount",
    "time_diff_prev_tx",
    "unique_receivers",
    "unique_senders",
    "account_tx_volume",
    "tx_velocity",
    "amount_deviation_from_history",
]


def engineer_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal transaction and account-level behavioural features.

    All expanding/historical features for a transaction at row `t` depend strictly on
    transactions up to time `t` within the provided dataframe, preventing future leakage.
    """
    if df.empty:
        return pd.DataFrame(columns=NUMERIC_FEATURE_COLUMNS + ["transaction_type"])

    work = df.copy()
    work["_orig_order"] = np.arange(len(work))
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values(["timestamp", "_orig_order"]).reset_index(drop=True)

    amounts = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0).astype(float)
    ts_seconds = (
        work["timestamp"] - pd.Timestamp("1970-01-01", tz="UTC")
    ).dt.total_seconds().astype(float)

    senders = work["sender_account_id"].astype(str).tolist()
    receivers = work["receiver_account_id"].astype(str).tolist()
    amt_list = amounts.tolist()
    ts_list = ts_seconds.tolist()

    n = len(work)
    tx_frequency = np.zeros(n, dtype=float)
    avg_tx_amount = np.zeros(n, dtype=float)
    max_tx_amount = np.zeros(n, dtype=float)
    min_tx_amount = np.zeros(n, dtype=float)
    time_diff_prev_tx = np.zeros(n, dtype=float)
    is_first_sender_tx = np.zeros(n, dtype=float)
    unique_receivers = np.zeros(n, dtype=float)
    unique_senders = np.zeros(n, dtype=float)
    account_tx_volume = np.zeros(n, dtype=float)
    tx_velocity = np.zeros(n, dtype=float)
    amount_deviation = np.zeros(n, dtype=float)

    # Track causal per-account state sequentially
    sender_state: dict[str, dict[str, object]] = {}
    receiver_senders: dict[str, set[str]] = {}

    for i in range(n):
        s_acc = senders[i]
        r_acc = receivers[i]
        amt = amt_list[i]
        t_sec = ts_list[i]

        r_set = receiver_senders.setdefault(r_acc, set())
        r_set.add(s_acc)
        unique_senders[i] = float(len(r_set))

        state = sender_state.get(s_acc)
        if state is None:
            is_first_sender_tx[i] = 1.0
            tx_frequency[i] = 1.0
            avg_tx_amount[i] = amt
            max_tx_amount[i] = amt
            min_tx_amount[i] = amt
            time_diff_prev_tx[i] = 0.0
            unique_receivers[i] = 1.0
            account_tx_volume[i] = amt
            tx_velocity[i] = 1.0
            amount_deviation[i] = 0.0

            sender_state[s_acc] = {
                "count": 1,
                "sum": amt,
                "sum_sq": amt * amt,
                "max": amt,
                "min": amt,
                "first_ts": t_sec,
                "last_ts": t_sec,
                "receivers": {r_acc},
            }
        else:
            prev_count = int(state["count"])  # type: ignore[arg-type]
            prev_sum = float(state["sum"])  # type: ignore[arg-type]
            prev_sum_sq = float(state["sum_sq"])  # type: ignore[arg-type]
            prev_mean = prev_sum / prev_count
            prev_var = max(0.0, (prev_sum_sq / prev_count) - (prev_mean * prev_mean))
            prev_std = float(np.sqrt(prev_var))

            # Deviation measured strictly against prior history of this sender
            amount_deviation[i] = (amt - prev_mean) / max(prev_std, 1.0)

            new_count = prev_count + 1
            new_sum = prev_sum + amt
            new_sum_sq = prev_sum_sq + amt * amt
            new_max = max(float(state["max"]), amt)  # type: ignore[arg-type]
            new_min = min(float(state["min"]), amt)  # type: ignore[arg-type]
            last_ts = float(state["last_ts"])  # type: ignore[arg-type]
            first_ts = float(state["first_ts"])  # type: ignore[arg-type]
            rec_set: set[str] = state["receivers"]  # type: ignore[assignment]
            rec_set.add(r_acc)

            dt = max(0.0, float(t_sec - last_ts))
            elapsed_hours = max(float(t_sec - first_ts) / 3600.0, 1.0 / 60.0)

            is_first_sender_tx[i] = 0.0
            tx_frequency[i] = float(new_count)
            avg_tx_amount[i] = new_sum / new_count
            max_tx_amount[i] = new_max
            min_tx_amount[i] = new_min
            time_diff_prev_tx[i] = dt
            unique_receivers[i] = float(len(rec_set))
            account_tx_volume[i] = new_sum
            tx_velocity[i] = float(new_count) / elapsed_hours

            state["count"] = new_count
            state["sum"] = new_sum
            state["sum_sq"] = new_sum_sq
            state["max"] = new_max
            state["min"] = new_min
            state["last_ts"] = t_sec

    tx_types = work["transaction_type"].fillna("UNKNOWN").astype(str).str.upper()

    old_orig = (
        pd.to_numeric(work["old_balance_orig"], errors="coerce").fillna(0.0)
        if "old_balance_orig" in work.columns
        else pd.Series(0.0, index=work.index)
    )
    new_orig = (
        pd.to_numeric(work["new_balance_orig"], errors="coerce").fillna(0.0)
        if "new_balance_orig" in work.columns
        else pd.Series(0.0, index=work.index)
    )
    old_dest = (
        pd.to_numeric(work["old_balance_dest"], errors="coerce").fillna(0.0)
        if "old_balance_dest" in work.columns
        else pd.Series(0.0, index=work.index)
    )
    new_dest = (
        pd.to_numeric(work["new_balance_dest"], errors="coerce").fillna(0.0)
        if "new_balance_dest" in work.columns
        else pd.Series(0.0, index=work.index)
    )

    has_orig_bal = old_orig > 0
    orig_balance_ratio = np.where(has_orig_bal, amounts / (old_orig + 1.0), 0.0)
    orig_balance_drain_ratio = np.where(has_orig_bal, (old_orig - new_orig) / (old_orig + 1.0), 0.0)
    dest_balance_delta = (new_dest - old_dest).astype(float)

    features = pd.DataFrame(
        {
            "amount": amounts,
            "log_amount": np.log1p(np.maximum(amounts, 0.0)),
            "tx_frequency": tx_frequency,
            "avg_tx_amount": avg_tx_amount,
            "max_tx_amount": max_tx_amount,
            "min_tx_amount": min_tx_amount,
            "time_diff_prev_tx": time_diff_prev_tx,
            "is_first_sender_tx": is_first_sender_tx,
            "unique_receivers": unique_receivers,
            "unique_senders": unique_senders,
            "account_tx_volume": account_tx_volume,
            "tx_velocity": tx_velocity,
            "amount_deviation_from_history": amount_deviation,
            "hour_of_day": work["timestamp"].dt.hour.astype(float),
            "is_transfer_or_cashout": tx_types.isin(["TRANSFER", "CASH_OUT"]).astype(float),
            "orig_balance_ratio": orig_balance_ratio,
            "orig_balance_drain_ratio": orig_balance_drain_ratio,
            "dest_balance_delta": dest_balance_delta,
            "transaction_type": tx_types,
            "_orig_order": work["_orig_order"],
        },
        index=work.index,
    )

    # Restore caller's original row order so alignment with labels/IDs is exact
    features = features.sort_values("_orig_order").drop(columns=["_orig_order"]).reset_index(drop=True)
    return features
