"""Unsupervised behavioural anomaly detection using Scikit-learn Isolation Forest."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ml.preprocessing.features import BEHAVIOURAL_FEATURE_COLUMNS, engineer_transaction_features

FEATURE_REASON_MESSAGES: dict[str, str] = {
    "amount": "Unusually large transfer amount",
    "log_amount": "Unusually large transfer magnitude",
    "tx_frequency": "Abnormally frequent account transactions",
    "avg_tx_amount": "Elevated average account transfer size",
    "max_tx_amount": "Unusually high historical peak amount",
    "min_tx_amount": "Unusual minimum transfer baseline",
    "time_diff_prev_tx": "Unusual interval between consecutive transactions",
    "unique_receivers": "Unusual multi-destination receiver spread",
    "unique_senders": "Multiple distinct senders converging on receiver",
    "account_tx_volume": "Sudden spike in cumulative account volume",
    "tx_velocity": "Abnormal transaction velocity",
    "amount_deviation_from_history": "Significant deviation from historical account behaviour",
}


@dataclass
class AnomalyScoreResult:
    """Per-transaction anomaly score, binary flag, and human-readable reasons."""

    anomaly_score: float
    is_anomaly: bool
    reasons: list[str]
    top_deviating_features: dict[str, float]


class BehaviouralAnomalyDetector:
    """Unsupervised Isolation Forest detector trained independently of fraud labels."""

    def __init__(
        self,
        *,
        contamination: float | str = "auto",
        n_estimators: int = 200,
        threshold: float = 0.65,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.threshold = float(threshold)
        self.random_state = random_state

        self.feature_columns: list[str] = list(BEHAVIOURAL_FEATURE_COLUMNS)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self._raw_low: float = 0.0
        self._raw_high: float = 1.0
        self.training_time_sec: float = 0.0
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "BehaviouralAnomalyDetector":
        """Fit Isolation Forest strictly on behavioural features (never uses fraud labels)."""
        start = time.perf_counter()
        engineered = engineer_transaction_features(df)
        X_raw = engineered[self.feature_columns].to_numpy(dtype=float)
        X_imp = self.imputer.fit_transform(X_raw)
        X_scaled = self.scaler.fit_transform(X_imp)

        self.model.fit(X_scaled)
        # Higher raw_anomaly = more anomalous (-score_samples is positive; larger for outliers)
        raw_anomaly = -self.model.score_samples(X_scaled)
        self._raw_low = float(np.percentile(raw_anomaly, 5))
        self._raw_high = float(np.percentile(raw_anomaly, 99))
        if self._raw_high <= self._raw_low:
            self._raw_high = self._raw_low + 1e-6

        self.training_time_sec = round(time.perf_counter() - start, 4)
        self.is_fitted = True
        return self

    def _normalize_scores(self, raw_anomaly: np.ndarray) -> np.ndarray:
        span = max(self._raw_high - self._raw_low, 1e-6)
        scaled = (raw_anomaly - self._raw_low) / span
        return np.clip(scaled, 0.0, 1.0)

    def score_transactions(
        self,
        df: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> list[AnomalyScoreResult]:
        """Compute normalized anomaly scores in [0, 1] and feature-level explanations."""
        if not self.is_fitted:
            raise RuntimeError("BehaviouralAnomalyDetector must be fitted before scoring.")
        if df.empty:
            return []

        active_threshold = float(self.threshold if threshold is None else threshold)
        engineered = engineer_transaction_features(df)
        X_raw = engineered[self.feature_columns].to_numpy(dtype=float)
        X_imp = self.imputer.transform(X_raw)
        X_scaled = self.scaler.transform(X_imp)

        raw_anomaly = -self.model.score_samples(X_scaled)
        norm_scores = self._normalize_scores(raw_anomaly)

        results: list[AnomalyScoreResult] = []
        for idx in range(len(df)):
            score = float(round(float(norm_scores[idx]), 4))
            is_anom = score >= active_threshold

            # Measure directional or magnitude deviations in standardized feature space
            z_row = X_scaled[idx]
            deviations: list[tuple[str, float]] = []
            for col_idx, col_name in enumerate(self.feature_columns):
                z_val = float(z_row[col_idx])
                # Short interval is suspicious when negative; other metrics when elevated
                if col_name == "time_diff_prev_tx":
                    severity = abs(z_val) if z_val < -0.5 else max(0.0, z_val)
                else:
                    severity = max(0.0, z_val)
                deviations.append((col_name, severity))

            deviations.sort(key=lambda item: item[1], reverse=True)
            top_feats = {name: round(val, 3) for name, val in deviations[:4] if val > 0.5}

            reasons: list[str] = []
            if is_anom:
                for feat_name, sev in deviations[:3]:
                    if sev >= 1.0:
                        reasons.append(FEATURE_REASON_MESSAGES.get(feat_name, f"Anomalous {feat_name}"))
                if not reasons:
                    reasons.append("Multivariate behavioural pattern deviates from account baseline")
            else:
                reasons.append("Behavioural indicators within expected baseline")

            results.append(
                AnomalyScoreResult(
                    anomaly_score=score,
                    is_anomaly=is_anom,
                    reasons=reasons,
                    top_deviating_features=top_feats,
                )
            )
        return results

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "BehaviouralAnomalyDetector":
        return joblib.load(path)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_name": "isolation_forest",
            "model_type": "anomaly",
            "n_estimators": self.n_estimators,
            "contamination": str(self.contamination),
            "threshold": self.threshold,
            "feature_count": len(self.feature_columns),
            "features": self.feature_columns,
            "training_time_sec": self.training_time_sec,
        }
