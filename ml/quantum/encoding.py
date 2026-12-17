"""Leakage-free feature selection and rotation-angle encoding for quantum circuits."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import MinMaxScaler

# Ordered by domain relevance for fraud & AML detection when selecting 4-6 qubits
DEFAULT_QUANTUM_FEATURES: tuple[str, ...] = (
    "log_amount",
    "orig_balance_drain_ratio",
    "amount_deviation_from_history",
    "tx_velocity",
    "is_transfer_or_cashout",
    "dest_balance_delta",
)


class QuantumFeatureEncoder:
    """Selects 4-6 features and scales them strictly on training data into qubit angles."""

    def __init__(
        self,
        *,
        n_qubits: int = 4,
        feature_names: list[str] | None = None,
        selection_method: Literal["curated", "mutual_info"] = "curated",
        angle_range: tuple[float, float] = (0.0, float(np.pi)),
        random_state: int = 42,
    ) -> None:
        if not 2 <= n_qubits <= 8:
            raise ValueError(f"n_qubits must be between 2 and 8 for tractable local simulation; got {n_qubits}.")
        if angle_range[0] >= angle_range[1]:
            raise ValueError("angle_range lower bound must be strictly less than upper bound.")

        self.n_qubits = int(n_qubits)
        self.requested_features = list(feature_names) if feature_names else None
        self.selection_method = selection_method
        self.angle_range = (float(angle_range[0]), float(angle_range[1]))
        self.random_state = int(random_state)

        self.selected_features: list[str] = []
        self.scaler = MinMaxScaler(feature_range=self.angle_range)
        self.is_fitted: bool = False

    def _select_features(self, X_train: pd.DataFrame, y_train: np.ndarray | None) -> list[str]:
        available = list(X_train.columns)
        if self.requested_features is not None:
            missing = [col for col in self.requested_features if col not in available]
            if missing:
                raise ValueError(f"Requested quantum features missing from dataframe: {missing}")
            if len(self.requested_features) != self.n_qubits:
                raise ValueError(
                    f"Expected {self.n_qubits} quantum features to match n_qubits, got {len(self.requested_features)}."
                )
            return list(self.requested_features)

        if self.selection_method == "mutual_info" and y_train is not None and len(np.unique(y_train)) >= 2:
            # Score candidate numeric features strictly on the training partition
            scores = mutual_info_classif(
                X_train.to_numpy(dtype=float),
                np.asarray(y_train, dtype=int),
                random_state=self.random_state,
            )
            ranked = sorted(zip(available, scores), key=lambda item: float(item[1]), reverse=True)
            chosen = [name for name, _ in ranked[: self.n_qubits]]
            if len(chosen) == self.n_qubits:
                return chosen

        curated = [col for col in DEFAULT_QUANTUM_FEATURES if col in available]
        if len(curated) >= self.n_qubits:
            return curated[: self.n_qubits]

        # Fill remaining slots deterministically if caller passed a minimal feature subset
        remaining = [col for col in available if col not in curated]
        combined = (curated + remaining)[: self.n_qubits]
        if len(combined) < self.n_qubits:
            raise ValueError(
                f"Need at least {self.n_qubits} features for quantum encoding; found {len(combined)}."
            )
        return combined

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray | list[int] | None = None) -> "QuantumFeatureEncoder":
        """Fit feature selection and angle MinMaxScaler strictly on training data."""
        y_arr = np.asarray(y_train, dtype=int) if y_train is not None else None
        self.selected_features = self._select_features(X_train, y_arr)
        values = X_train[self.selected_features].to_numpy(dtype=float)
        self.scaler.fit(values)
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features into clipped rotation angles in angle_range."""
        if not self.is_fitted:
            raise RuntimeError("QuantumFeatureEncoder must be fitted before calling transform().")
        values = X[self.selected_features].to_numpy(dtype=float)
        scaled = self.scaler.transform(values)
        return np.clip(scaled, self.angle_range[0], self.angle_range[1])

    def fit_transform(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray | list[int] | None = None,
    ) -> np.ndarray:
        """Fit on X_train and return angle-encoded array."""
        self.fit(X_train, y_train)
        return self.transform(X_train)

    def metadata(self) -> dict[str, object]:
        return {
            "n_qubits": self.n_qubits,
            "selected_features": list(self.selected_features),
            "selection_method": self.selection_method,
            "angle_range": [round(self.angle_range[0], 6), round(self.angle_range[1], 6)],
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "QuantumFeatureEncoder":
        return joblib.load(path)
