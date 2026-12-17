"""Leakage-free scikit-learn preprocessing pipeline and stratified splitting utilities."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.preprocessing.features import NUMERIC_FEATURE_COLUMNS, engineer_transaction_features


def stratified_transaction_split(
    df: pd.DataFrame,
    *,
    label_col: str = "is_fraud_label",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split labeled transaction dataframe into stratified train and test partitions."""
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' is missing.")

    labeled = df.loc[df[label_col].notna()].copy()
    if labeled.empty:
        raise ValueError("No labeled transactions available for supervised training.")

    y = labeled[label_col].astype(int)
    class_counts = y.value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < 2:
        raise ValueError(
            f"Both fraud and non-fraud classes need at least 2 samples for stratified split; got {class_counts.to_dict()}."
        )

    train_df, test_df, y_train, y_test = train_test_split(
        labeled,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return (
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


class TransactionPreprocessor:
    """Fits numerical imputation/scaling and categorical encoding strictly on training data."""

    def __init__(self) -> None:
        self.numeric_columns: list[str] = list(NUMERIC_FEATURE_COLUMNS)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoded_type_columns: list[str] = []
        self.feature_names: list[str] = []
        self.is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "TransactionPreprocessor":
        """Fit imputer, scaler, and categorical encoder using training data only."""
        engineered = engineer_transaction_features(train_df)
        num_raw = engineered[self.numeric_columns].to_numpy(dtype=float)
        num_imputed = self.imputer.fit_transform(num_raw)
        self.scaler.fit(num_imputed)

        tx_types = engineered[["transaction_type"]].astype(str)
        self.encoder.fit(tx_types)
        categories = self.encoder.categories_[0]
        self.encoded_type_columns = [f"tx_type_{cat}" for cat in categories]
        self.feature_names = self.numeric_columns + self.encoded_type_columns
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transform a dataframe into (X_scaled_df, X_unscaled_df) using fitted transformers."""
        if not self.is_fitted:
            raise RuntimeError("TransactionPreprocessor must be fitted before calling transform().")

        engineered = engineer_transaction_features(df)
        num_raw = engineered[self.numeric_columns].to_numpy(dtype=float)
        num_imputed = self.imputer.transform(num_raw)
        num_scaled = self.scaler.transform(num_imputed)

        encoded_types = self.encoder.transform(engineered[["transaction_type"]].astype(str))

        X_scaled = np.hstack([num_scaled, encoded_types])
        X_unscaled = np.hstack([num_imputed, encoded_types])

        return (
            pd.DataFrame(X_scaled, columns=self.feature_names),
            pd.DataFrame(X_unscaled, columns=self.feature_names),
        )

    def fit_transform(self, train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit on train_df and return (X_scaled_df, X_unscaled_df)."""
        self.fit(train_df)
        return self.transform(train_df)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "TransactionPreprocessor":
        return joblib.load(path)
