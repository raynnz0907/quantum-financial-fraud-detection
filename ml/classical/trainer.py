"""Classical ML training, imbalance handling, cross-validation, tuning, and persistence."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from xgboost import XGBClassifier

from ml.anomaly_detection.isolation_forest import BehaviouralAnomalyDetector
from ml.evaluation.metrics import evaluate_binary_classifier
from ml.preprocessing.pipeline import TransactionPreprocessor, stratified_transaction_split


def _compute_scale_pos_weight(y: np.ndarray) -> float:
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    return float(n_neg / max(n_pos, 1))


def _run_stratified_cv(estimator: Any, X: np.ndarray, y: np.ndarray, random_state: int = 42) -> dict[str, float]:
    min_class = int(pd.Series(y).value_counts().min())
    n_splits = min(5, min_class)
    if n_splits < 2:
        return {}

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring={
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
        },
        n_jobs=1,
    )
    return {
        "n_splits": int(n_splits),
        "cv_recall_mean": round(float(np.mean(scores["test_recall"])), 4),
        "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "cv_pr_auc_mean": round(float(np.mean(scores["test_pr_auc"])), 4),
    }


def _tune_if_supported(
    estimator: Any,
    param_grid: dict[str, list[Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    tune: bool,
    random_state: int = 42,
) -> tuple[Any, dict[str, Any]]:
    min_class = int(pd.Series(y_train).value_counts().min())
    n_splits = min(3, min_class)
    if not tune or n_splits < 2:
        return estimator, {}

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, dict(search.best_params_)


def train_classical_and_anomaly_suite(
    df: pd.DataFrame,
    *,
    models_dir: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
    tune_hyperparameters: bool = True,
    anomaly_threshold: float = 0.65,
) -> dict[str, Any]:
    """Train preprocessing, Random Forest, XGBoost, Logistic Regression, and Isolation Forest.

    Ensures zero data leakage by splitting before fitting preprocessing transformations.
    """
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, y_train_s, y_test_s = stratified_transaction_split(
        df, test_size=test_size, random_state=random_state
    )
    y_train = y_train_s.to_numpy(dtype=int)
    y_test = y_test_s.to_numpy(dtype=int)

    # Fit preprocessor strictly on training split
    preprocessor = TransactionPreprocessor()
    X_train_scaled_df, X_train_unscaled_df = preprocessor.fit_transform(train_df)
    X_test_scaled_df, X_test_unscaled_df = preprocessor.transform(test_df)

    X_train_scaled = X_train_scaled_df.to_numpy(dtype=float)
    X_test_scaled = X_test_scaled_df.to_numpy(dtype=float)
    X_train_raw = X_train_unscaled_df.to_numpy(dtype=float)
    X_test_raw = X_test_unscaled_df.to_numpy(dtype=float)

    scale_pos_weight = _compute_scale_pos_weight(y_train)

    lr_base = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    lr_param_key = "alpha" if "alpha" in lr_base.get_params() else "C"

    model_specs: list[dict[str, Any]] = [
        {
            "name": "random_forest",
            "X_train": X_train_raw,
            "X_test": X_test_raw,
            "estimator": RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
            "param_grid": {
                "n_estimators": [150, 250],
                "max_depth": [6, 12, None],
                "min_samples_leaf": [1, 2],
            },
        },
        {
            "name": "xgboost",
            "X_train": X_train_raw,
            "X_test": X_test_raw,
            "estimator": XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            ),
            "param_grid": {
                "n_estimators": [100, 180],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
            },
        },
        {
            "name": "logistic_regression",
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "estimator": lr_base,
            "param_grid": {
                lr_param_key: [0.1, 1.0, 10.0],
            },
        },
    ]

    trained_models: dict[str, Any] = {}
    metrics_list: list[dict[str, Any]] = []

    for spec in model_specs:
        name = spec["name"]
        X_tr = spec["X_train"]
        X_te = spec["X_test"]
        base_est = spec["estimator"]

        t0 = time.perf_counter()
        best_est, best_params = _tune_if_supported(
            base_est,
            spec["param_grid"],
            X_tr,
            y_train,
            tune=tune_hyperparameters,
            random_state=random_state,
        )
        if not best_params:
            best_est.fit(X_tr, y_train)
        train_elapsed = time.perf_counter() - t0

        cv_metrics = _run_stratified_cv(best_est, X_tr, y_train, random_state=random_state)

        t1 = time.perf_counter()
        y_prob = best_est.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        pred_elapsed = time.perf_counter() - t1

        model_path = out_dir / f"{name}.joblib"
        joblib.dump(best_est, model_path)
        trained_models[name] = best_est

        metrics = evaluate_binary_classifier(
            model_name=name,
            model_type="classical",
            y_true=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
            training_time_sec=train_elapsed,
            prediction_time_sec=pred_elapsed,
            cv_metrics=cv_metrics,
            extra_metadata={
                "best_params": best_params,
                "uses_scaled_features": name == "logistic_regression",
                "imbalance_strategy": (
                    f"scale_pos_weight={round(scale_pos_weight, 2)}"
                    if name == "xgboost"
                    else "class_weight=balanced"
                ),
                "artifact_path": model_path.name,
            },
        )
        metrics_list.append(metrics)

    # Train unsupervised Isolation Forest on training behavioural features ONLY (no labels)
    anomaly_detector = BehaviouralAnomalyDetector(threshold=anomaly_threshold, random_state=random_state)
    anomaly_detector.fit(train_df)
    t_anom = time.perf_counter()
    test_anomaly_results = anomaly_detector.score_transactions(test_df, threshold=anomaly_threshold)
    anom_pred_elapsed = time.perf_counter() - t_anom
    anom_probs = np.array([r.anomaly_score for r in test_anomaly_results], dtype=float)
    anom_preds = np.array([1 if r.is_anomaly else 0 for r in test_anomaly_results], dtype=int)

    anom_path = anomaly_detector.save(out_dir / "isolation_forest.joblib")
    anom_eval = evaluate_binary_classifier(
        model_name="isolation_forest",
        model_type="anomaly",
        y_true=y_test,
        y_pred=anom_preds,
        y_prob=anom_probs,
        training_time_sec=anomaly_detector.training_time_sec,
        prediction_time_sec=anom_pred_elapsed,
        extra_metadata={
            "unsupervised_independent_of_labels": True,
            "threshold": anomaly_threshold,
            "artifact_path": anom_path.name,
        },
    )
    metrics_list.append(anom_eval)

    # Save preprocessor artifact
    preprocessor_path = preprocessor.save(out_dir / "preprocessor.joblib")

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_fraud_count": int(np.sum(y_train == 1)),
        "test_fraud_count": int(np.sum(y_test == 1)),
        "feature_count": len(preprocessor.feature_names),
        "feature_names": preprocessor.feature_names,
        "preprocessor_artifact": preprocessor_path.name,
        "models": metrics_list,
    }
    (out_dir / "classical_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_saved_classical_suite(models_dir: str | Path) -> dict[str, Any]:
    """Load persisted preprocessor, classical models, anomaly detector, and metrics report."""
    base = Path(models_dir)
    metrics_path = base / "classical_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError("No trained classical models found. Run training first.")

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    preprocessor = TransactionPreprocessor.load(base / "preprocessor.joblib")
    anomaly_detector = BehaviouralAnomalyDetector.load(base / "isolation_forest.joblib")

    models: dict[str, Any] = {}
    for model_name in ("random_forest", "xgboost", "logistic_regression"):
        artifact = base / f"{model_name}.joblib"
        if artifact.exists():
            models[model_name] = joblib.load(artifact)

    return {
        "preprocessor": preprocessor,
        "anomaly_detector": anomaly_detector,
        "models": models,
        "report": report,
    }


def explain_tree_prediction_shap(
    model: Any,
    X_row: pd.DataFrame,
    *,
    top_k: int = 5,
) -> list[dict[str, float | str]]:
    """Compute top SHAP feature attributions for a single row on RandomForest or XGBoost."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_row)

    # Handle binary classification output shapes across SHAP / sklearn / xgboost versions
    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            # shape: (n_samples, n_features, n_classes)
            vals = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        else:
            vals = arr

    row_vals = vals[0]
    feature_names = list(X_row.columns)
    contributions = [
        {
            "feature": feature_names[i],
            "shap_value": round(float(row_vals[i]), 5),
            "feature_value": round(float(X_row.iloc[0, i]), 5),
        }
        for i in range(len(feature_names))
    ]
    contributions.sort(key=lambda item: abs(float(item["shap_value"])), reverse=True)
    return contributions[:top_k]
