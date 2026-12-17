"""Pydantic schemas for machine learning training, performance, and comparison."""

from typing import Any

from pydantic import BaseModel, Field


class TrainModelsRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    tune_hyperparameters: bool = True
    anomaly_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ConfusionMatrixSchema(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class ModelEvaluationSchema(BaseModel):
    model_name: str
    model_type: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None = None
    pr_auc: float | None = None
    confusion_matrix: ConfusionMatrixSchema
    support_positive: int
    support_negative: int
    training_time_sec: float
    prediction_time_sec: float
    cv_metrics: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrainingSuiteResponse(BaseModel):
    trained_at: str
    train_rows: int
    test_rows: int
    train_fraud_count: int
    test_fraud_count: int
    feature_count: int
    feature_names: list[str]
    predictions_persisted: int
    models: list[ModelEvaluationSchema]


class ModelPerformanceResponse(BaseModel):
    trained: bool
    trained_at: str | None = None
    models: list[ModelEvaluationSchema] = Field(default_factory=list)
    quantum_status: str = "pending_milestone_3"
