"""Pydantic schemas for machine learning training, performance, and comparison."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class TrainModelsRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    tune_hyperparameters: bool = True
    anomaly_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    include_quantum: bool = False
    quantum_qubits: int | None = Field(default=None, ge=2, le=6)
    quantum_subset_size: int | None = Field(default=None, ge=20, le=1000)
    quantum_maxiter: int = Field(default=60, ge=10, le=300)


class TrainQuantumRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    n_qubits: int | None = Field(default=None, ge=2, le=6)
    subset_size: int | None = Field(default=None, ge=20, le=1000)
    maxiter: int = Field(default=60, ge=10, le=300)
    shots: int = Field(default=1024, ge=64, le=8192)
    optimizer_name: Literal["COBYLA", "SPSA"] = "COBYLA"
    selection_method: Literal["curated", "mutual_info"] = "curated"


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


class QuantumTrainingResponse(BaseModel):
    trained_at: str
    execution_backend: str
    physical_hardware_required: bool
    train_rows: int
    quantum_subset_rows: int
    test_rows: int
    subset_fraud_count: int
    test_fraud_count: int
    n_qubits: int
    selected_features: list[str]
    predictions_persisted: int
    circuit_info: dict[str, Any] = Field(default_factory=dict)
    loss_history: list[float] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    comparison: dict[str, Any] | None = None
    models: list[ModelEvaluationSchema]


class ModelPerformanceResponse(BaseModel):
    trained: bool
    trained_at: str | None = None
    models: list[ModelEvaluationSchema] = Field(default_factory=list)
    quantum_status: str = "pending_milestone_3"
    quantum_details: dict[str, Any] | None = None
    comparison_summary: dict[str, Any] | None = None
