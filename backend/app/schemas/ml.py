"""Pydantic schemas for machine learning training, performance, quantum details, and comparison."""

from typing import Any

from pydantic import BaseModel, Field


class TrainModelsRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    tune_hyperparameters: bool = True
    anomaly_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    include_classical: bool = True
    include_quantum: bool = True
    quantum_qubits: int = Field(default=8, ge=4, le=12)
    quantum_subset_size: int = Field(default=400, ge=20, le=1000)
    quantum_eval_subset_size: int = Field(default=300, ge=20, le=1000)
    quantum_simulation_mode: str = Field(default="shot_based")
    quantum_shots: int = Field(default=1024, ge=64, le=2048)
    quantum_maxiter: int = Field(default=80, ge=10, le=250)
    quantum_entanglement: str = Field(default="linear")
    quantum_rotation_gates: str = Field(default="ry")
    quantum_ansatz_reps: int = Field(default=2, ge=1, le=4)
    quantum_optimizer: str = Field(default="COBYLA")
    quantum_learning_rate: float | None = Field(default=0.25, gt=0.0, le=2.0)


class TrainQuantumRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    num_qubits: int = Field(default=8, ge=4, le=12)
    feature_map_reps: int = Field(default=1, ge=1, le=3)
    ansatz_reps: int = Field(default=2, ge=1, le=4)
    ansatz_type: str = Field(default="RealAmplitudes")
    rotation_gates: str = Field(default="ry")
    entanglement: str = Field(default="linear")
    simulation_mode: str = Field(default="shot_based")
    shots: int = Field(default=1024, ge=64, le=2048)
    optimizer_name: str = Field(default="COBYLA")
    learning_rate: float | None = Field(default=0.25, gt=0.0, le=2.0)
    maxiter: int = Field(default=80, ge=10, le=250)
    train_subset_size: int = Field(default=400, ge=20, le=1000)
    eval_subset_size: int = Field(default=300, ge=20, le=1000)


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
    quantum_predictions_persisted: int = 0
    models: list[ModelEvaluationSchema]
    quantum_details: dict[str, Any] | None = None


class ModelPerformanceResponse(BaseModel):
    trained: bool
    trained_at: str | None = None
    models: list[ModelEvaluationSchema] = Field(default_factory=list)
    quantum_status: str = "not_trained"
    comparison_summary: dict[str, Any] = Field(default_factory=dict)
    quantum_details: dict[str, Any] | None = None


class QuantumCircuitDetailsResponse(BaseModel):
    trained: bool
    trained_at: str | None = None
    is_hardware: bool = False
    execution_backend: str = "qiskit_aer_simulator"
    architecture: dict[str, Any] = Field(default_factory=dict)
    loss_history: list[float] = Field(default_factory=list)
    train_subset_info: dict[str, Any] = Field(default_factory=dict)
    eval_subset_info: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    metrics: ModelEvaluationSchema | None = None
