"""Machine learning training, performance, and comparison API routes."""

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.security import verify_api_key
from backend.app.database.session import get_db
from backend.app.schemas.ml import (
    ModelPerformanceResponse,
    QuantumTrainingResponse,
    TrainModelsRequest,
    TrainQuantumRequest,
    TrainingSuiteResponse,
)
from backend.app.services.ml_service import (
    get_saved_model_performance,
    train_classical_models_from_db,
    train_quantum_model_from_db,
)

router = APIRouter(prefix="/models", tags=["Machine Learning"])


@router.get("/performance", response_model=ModelPerformanceResponse)
def get_model_performance() -> ModelPerformanceResponse:
    """Return real evaluation metrics from saved classical (and quantum when available) models."""
    return ModelPerformanceResponse(**get_saved_model_performance())


@router.get("/comparison", response_model=ModelPerformanceResponse)
def get_model_comparison() -> ModelPerformanceResponse:
    """Return side-by-side comparison metrics across all trained models."""
    return ModelPerformanceResponse(**get_saved_model_performance())


@router.post(
    "/train",
    response_model=TrainingSuiteResponse,
    dependencies=[Depends(verify_api_key)],
)
def train_models(
    payload: TrainModelsRequest = Body(default_factory=TrainModelsRequest),
    db: Session = Depends(get_db),
) -> TrainingSuiteResponse:
    """Train Random Forest, XGBoost, Logistic Regression, and Isolation Forest on stored data."""
    try:
        report = train_classical_models_from_db(
            db,
            test_size=payload.test_size,
            tune_hyperparameters=payload.tune_hyperparameters,
            anomaly_threshold=payload.anomaly_threshold,
            include_quantum=payload.include_quantum,
            quantum_qubits=payload.quantum_qubits,
            quantum_subset_size=payload.quantum_subset_size,
            quantum_maxiter=payload.quantum_maxiter,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return TrainingSuiteResponse(**report)


@router.post(
    "/train-quantum",
    response_model=QuantumTrainingResponse,
    dependencies=[Depends(verify_api_key)],
)
def train_quantum_model(
    payload: TrainQuantumRequest = Body(default_factory=TrainQuantumRequest),
    db: Session = Depends(get_db),
) -> QuantumTrainingResponse:
    """Train the Qiskit Aer Variational Quantum Classifier (VQC) on stored transactions."""
    try:
        report = train_quantum_model_from_db(
            db,
            test_size=payload.test_size,
            n_qubits=payload.n_qubits,
            subset_size=payload.subset_size,
            maxiter=payload.maxiter,
            shots=payload.shots,
            optimizer_name=payload.optimizer_name,
            selection_method=payload.selection_method,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return QuantumTrainingResponse(**report)
