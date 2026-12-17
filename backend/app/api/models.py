"""Machine learning training, performance, quantum circuit, and comparison API routes."""

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.security import verify_api_key
from backend.app.database.session import get_db
from backend.app.schemas.ml import (
    ModelPerformanceResponse,
    QuantumCircuitDetailsResponse,
    TrainModelsRequest,
    TrainQuantumRequest,
    TrainingSuiteResponse,
)
from backend.app.services.ml_service import (
    get_quantum_circuit_details,
    get_saved_model_performance,
    train_models_from_db,
)

router = APIRouter(prefix="/models", tags=["Machine Learning"])


@router.get("/performance", response_model=ModelPerformanceResponse)
def get_model_performance() -> ModelPerformanceResponse:
    """Return real evaluation metrics from saved classical and quantum models."""
    return ModelPerformanceResponse(**get_saved_model_performance())


@router.get("/comparison", response_model=ModelPerformanceResponse)
def get_model_comparison() -> ModelPerformanceResponse:
    """Return side-by-side comparison metrics across classical baselines and Quantum VQC."""
    return ModelPerformanceResponse(**get_saved_model_performance())


@router.get("/quantum-circuit", response_model=QuantumCircuitDetailsResponse)
def get_quantum_circuit() -> QuantumCircuitDetailsResponse:
    """Return Quantum VQC circuit diagram, qubit encoding, loss curve, and simulator limitations."""
    return QuantumCircuitDetailsResponse(**get_quantum_circuit_details())


@router.post(
    "/train",
    response_model=TrainingSuiteResponse,
    dependencies=[Depends(verify_api_key)],
)
def train_models(
    payload: TrainModelsRequest = Body(default_factory=TrainModelsRequest),
    db: Session = Depends(get_db),
) -> TrainingSuiteResponse:
    """Train Classical ML, Isolation Forest, and (optionally) Quantum VQC on stored transactions."""
    try:
        report = train_models_from_db(
            db,
            test_size=payload.test_size,
            tune_hyperparameters=payload.tune_hyperparameters,
            anomaly_threshold=payload.anomaly_threshold,
            include_classical=payload.include_classical,
            include_quantum=payload.include_quantum,
            quantum_qubits=payload.quantum_qubits,
            quantum_subset_size=payload.quantum_subset_size,
            quantum_eval_subset_size=payload.quantum_eval_subset_size,
            quantum_simulation_mode=payload.quantum_simulation_mode,
            quantum_shots=payload.quantum_shots,
            quantum_maxiter=payload.quantum_maxiter,
            quantum_entanglement=payload.quantum_entanglement,
            quantum_ansatz_reps=payload.quantum_ansatz_reps,
            quantum_rotation_gates=payload.quantum_rotation_gates,
            quantum_optimizer=payload.quantum_optimizer,
            quantum_learning_rate=payload.quantum_learning_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return TrainingSuiteResponse(**report)


@router.post(
    "/train-quantum",
    response_model=TrainingSuiteResponse,
    dependencies=[Depends(verify_api_key)],
)
def train_quantum_model_only(
    payload: TrainQuantumRequest = Body(default_factory=TrainQuantumRequest),
    db: Session = Depends(get_db),
) -> TrainingSuiteResponse:
    """Train only the Qiskit Aer Variational Quantum Classifier (VQC) on stored transactions."""
    try:
        report = train_models_from_db(
            db,
            test_size=payload.test_size,
            include_classical=False,
            include_quantum=True,
            quantum_qubits=payload.num_qubits,
            quantum_subset_size=payload.train_subset_size,
            quantum_eval_subset_size=payload.eval_subset_size,
            quantum_simulation_mode=payload.simulation_mode,
            quantum_shots=payload.shots,
            quantum_maxiter=payload.maxiter,
            quantum_entanglement=payload.entanglement,
            quantum_ansatz_reps=payload.ansatz_reps,
            quantum_ansatz_type=payload.ansatz_type,
            quantum_rotation_gates=payload.rotation_gates,
            quantum_optimizer=payload.optimizer_name,
            quantum_learning_rate=payload.learning_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return TrainingSuiteResponse(**report)
