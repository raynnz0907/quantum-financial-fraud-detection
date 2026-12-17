"""Quantum machine learning circuits, feature encoding, and VQC training on Qiskit Aer."""

from ml.quantum.encoding import DEFAULT_QUANTUM_FEATURES, QuantumFeatureEncoder
from ml.quantum.trainer import (
    QUANTUM_SIMULATION_LIMITATIONS,
    compare_classical_and_quantum_models,
    load_saved_quantum_suite,
    score_transactions_with_quantum,
    train_quantum_vqc_pipeline,
)
from ml.quantum.vqc_model import (
    QuantumCircuitConfig,
    QuantumFraudVQC,
    select_stratified_quantum_subset,
)

__all__ = [
    "DEFAULT_QUANTUM_FEATURES",
    "QUANTUM_SIMULATION_LIMITATIONS",
    "QuantumCircuitConfig",
    "QuantumFeatureEncoder",
    "QuantumFraudVQC",
    "compare_classical_and_quantum_models",
    "load_saved_quantum_suite",
    "score_transactions_with_quantum",
    "select_stratified_quantum_subset",
    "train_quantum_vqc_pipeline",
]
