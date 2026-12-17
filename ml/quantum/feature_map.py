"""Quantum feature selection, mutual-information ranking, and ZZFeatureMap circuits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2, real_amplitudes, zz_feature_map
from sklearn.feature_selection import mutual_info_classif

ORDERED_QUANTUM_FEATURE_CANDIDATES: list[str] = [
    "orig_balance_ratio",
    "orig_balance_drain_ratio",
    "is_transfer_or_cashout",
    "log_amount",
    "dest_balance_delta",
    "tx_velocity",
    "amount_deviation_from_history",
    "unique_receivers",
    "unique_senders",
    "tx_frequency",
    "account_tx_volume",
    "time_diff_prev_tx",
    "hour_of_day",
]

# Monotonic quantile scaling makes raw `amount` and `log_amount` identical; prefer `log_amount`.
REDUNDANT_WITH_LOG_AMOUNT = {"amount"}


def select_quantum_features(
    X_unscaled_df: pd.DataFrame,
    *,
    y_train: np.ndarray | None = None,
    num_qubits: int = 6,
    random_state: int = 42,
) -> tuple[list[str], dict[str, float]]:
    """Select `num_qubits` high-signal, non-collinear features for quantum angle encoding.

    When `y_train` is provided (from training split only), ranks non-constant features
    by mutual information and filters highly correlated pairs (|r| > 0.92).
    """
    if not 2 <= num_qubits <= 8:
        raise ValueError("num_qubits must be between 2 and 8 for tractable local quantum simulation.")

    numeric_cols = [
        str(col)
        for col in X_unscaled_df.columns
        if pd.api.types.is_numeric_dtype(X_unscaled_df[col])
    ]
    non_constant_cols = [
        col
        for col in numeric_cols
        if col not in REDUNDANT_WITH_LOG_AMOUNT and float(X_unscaled_df[col].nunique(dropna=True)) > 1
    ]
    if len(non_constant_cols) < num_qubits:
        non_constant_cols = [
            col
            for col in numeric_cols
            if float(X_unscaled_df[col].nunique(dropna=True)) > 1
        ]

    scores: dict[str, float] = {}
    if y_train is not None and len(non_constant_cols) >= num_qubits and len(np.unique(y_train)) >= 2:
        X_cand = X_unscaled_df[non_constant_cols].to_numpy(dtype=float)
        mi_vals = mutual_info_classif(X_cand, np.asarray(y_train, dtype=int), random_state=random_state)
        scores = {col: round(float(score), 5) for col, score in zip(non_constant_cols, mi_vals)}
        ranked = [col for col, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)]
    else:
        ranked = [col for col in ORDERED_QUANTUM_FEATURE_CANDIDATES if col in non_constant_cols]
        for col in non_constant_cols:
            if col not in ranked:
                ranked.append(col)

    # Greedily pick top ranked features while avoiding near-duplicate collinear qubits
    selected: list[str] = []
    for col in ranked:
        if not selected:
            selected.append(col)
        else:
            col_vals = X_unscaled_df[col].to_numpy(dtype=float)
            is_redundant = False
            for prev_col in selected:
                prev_vals = X_unscaled_df[prev_col].to_numpy(dtype=float)
                if np.std(col_vals) > 0 and np.std(prev_vals) > 0:
                    corr = abs(float(np.corrcoef(col_vals, prev_vals)[0, 1]))
                    if corr > 0.92:
                        is_redundant = True
                        break
            if not is_redundant:
                selected.append(col)
        if len(selected) == num_qubits:
            break

    # Fill remaining slots if collinearity filtering left fewer than num_qubits
    if len(selected) < num_qubits:
        for col in ranked + numeric_cols:
            if col not in selected:
                selected.append(col)
            if len(selected) == num_qubits:
                break

    if len(selected) < num_qubits:
        raise ValueError(
            f"Need at least {num_qubits} features for quantum encoding, found {len(selected)}."
        )

    selected_scores = {col: scores.get(col, 0.0) for col in selected}
    return selected, selected_scores


def build_quantum_circuits(
    *,
    num_qubits: int = 6,
    feature_map_reps: int = 1,
    ansatz_reps: int = 3,
    entanglement: str = "linear",
    ansatz_type: str = "RealAmplitudes",
) -> tuple[QuantumCircuit, QuantumCircuit]:
    """Build ZZFeatureMap encoding circuit and parameterized variational ansatz."""
    feature_map = zz_feature_map(
        feature_dimension=num_qubits,
        reps=feature_map_reps,
        entanglement=entanglement,
    )
    if ansatz_type.lower() == "efficientsu2":
        ansatz = efficient_su2(
            num_qubits=num_qubits,
            reps=ansatz_reps,
            entanglement=entanglement,
        )
    else:
        ansatz = real_amplitudes(
            num_qubits=num_qubits,
            reps=ansatz_reps,
            entanglement=entanglement,
        )
    return feature_map, ansatz


def describe_quantum_architecture(
    *,
    feature_map: QuantumCircuit,
    ansatz: QuantumCircuit,
    ansatz_name: str,
    selected_features: list[str],
    feature_scores: dict[str, float],
    scaling_method: str,
    decision_threshold: float,
    entanglement: str,
    shots: int,
    optimizer_name: str,
    maxiter: int,
) -> dict[str, Any]:
    """Return structured, inspectable metadata describing the simulated quantum circuit."""
    fm_decomposed = feature_map.decompose()
    ans_decomposed = ansatz.decompose()

    fm_ops = {str(k): int(v) for k, v in fm_decomposed.count_ops().items()}
    ans_ops = {str(k): int(v) for k, v in ans_decomposed.count_ops().items()}

    return {
        "is_hardware": False,
        "execution_backend": "qiskit_aer.AerSimulator (Classical Quantum Simulator)",
        "disclaimer": (
            "Executed on a classical Qiskit Aer quantum circuit simulator, not physical quantum hardware."
        ),
        "num_qubits": int(feature_map.num_qubits),
        "selected_features": list(selected_features),
        "feature_selection_mi_scores": feature_scores,
        "angle_scaling_method": scaling_method,
        "angle_scaling_range": [0.0, round(float(np.pi), 6)],
        "calibrated_decision_threshold": round(float(decision_threshold), 4),
        "feature_map": {
            "name": "ZZFeatureMap",
            "reps": int(getattr(feature_map, "reps", 1) or 1),
            "entanglement": entanglement,
            "num_parameters": int(feature_map.num_parameters),
            "depth": int(fm_decomposed.depth()),
            "gate_counts": fm_ops,
            "diagram": str(fm_decomposed.draw(output="text")),
        },
        "ansatz": {
            "name": ansatz_name,
            "reps": int(getattr(ansatz, "reps", 3) or 3),
            "entanglement": entanglement,
            "trainable_parameters": int(ansatz.num_parameters),
            "depth": int(ans_decomposed.depth()),
            "gate_counts": ans_ops,
            "diagram": str(ans_decomposed.draw(output="text")),
        },
        "shots": int(shots),
        "optimizer": optimizer_name,
        "maxiter": int(maxiter),
    }
