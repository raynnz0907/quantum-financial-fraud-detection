"""Variational Quantum Classifier (VQC) implemented on the Qiskit Aer simulator."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA, SPSA
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass
class QuantumCircuitConfig:
    """Configuration for the Qiskit feature map, ansatz, optimizer, and Aer simulator."""

    n_qubits: int = 4
    feature_map_name: str = "ZZFeatureMap"
    feature_map_reps: int = 2
    ansatz_name: str = "RealAmplitudes"
    ansatz_reps: int = 2
    entanglement: str = "linear"
    optimizer_name: Literal["COBYLA", "SPSA"] = "COBYLA"
    maxiter: int = 60
    shots: int = 1024
    seed: int = 42


def select_stratified_quantum_subset(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_samples: int = 200,
    balance_classes: bool = False,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select a representative stratified training subset for tractable Aer simulation."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    n_total = len(y_arr)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))

    if n_total <= max_samples and not balance_classes:
        return (
            X_arr,
            y_arr,
            {
                "subsampled": False,
                "original_train_rows": n_total,
                "subset_rows": n_total,
                "subset_positive_count": n_pos,
                "subset_negative_count": n_neg,
            },
        )

    if n_pos < 2 or n_neg < 2:
        raise ValueError("Need at least 2 samples per class to build a stratified quantum subset.")

    if balance_classes:
        rng = np.random.default_rng(random_state)
        pos_idx = np.where(y_arr == 1)[0]
        neg_idx = np.where(y_arr == 0)[0]
        target_pos = min(n_pos, max(1, max_samples // 2))
        target_neg = min(n_neg, max_samples - target_pos)
        chosen_pos = rng.choice(pos_idx, size=target_pos, replace=False)
        chosen_neg = rng.choice(neg_idx, size=target_neg, replace=False)
        idx = np.concatenate([chosen_pos, chosen_neg])
        rng.shuffle(idx)
        strategy = "balanced_stratified"
    else:
        # Preserve proportional class ratio unless minority class would drop below 5 examples
        proportional_pos = int(round(max_samples * (n_pos / n_total)))
        if proportional_pos >= 5:
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=random_state)
            idx, _ = next(splitter.split(X_arr, y_arr))
            strategy = "proportional_stratified"
        else:
            rng = np.random.default_rng(random_state)
            pos_idx = np.where(y_arr == 1)[0]
            neg_idx = np.where(y_arr == 0)[0]
            target_pos = min(n_pos, max(5, max_samples // 5))
            target_neg = min(n_neg, max_samples - target_pos)
            chosen_pos = rng.choice(pos_idx, size=target_pos, replace=False)
            chosen_neg = rng.choice(neg_idx, size=target_neg, replace=False)
            idx = np.concatenate([chosen_pos, chosen_neg])
            rng.shuffle(idx)
            strategy = "minority_floor_stratified"

    X_sub = X_arr[idx]
    y_sub = y_arr[idx]
    return (
        X_sub,
        y_sub,
        {
            "subsampled": True,
            "sampling_strategy": strategy,
            "original_train_rows": n_total,
            "subset_rows": int(len(y_sub)),
            "subset_positive_count": int(np.sum(y_sub == 1)),
            "subset_negative_count": int(np.sum(y_sub == 0)),
        },
    )


class QuantumFraudVQC:
    """Variational Quantum Classifier executed locally on the Qiskit Aer simulator."""

    EXECUTION_BACKEND = "qiskit_aer_simulator"

    def __init__(self, config: QuantumCircuitConfig | None = None) -> None:
        self.config = config or QuantumCircuitConfig()
        self.feature_map: QuantumCircuit | None = None
        self.ansatz: QuantumCircuit | None = None
        self.vqc: VQC | None = None
        self.loss_history: list[float] = []
        self.training_time_sec: float = 0.0
        self.circuit_info: dict[str, Any] = {}
        self.is_fitted: bool = False

    def _build_circuits(self) -> tuple[QuantumCircuit, QuantumCircuit]:
        feature_map = zz_feature_map(
            feature_dimension=self.config.n_qubits,
            reps=self.config.feature_map_reps,
            entanglement=self.config.entanglement,
        )
        ansatz = real_amplitudes(
            num_qubits=self.config.n_qubits,
            reps=self.config.ansatz_reps,
            entanglement=self.config.entanglement,
        )
        return feature_map, ansatz

    def _build_optimizer(self, num_parameters: int) -> tuple[Any, int]:
        opt_name = self.config.optimizer_name.upper()
        if opt_name == "SPSA":
            return SPSA(maxiter=self.config.maxiter), self.config.maxiter
        # COBYLA requires MAXFUN >= num_vars + 2
        effective_maxiter = max(self.config.maxiter, num_parameters + 2)
        return COBYLA(maxiter=effective_maxiter), effective_maxiter

    def _build_vqc(self) -> VQC:
        feature_map, ansatz = self._build_circuits()
        self.feature_map = feature_map
        self.ansatz = ansatz

        backend = AerSimulator(seed_simulator=self.config.seed)
        pass_manager = generate_preset_pass_manager(backend=backend, optimization_level=1)
        sampler = SamplerV2(default_shots=self.config.shots, seed=self.config.seed)
        optimizer, effective_maxiter = self._build_optimizer(ansatz.num_parameters)

        # Inspect decomposed / transpiled circuit structure for explainability
        composed = feature_map.compose(ansatz)
        composed.measure_all()
        transpiled = pass_manager.run(composed)
        gate_counts = {str(k): int(v) for k, v in transpiled.count_ops().items()}

        self.circuit_info = {
            "execution_backend": self.EXECUTION_BACKEND,
            "physical_hardware_required": False,
            "simulator_device": "Qiskit AerSimulator + SamplerV2",
            "n_qubits": self.config.n_qubits,
            "feature_map": {
                "name": self.config.feature_map_name,
                "reps": self.config.feature_map_reps,
                "entanglement": self.config.entanglement,
                "num_parameters": int(feature_map.num_parameters),
                "decomposed_depth": int(feature_map.decompose().depth()),
            },
            "ansatz": {
                "name": self.config.ansatz_name,
                "reps": self.config.ansatz_reps,
                "entanglement": self.config.entanglement,
                "num_parameters": int(ansatz.num_parameters),
                "decomposed_depth": int(ansatz.decompose().depth()),
            },
            "transpiled_circuit_depth": int(transpiled.depth()),
            "transpiled_gate_counts": gate_counts,
            "optimizer": self.config.optimizer_name,
            "effective_maxiter": int(effective_maxiter),
            "shots": int(self.config.shots),
            "seed": int(self.config.seed),
        }

        self.loss_history = []

        def _on_iteration(_weights: np.ndarray, obj_val: float) -> None:
            self.loss_history.append(round(float(obj_val), 6))

        return VQC(
            feature_map=feature_map,
            ansatz=ansatz,
            loss="cross_entropy",
            optimizer=optimizer,
            callback=_on_iteration,
            sampler=sampler,
            pass_manager=pass_manager,
        )

    def fit(self, X_angles: np.ndarray, y: np.ndarray) -> "QuantumFraudVQC":
        """Train the VQC on angle-encoded features using the Qiskit Aer simulator."""
        X_arr = np.asarray(X_angles, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.config.n_qubits:
            raise ValueError(
                f"Expected input shape (N, {self.config.n_qubits}), got {X_arr.shape}."
            )
        if len(np.unique(y_arr)) < 2:
            raise ValueError("VQC training requires samples from both normal (0) and suspicious (1) classes.")

        self.vqc = self._build_vqc()
        t0 = time.perf_counter()
        self.vqc.fit(X_arr, y_arr)
        self.training_time_sec = round(time.perf_counter() - t0, 4)
        self.circuit_info["optimizer_evaluations"] = len(self.loss_history)
        if self.loss_history:
            self.circuit_info["initial_loss"] = self.loss_history[0]
            self.circuit_info["final_loss"] = self.loss_history[-1]
        self.is_fitted = True
        return self

    def predict_proba(self, X_angles: np.ndarray) -> np.ndarray:
        """Predict class probabilities [P(normal), P(suspicious)] via circuit sampling."""
        if not self.is_fitted or self.vqc is None:
            raise RuntimeError("QuantumFraudVQC must be fitted before calling predict_proba().")
        X_arr = np.asarray(X_angles, dtype=float)
        probs = np.asarray(self.vqc.predict_proba(X_arr), dtype=float)
        # Ensure clean 2-column probability distribution
        if probs.ndim == 1:
            probs = np.column_stack([1.0 - probs, probs])
        return np.clip(probs, 0.0, 1.0)

    def predict(self, X_angles: np.ndarray, *, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels (0=normal, 1=suspicious) from quantum probabilities."""
        probs = self.predict_proba(X_angles)[:, 1]
        return (probs >= threshold).astype(int)

    def save(self, directory: str | Path, prefix: str = "vqc_quantum") -> dict[str, str]:
        """Persist trained VQC model and metadata separately for clean reload."""
        if not self.is_fitted or self.vqc is None:
            raise RuntimeError("Cannot save an unfitted QuantumFraudVQC instance.")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        vqc_path = out_dir / f"{prefix}.model"
        meta_path = out_dir / f"{prefix}_meta.joblib"
        self.vqc.save(str(vqc_path))
        joblib.dump(
            {
                "config": asdict(self.config),
                "loss_history": self.loss_history,
                "training_time_sec": self.training_time_sec,
                "circuit_info": self.circuit_info,
            },
            meta_path,
        )
        return {"vqc_artifact": vqc_path.name, "meta_artifact": meta_path.name}

    @classmethod
    def load(cls, directory: str | Path, prefix: str = "vqc_quantum") -> "QuantumFraudVQC":
        """Load persisted QuantumFraudVQC without retraining."""
        base = Path(directory)
        vqc_path = base / f"{prefix}.model"
        meta_path = base / f"{prefix}_meta.joblib"
        if not vqc_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Saved VQC artifacts not found in {base}.")

        meta = joblib.load(meta_path)
        config = QuantumCircuitConfig(**meta["config"])
        instance = cls(config=config)
        instance.vqc = VQC.load(str(vqc_path))
        instance.loss_history = list(meta.get("loss_history", []))
        instance.training_time_sec = float(meta.get("training_time_sec", 0.0))
        instance.circuit_info = dict(meta.get("circuit_info", {}))
        instance.is_fitted = True
        return instance
