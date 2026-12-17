"""Variational Quantum Classifier supporting both Statevector and Shot-based Qiskit Aer simulation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_machine_learning.algorithms import NeuralNetworkClassifier, VQC
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.optimizers import COBYLA, NFT, POWELL, SPSA
from sklearn.metrics import f1_score
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer

from ml.quantum.feature_map import (
    SUPPORTED_ROTATION_GATES,
    build_quantum_circuits,
    describe_quantum_architecture,
    select_quantum_features,
)


def select_stratified_quantum_subset(
    X_df: pd.DataFrame,
    y: np.ndarray,
    *,
    max_samples: int,
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Select a representative stratified subset keeping fraud examples for tractable simulation."""
    n_total = len(X_df)
    if n_total <= max_samples:
        return (
            X_df.reset_index(drop=True),
            np.asarray(y, dtype=int),
            {
                "subset_applied": False,
                "original_rows": int(n_total),
                "subset_rows": int(n_total),
                "fraud_rows": int(np.sum(y == 1)),
                "normal_rows": int(np.sum(y == 0)),
            },
        )

    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y, dtype=int)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    max_pos = min(len(pos_idx), max(2, int(max_samples * 0.45)))
    chosen_pos = rng.choice(pos_idx, size=max_pos, replace=False) if len(pos_idx) > max_pos else pos_idx

    remaining_neg = max(2, max_samples - len(chosen_pos))
    chosen_neg = rng.choice(neg_idx, size=remaining_neg, replace=False) if len(neg_idx) > remaining_neg else neg_idx

    chosen = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(chosen)

    X_sub = X_df.iloc[chosen].reset_index(drop=True)
    y_sub = y_arr[chosen]
    return (
        X_sub,
        y_sub,
        {
            "subset_applied": True,
            "original_rows": int(n_total),
            "subset_rows": int(len(X_sub)),
            "fraud_rows": int(np.sum(y_sub == 1)),
            "normal_rows": int(np.sum(y_sub == 0)),
        },
    )


def _build_optimizer(optimizer_name: str, maxiter: int, learning_rate: float | None) -> Any:
    name = optimizer_name.upper().strip()
    if name == "COBYLA":
        rhobeg = 0.5 if learning_rate is None else float(learning_rate)
        return COBYLA(maxiter=maxiter, rhobeg=rhobeg)
    if name == "SPSA":
        lr = 0.08 if learning_rate is None else float(learning_rate)
        return SPSA(maxiter=maxiter, learning_rate=lr, perturbation=max(0.02, lr))
    if name == "NFT":
        return NFT(maxfev=maxiter)
    if name == "POWELL":
        return POWELL(maxfev=maxiter)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Use COBYLA, SPSA, NFT, or POWELL.")


class QuantumFraudVQC:
    """Variational Quantum Classifier supporting exact statevector and shot-based Aer simulation."""

    def __init__(
        self,
        *,
        num_qubits: int = 8,
        feature_map_reps: int = 1,
        ansatz_reps: int = 2,
        ansatz_type: str = "RealAmplitudes",
        rotation_gates: str = "ry",
        entanglement: str = "linear",
        simulation_mode: str = "shot_based",
        shots: int = 1024,
        optimizer_name: str = "COBYLA",
        learning_rate: float | None = 0.25,
        maxiter: int = 80,
        train_subset_size: int = 400,
        random_state: int = 42,
    ) -> None:
        if simulation_mode not in ("statevector", "shot_based"):
            raise ValueError("simulation_mode must be 'statevector' or 'shot_based'.")

        self.num_qubits = int(num_qubits)
        self.feature_map_reps = int(feature_map_reps)
        self.ansatz_reps = int(ansatz_reps)
        self.rotation_gates = rotation_gates.lower().strip()
        self.ansatz_type = SUPPORTED_ROTATION_GATES.get(self.rotation_gates, {}).get("label", ansatz_type)
        self.entanglement = entanglement
        self.simulation_mode = simulation_mode
        self.shots = int(shots) if simulation_mode == "shot_based" else 0
        self.optimizer_name = optimizer_name.upper().strip()
        self.learning_rate = learning_rate
        self.maxiter = int(maxiter)
        self.train_subset_size = int(train_subset_size)
        self.random_state = int(random_state)

        self.selected_features: list[str] = []
        self.feature_scores: dict[str, float] = {}
        self.scaler: QuantileTransformer | MinMaxScaler = MinMaxScaler(feature_range=(0.0, float(np.pi)))
        self.scaling_method: str = "quantile_uniform_pi"
        self.decision_threshold: float = 0.5
        self.model: VQC | NeuralNetworkClassifier | None = None
        self.qnn: EstimatorQNN | None = None
        self.trained_weights: np.ndarray | None = None
        self.loss_history: list[float] = []
        self.training_time_sec: float = 0.0
        self.train_subset_info: dict[str, Any] = {}
        self.architecture_info: dict[str, Any] = {}
        self.is_fitted: bool = False

    @property
    def vqc(self) -> VQC | NeuralNetworkClassifier | None:
        return self.model

    def _fit_angle_scaler(self, X_sub: np.ndarray) -> np.ndarray:
        if len(X_sub) >= 20:
            self.scaling_method = "quantile_uniform_pi"
            self.scaler = QuantileTransformer(
                n_quantiles=min(100, len(X_sub)),
                output_distribution="uniform",
                random_state=self.random_state,
            )
            scaled = self.scaler.fit_transform(X_sub) * float(np.pi)
        else:
            self.scaling_method = "minmax_pi"
            self.scaler = MinMaxScaler(feature_range=(0.0, float(np.pi)))
            scaled = self.scaler.fit_transform(X_sub)
        return np.clip(scaled, 0.0, float(np.pi))

    def _scale_features(self, X_df: pd.DataFrame) -> np.ndarray:
        vals = X_df[self.selected_features].to_numpy(dtype=float)
        scaled = self.scaler.transform(vals)
        if self.scaling_method == "quantile_uniform_pi":
            scaled = scaled * float(np.pi)
        return np.clip(scaled, 0.0, float(np.pi))

    def _predict_probs_from_angles(self, X_angles: np.ndarray) -> np.ndarray:
        if self.simulation_mode == "statevector":
            if self.qnn is None or self.trained_weights is None:
                raise RuntimeError("Statevector EstimatorQNN is not initialized.")
            raw = self.qnn.forward(X_angles, self.trained_weights).reshape(-1)
            p1 = np.clip((1.0 + raw) / 2.0, 0.0, 1.0)
            p0 = 1.0 - p1
            return np.column_stack([p0, p1])

        if self.model is None:
            raise RuntimeError("Shot-based VQC is not initialized.")
        return np.asarray(self.model.predict_proba(X_angles), dtype=float)

    def fit(self, X_train_unscaled_df: pd.DataFrame, y_train: np.ndarray) -> "QuantumFraudVQC":
        """Train Quantum VQC using either exact statevector or shot-based Aer simulation."""
        t0 = time.perf_counter()
        y_arr = np.asarray(y_train, dtype=int)

        self.selected_features, self.feature_scores = select_quantum_features(
            X_train_unscaled_df,
            y_train=y_arr,
            num_qubits=self.num_qubits,
            random_state=self.random_state,
        )
        X_sub_df, y_sub, subset_info = select_stratified_quantum_subset(
            X_train_unscaled_df[self.selected_features],
            y_arr,
            max_samples=self.train_subset_size,
            random_state=self.random_state,
        )
        self.train_subset_info = subset_info
        X_angles = self._fit_angle_scaler(X_sub_df.to_numpy(dtype=float))

        feature_map, ansatz = build_quantum_circuits(
            num_qubits=self.num_qubits,
            feature_map_reps=self.feature_map_reps,
            ansatz_reps=self.ansatz_reps,
            entanglement=self.entanglement,
            ansatz_type=self.ansatz_type,
            rotation_gates=self.rotation_gates,
        )

        # Ensure COBYLA has enough evaluations when parameter count is high
        effective_maxiter = (
            max(self.maxiter, ansatz.num_parameters + 6)
            if self.optimizer_name == "COBYLA"
            else self.maxiter
        )
        optimizer = _build_optimizer(self.optimizer_name, effective_maxiter, self.learning_rate)

        self.loss_history = []

        def _callback(*args: Any) -> None:
            # SciPy optimizers pass (weights, obj); SPSA passes (nfev, params, fx, stepsize, accepted).
            if len(args) == 2:
                obj_value = args[1]
            elif len(args) >= 3:
                obj_value = args[2]
            else:
                return
            self.loss_history.append(round(float(obj_value), 6))

        rng = np.random.default_rng(self.random_state)
        initial_point = rng.uniform(-np.pi, np.pi, size=ansatz.num_parameters)

        if self.simulation_mode == "statevector":
            # Measure parity across first two qubits (Z0 + Z_all)/2 or Z0 for crisp statevector separation
            obs = SparsePauliOp.from_list([("Z" + "I" * (self.num_qubits - 1), 1.0)])
            composed = feature_map.compose(ansatz)
            self.qnn = EstimatorQNN(
                circuit=composed,
                observables=obs,
                input_params=feature_map.parameters,
                weight_params=ansatz.parameters,
                estimator=StatevectorEstimator(),
            )
            clf = NeuralNetworkClassifier(
                neural_network=self.qnn,
                loss="squared_error",
                one_hot=False,
                optimizer=optimizer,
                initial_point=initial_point,
                callback=_callback,
            )
            y_pm = np.where(y_sub == 1, 1, -1)
            clf.fit(X_angles, y_pm)
            self.model = clf
            self.trained_weights = np.asarray(clf.weights, dtype=float)
        else:
            from qiskit_aer import AerSimulator
            from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

            simulator = AerSimulator()
            pass_manager = generate_preset_pass_manager(optimization_level=1, backend=simulator)
            sampler = AerSamplerV2(default_shots=self.shots, seed=self.random_state)
            vqc = VQC(
                feature_map=feature_map,
                ansatz=ansatz,
                loss="cross_entropy",
                optimizer=optimizer,
                initial_point=initial_point,
                callback=_callback,
                sampler=sampler,
                pass_manager=pass_manager,
            )
            vqc.fit(X_angles, y_sub)
            self.model = vqc
            self.qnn = None
            self.trained_weights = np.asarray(vqc.weights, dtype=float)

        # Calibrate classification threshold strictly on the training subset probabilities
        train_probs = self._predict_probs_from_angles(X_angles)[:, 1]
        candidate_thresholds = np.linspace(0.35, 0.70, 36)
        self.decision_threshold = float(
            max(
                candidate_thresholds,
                key=lambda th: f1_score(y_sub, (train_probs >= th).astype(int), zero_division=0),
            )
        )

        self.architecture_info = describe_quantum_architecture(
            feature_map=feature_map,
            ansatz=ansatz,
            ansatz_name=self.ansatz_type,
            rotation_gates=self.rotation_gates,
            simulation_mode=self.simulation_mode,
            selected_features=self.selected_features,
            feature_scores=self.feature_scores,
            scaling_method=self.scaling_method,
            decision_threshold=self.decision_threshold,
            entanglement=self.entanglement,
            shots=self.shots if self.simulation_mode == "shot_based" else None,
            optimizer_name=self.optimizer_name,
            learning_rate=self.learning_rate,
            maxiter=effective_maxiter,
        )

        self.training_time_sec = round(time.perf_counter() - t0, 4)
        self.is_fitted = True
        return self

    def predict_proba(self, X_unscaled_df: pd.DataFrame) -> np.ndarray:
        """Predict [P(normal), P(fraud)] using the trained simulated quantum circuit."""
        if not self.is_fitted:
            raise RuntimeError("QuantumFraudVQC must be fitted before prediction.")
        X_angles = self._scale_features(X_unscaled_df)
        return self._predict_probs_from_angles(X_angles)

    def predict(self, X_unscaled_df: pd.DataFrame, *, threshold: float | None = None) -> np.ndarray:
        """Predict binary labels (0=normal, 1=suspicious) using calibrated quantum threshold."""
        active_threshold = self.decision_threshold if threshold is None else float(threshold)
        probs = self.predict_proba(X_unscaled_df)[:, 1]
        return (probs >= active_threshold).astype(int)

    def explain_prediction(self, X_row_unscaled_df: pd.DataFrame) -> dict[str, Any]:
        """Inspect qubit angle encoding and local perturbation sensitivity for one transaction."""
        if not self.is_fitted:
            raise RuntimeError("QuantumFraudVQC must be fitted before explain_prediction.")

        row_df = X_row_unscaled_df.iloc[[0]]
        base_angles = self._scale_features(row_df)[0]
        base_prob = float(self._predict_probs_from_angles(base_angles.reshape(1, -1))[0, 1])

        delta = float(np.pi / 4.0)
        feature_analysis: list[dict[str, Any]] = []
        for idx, feat_name in enumerate(self.selected_features):
            perturbed = base_angles.copy()
            perturbed[idx] = float(np.clip(base_angles[idx] + delta, 0.0, np.pi))
            if abs(perturbed[idx] - base_angles[idx]) < 1e-6:
                perturbed[idx] = float(np.clip(base_angles[idx] - delta, 0.0, np.pi))
            p_pert = float(self._predict_probs_from_angles(perturbed.reshape(1, -1))[0, 1])
            feature_analysis.append(
                {
                    "qubit": idx,
                    "feature": feat_name,
                    "raw_value": round(float(row_df[feat_name].iloc[0]), 5),
                    "encoded_angle_rad": round(float(base_angles[idx]), 5),
                    "perturbation_delta_prob": round(p_pert - base_prob, 5),
                }
            )

        feature_analysis.sort(key=lambda item: abs(float(item["perturbation_delta_prob"])), reverse=True)
        return {
            "execution_backend": f"qiskit_{self.simulation_mode}_simulator",
            "simulation_mode": self.simulation_mode,
            "is_hardware": False,
            "fraud_probability": round(base_prob, 4),
            "calibrated_threshold": round(self.decision_threshold, 4),
            "predicted_label": int(base_prob >= self.decision_threshold),
            "shots": self.shots if self.simulation_mode == "shot_based" else None,
            "num_qubits": self.num_qubits,
            "qubit_encoding_and_sensitivity": feature_analysis,
        }

    def save(self, models_dir: str | Path) -> dict[str, Path]:
        """Persist trained quantum model/weights and scaler without retraining."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save an unfitted QuantumFraudVQC.")

        out_dir = Path(models_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        vqc_path = out_dir / "quantum_vqc.dill"
        meta_path = out_dir / "quantum_vqc_state.joblib"

        if self.simulation_mode == "shot_based":
            self.model.to_dill(str(vqc_path))
        elif vqc_path.exists():
            vqc_path.unlink()

        state = {
            "num_qubits": self.num_qubits,
            "feature_map_reps": self.feature_map_reps,
            "ansatz_reps": self.ansatz_reps,
            "ansatz_type": self.ansatz_type,
            "rotation_gates": self.rotation_gates,
            "entanglement": self.entanglement,
            "simulation_mode": self.simulation_mode,
            "shots": self.shots,
            "optimizer_name": self.optimizer_name,
            "learning_rate": self.learning_rate,
            "maxiter": self.maxiter,
            "train_subset_size": self.train_subset_size,
            "random_state": self.random_state,
            "selected_features": self.selected_features,
            "feature_scores": self.feature_scores,
            "scaler": self.scaler,
            "scaling_method": self.scaling_method,
            "decision_threshold": self.decision_threshold,
            "loss_history": self.loss_history,
            "training_time_sec": self.training_time_sec,
            "train_subset_info": self.train_subset_info,
            "architecture_info": self.architecture_info,
            "trained_weights": (
                [round(float(w), 6) for w in self.trained_weights]
                if self.trained_weights is not None
                else []
            ),
        }
        joblib.dump(state, meta_path)
        return {"vqc_path": vqc_path, "state_path": meta_path}

    @classmethod
    def load(cls, models_dir: str | Path) -> "QuantumFraudVQC":
        """Load persisted QuantumFraudVQC state without retraining."""
        base = Path(models_dir)
        meta_path = base / "quantum_vqc_state.joblib"
        if not meta_path.exists():
            raise FileNotFoundError("Saved Quantum VQC state not found. Run quantum training first.")

        state = joblib.load(meta_path)
        sim_mode = state.get("simulation_mode", "shot_based")
        instance = cls(
            num_qubits=state["num_qubits"],
            feature_map_reps=state["feature_map_reps"],
            ansatz_reps=state["ansatz_reps"],
            ansatz_type=state.get("ansatz_type", "RealAmplitudes"),
            rotation_gates=state.get("rotation_gates", "ry"),
            entanglement=state["entanglement"],
            simulation_mode=sim_mode,
            shots=state.get("shots", 1024) or 1024,
            optimizer_name=state.get("optimizer_name", "COBYLA"),
            learning_rate=state.get("learning_rate"),
            maxiter=state["maxiter"],
            train_subset_size=state["train_subset_size"],
            random_state=state["random_state"],
        )
        instance.selected_features = state["selected_features"]
        instance.feature_scores = state.get("feature_scores", {})
        instance.scaler = state["scaler"]
        instance.scaling_method = state.get("scaling_method", "minmax_pi")
        instance.decision_threshold = float(state.get("decision_threshold", 0.5))
        instance.loss_history = state["loss_history"]
        instance.training_time_sec = state["training_time_sec"]
        instance.train_subset_info = state["train_subset_info"]
        instance.architecture_info = state["architecture_info"]
        instance.trained_weights = np.asarray(state.get("trained_weights", []), dtype=float)

        if sim_mode == "statevector":
            feature_map, ansatz = build_quantum_circuits(
                num_qubits=instance.num_qubits,
                feature_map_reps=instance.feature_map_reps,
                ansatz_reps=instance.ansatz_reps,
                entanglement=instance.entanglement,
                ansatz_type=instance.ansatz_type,
                rotation_gates=instance.rotation_gates,
            )
            obs = SparsePauliOp.from_list([("Z" + "I" * (instance.num_qubits - 1), 1.0)])
            instance.qnn = EstimatorQNN(
                circuit=feature_map.compose(ansatz),
                observables=obs,
                input_params=feature_map.parameters,
                weight_params=ansatz.parameters,
                estimator=StatevectorEstimator(),
            )
            instance.model = NeuralNetworkClassifier(neural_network=instance.qnn)
        else:
            vqc_path = base / "quantum_vqc.dill"
            if not vqc_path.exists():
                raise FileNotFoundError("Saved shot-based VQC artifact quantum_vqc.dill not found.")
            instance.model = VQC.from_dill(str(vqc_path))

        instance.is_fitted = True
        return instance


def load_quantum_metrics_report(models_dir: str | Path) -> dict[str, Any] | None:
    """Read persisted quantum evaluation report if available."""
    path = Path(models_dir) / "quantum_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
