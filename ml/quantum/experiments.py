"""Systematic Quantum ML hyperparameter & simulator benchmark suite."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.core.config import get_settings
from backend.app.database.session import configure_database, get_session_factory, init_db
from backend.app.services.ml_service import _persist_quantum_predictions, _transactions_to_dataframe
from ml.quantum.trainer import train_quantum_vqc_pipeline


def run_quantum_hyperparameter_experiments(
    df: pd.DataFrame,
    *,
    models_dir: str | Path,
    train_subset_size: int = 220,
    eval_subset_size: int = 250,
    promote_best: bool = True,
    promoted_train_subset: int = 400,
    promoted_eval_subset: int = 300,
) -> dict[str, Any]:
    """Run controlled sweeps across qubits, layers, gates, optimizers, learning rates, iterations, and simulator modes."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments: list[dict[str, Any]] = [
        # 1. Qubit scaling sweep (Statevector, RY, COBYLA)
        {"group": "qubits", "label": "4 qubits", "num_qubits": 4, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 70, "simulation_mode": "statevector"},
        {"group": "qubits", "label": "6 qubits", "num_qubits": 6, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 70, "simulation_mode": "statevector"},
        {"group": "qubits", "label": "8 qubits", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 70, "simulation_mode": "statevector"},
        {"group": "qubits", "label": "10 qubits", "num_qubits": 10, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 70, "simulation_mode": "statevector"},
        {"group": "qubits", "label": "12 qubits", "num_qubits": 12, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 70, "simulation_mode": "statevector"},
        # 2. Quantum layers (ansatz_reps) sweep at 8 qubits
        {"group": "layers", "label": "1 layer (reps=1)", "num_qubits": 8, "ansatz_reps": 1, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "layers", "label": "3 layers (reps=3)", "num_qubits": 8, "ansatz_reps": 3, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "layers", "label": "4 layers (reps=4)", "num_qubits": 8, "ansatz_reps": 4, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 80, "simulation_mode": "statevector"},
        # 3. Rotation gates sweep at 8 qubits, 2 layers
        {"group": "rotation_gates", "label": "RY+RZ (EfficientSU2)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry_rz", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "rotation_gates", "label": "RX+RY (n_local)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "rx_ry", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "rotation_gates", "label": "RX+RY+RZ (n_local)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "rx_ry_rz", "optimizer_name": "COBYLA", "learning_rate": 0.5, "maxiter": 80, "simulation_mode": "statevector"},
        # 4. Optimizers & learning rates sweep at 8 qubits, 2 layers, RY
        {"group": "optimizer_lr", "label": "COBYLA (rhobeg=0.25)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 0.25, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "optimizer_lr", "label": "COBYLA (rhobeg=1.0)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "COBYLA", "learning_rate": 1.0, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "optimizer_lr", "label": "SPSA (lr=0.05)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "SPSA", "learning_rate": 0.05, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "optimizer_lr", "label": "SPSA (lr=0.20)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "SPSA", "learning_rate": 0.20, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "optimizer_lr", "label": "NFT", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "NFT", "learning_rate": None, "maxiter": 80, "simulation_mode": "statevector"},
        {"group": "optimizer_lr", "label": "POWELL", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "POWELL", "learning_rate": None, "maxiter": 80, "simulation_mode": "statevector"},
        # 5. Iterations sweep
        {"group": "iterations", "label": "40 iterations (NFT)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "NFT", "learning_rate": None, "maxiter": 40, "simulation_mode": "statevector"},
        {"group": "iterations", "label": "140 iterations (NFT)", "num_qubits": 8, "ansatz_reps": 2, "rotation_gates": "ry", "optimizer_name": "NFT", "learning_rate": None, "maxiter": 140, "simulation_mode": "statevector"},
    ]

    results: list[dict[str, Any]] = []
    for idx, cfg in enumerate(experiments, start=1):
        report = train_quantum_vqc_pipeline(
            df,
            models_dir=out_dir,
            num_qubits=cfg["num_qubits"],
            ansatz_reps=cfg["ansatz_reps"],
            rotation_gates=cfg["rotation_gates"],
            optimizer_name=cfg["optimizer_name"],
            learning_rate=cfg["learning_rate"],
            maxiter=cfg["maxiter"],
            simulation_mode=cfg["simulation_mode"],
            train_subset_size=train_subset_size,
            eval_subset_size=eval_subset_size,
            persist_artifacts=False,
        )
        m = report["models"][0]
        entry = {
            "run_id": idx,
            **cfg,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "training_time_sec": m["training_time_sec"],
            "prediction_time_sec": m["prediction_time_sec"],
            "confusion_matrix": m["confusion_matrix"],
        }
        results.append(entry)
        print(
            f"[{idx:02d}/{len(experiments)}] {cfg['group']:14s} | {cfg['label']:24s} | "
            f"acc={m['accuracy']:.4f} f1={m['f1_score']:.4f} roc={m['roc_auc']:.4f} "
            f"pr={m['pr_auc']:.4f} time={m['training_time_sec']:.2f}s",
            flush=True,
        )

    # Identify top configuration by PR-AUC + F1 from hyperparameter sweep
    best_cfg = max(
        results,
        key=lambda r: (float(r["pr_auc"] or 0.0), float(r["f1_score"]), float(r["roc_auc"] or 0.0)),
    )

    # 6. Head-to-head Statevector vs Shot-Based comparison on the winning configuration
    sim_comparison: list[dict[str, Any]] = []
    for sim_spec in [
        {"label": "Statevector (exact, zero shot noise)", "simulation_mode": "statevector", "shots": 0},
        {"label": "Shot-based Aer (512 shots)", "simulation_mode": "shot_based", "shots": 512},
        {"label": "Shot-based Aer (1024 shots)", "simulation_mode": "shot_based", "shots": 1024},
    ]:
        # Shot-based VQC does not pair with NFT/POWELL smoothly if gradient/function noise is high, test exact config
        report = train_quantum_vqc_pipeline(
            df,
            models_dir=out_dir,
            num_qubits=best_cfg["num_qubits"],
            ansatz_reps=best_cfg["ansatz_reps"],
            rotation_gates=best_cfg["rotation_gates"],
            optimizer_name=best_cfg["optimizer_name"],
            learning_rate=best_cfg["learning_rate"],
            maxiter=best_cfg["maxiter"],
            simulation_mode=sim_spec["simulation_mode"],
            shots=sim_spec["shots"] or 512,
            train_subset_size=train_subset_size,
            eval_subset_size=eval_subset_size,
            persist_artifacts=False,
        )
        m = report["models"][0]
        sim_entry = {
            "group": "simulator_comparison",
            "label": sim_spec["label"],
            "simulation_mode": sim_spec["simulation_mode"],
            "shots": sim_spec["shots"] if sim_spec["simulation_mode"] == "shot_based" else None,
            "num_qubits": best_cfg["num_qubits"],
            "ansatz_reps": best_cfg["ansatz_reps"],
            "rotation_gates": best_cfg["rotation_gates"],
            "optimizer_name": best_cfg["optimizer_name"],
            "learning_rate": best_cfg["learning_rate"],
            "maxiter": best_cfg["maxiter"],
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "training_time_sec": m["training_time_sec"],
            "prediction_time_sec": m["prediction_time_sec"],
            "confusion_matrix": m["confusion_matrix"],
        }
        sim_comparison.append(sim_entry)
        print(
            f"[SIM] {sim_spec['label']:36s} | acc={m['accuracy']:.4f} f1={m['f1_score']:.4f} "
            f"roc={m['roc_auc']:.4f} pr={m['pr_auc']:.4f} time={m['training_time_sec']:.2f}s",
            flush=True,
        )

    best_overall = max(
        sim_comparison,
        key=lambda r: (float(r["pr_auc"] or 0.0), float(r["f1_score"]), float(r["roc_auc"] or 0.0)),
    )

    promoted_report: dict[str, Any] | None = None
    if promote_best:
        print(
            f"\nPromoting best configuration ({best_overall['label']} | "
            f"{best_overall['num_qubits']}q, reps={best_overall['ansatz_reps']}, "
            f"gates={best_overall['rotation_gates']}, opt={best_overall['optimizer_name']}) "
            f"with {promoted_train_subset} train / {promoted_eval_subset} eval rows..."
        )
        promoted_report = train_quantum_vqc_pipeline(
            df,
            models_dir=out_dir,
            num_qubits=best_overall["num_qubits"],
            ansatz_reps=best_overall["ansatz_reps"],
            rotation_gates=best_overall["rotation_gates"],
            optimizer_name=best_overall["optimizer_name"],
            learning_rate=best_overall["learning_rate"],
            maxiter=best_overall["maxiter"],
            simulation_mode=best_overall["simulation_mode"],
            shots=best_overall["shots"] or 512,
            train_subset_size=promoted_train_subset,
            eval_subset_size=promoted_eval_subset,
            persist_artifacts=True,
        )

    experiment_summary = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "sweep_train_subset_size": train_subset_size,
        "sweep_eval_subset_size": eval_subset_size,
        "hyperparameter_runs": results,
        "best_hyperparameter_config": best_cfg,
        "statevector_vs_shot_based": sim_comparison,
        "best_overall_config": best_overall,
        "promoted_metrics": promoted_report["models"][0] if promoted_report else None,
    }
    (out_dir / "quantum_experiments.json").write_text(
        json.dumps(experiment_summary, indent=2), encoding="utf-8"
    )
    return experiment_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Quantum VQC hyperparameter & simulator experiments.")
    parser.add_argument("--train-subset", type=int, default=220)
    parser.add_argument("--eval-subset", type=int, default=250)
    parser.add_argument("--promoted-train", type=int, default=400)
    parser.add_argument("--promoted-eval", type=int, default=300)
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    configure_database()
    init_db()
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        df = _transactions_to_dataframe(db)
        if df.empty:
            raise SystemExit("No transactions in SQLite database.")
        summary = run_quantum_hyperparameter_experiments(
            df,
            models_dir=settings.models_dir,
            train_subset_size=args.train_subset,
            eval_subset_size=args.eval_subset,
            promote_best=not args.no_promote,
            promoted_train_subset=args.promoted_train,
            promoted_eval_subset=args.promoted_eval,
        )
        if not args.no_promote:
            persisted = _persist_quantum_predictions(db, df, settings.models_dir, max_score_rows=1000)
            print(f"Persisted {persisted} promoted Quantum VQC predictions to SQLite.")
        pm = summary.get("promoted_metrics")
        if pm:
            print(
                f"\nPromoted Best Quantum VQC: acc={pm['accuracy']:.4f} prec={pm['precision']:.4f} "
                f"rec={pm['recall']:.4f} f1={pm['f1_score']:.4f} roc={pm['roc_auc']:.4f} "
                f"pr={pm['pr_auc']:.4f} train_t={pm['training_time_sec']:.2f}s"
            )


if __name__ == "__main__":
    main()
