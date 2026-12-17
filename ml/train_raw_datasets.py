"""Reproducible training pipeline for the raw PaySim and IBM AML datasets in data/raw/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.core.config import get_settings
from ml.classical.trainer import train_classical_and_anomaly_suite
from ml.preprocessing.data_loader import load_stratified_raw_subset
from ml.quantum.trainer import compare_classical_and_quantum_models, train_quantum_vqc_pipeline


def train_on_raw_datasets(
    *,
    raw_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    max_rows_per_dataset: int = 50_000,
    tune_hyperparameters: bool = False,
    n_qubits: int = 4,
    quantum_subset_size: int = 200,
    quantum_maxiter: int = 60,
    quantum_shots: int = 1024,
) -> dict[str, Any]:
    """Load stratified subsets from raw PaySim & IBM AML datasets and train classical + quantum models."""
    settings = get_settings()
    src_dir = Path(raw_dir) if raw_dir else settings.data_raw_dir
    out_dir = Path(models_dir) if models_dir else settings.models_dir

    csv_files = sorted(src_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV datasets found in {src_dir}.")

    frames: list[pd.DataFrame] = []
    source_reports: list[dict[str, Any]] = []
    for idx, csv_path in enumerate(csv_files):
        loaded = load_stratified_raw_subset(
            csv_path,
            max_rows=max_rows_per_dataset,
            preserve_all_positives=True,
            dataset_tag=f"RAW{idx + 1}",
            is_synthetic_default=True,
        )
        frames.append(loaded.dataframe)
        source_reports.append(
            {
                "filename": csv_path.name,
                **loaded.report.to_dict(),
            }
        )

    combined_df = pd.concat(frames, ignore_index=True)

    # Clear prior artifacts (e.g. from sample dataset) before writing new production models
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classical_report = train_classical_and_anomaly_suite(
        combined_df,
        models_dir=out_dir,
        test_size=0.2,
        tune_hyperparameters=tune_hyperparameters,
    )
    quantum_report = train_quantum_vqc_pipeline(
        combined_df,
        models_dir=out_dir,
        n_qubits=n_qubits,
        subset_size=quantum_subset_size,
        test_size=0.2,
        maxiter=quantum_maxiter,
        shots=quantum_shots,
        selection_method="mutual_info",
    )
    comparison = compare_classical_and_quantum_models(out_dir)

    summary = {
        "sources": source_reports,
        "combined_rows": int(len(combined_df)),
        "combined_positive_rows": int((combined_df["is_fraud_label"] == 1).sum()),
        "classical_report": classical_report,
        "quantum_report": quantum_report,
        "comparison": comparison,
    }
    (out_dir / "raw_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_on_raw_datasets()
    print(
        json.dumps(
            {
                "combined_rows": result["combined_rows"],
                "combined_positive_rows": result["combined_positive_rows"],
                "selected_quantum_features": result["quantum_report"]["selected_features"],
                "comparison": result["comparison"],
            },
            indent=2,
        )
    )
