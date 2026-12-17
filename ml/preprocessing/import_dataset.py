"""CLI utility to import a real-world CSV dataset into SQLite and optionally train models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.app.database.session import configure_database, get_session_factory, init_db
from backend.app.services.dataset_service import ingest_csv_dataset
from backend.app.services.ml_service import train_classical_models_from_db


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a real-world CSV transaction dataset (PaySim, Credit Card Fraud, or AML) into SQLite."
    )
    parser.add_argument("csv_path", type=Path, help="Path to the CSV file on disk.")
    parser.add_argument("--name", default=None, help="Display name for the dataset in SQLite.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional stratified row cap (recommended e.g. 50000 for 6M-row PaySim CSVs).",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Clear any existing datasets/transactions/models in SQLite before importing.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run Milestone 2 training (Random Forest, XGBoost, Logistic Regression, Isolation Forest) after import.",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip GridSearchCV hyperparameter tuning for faster training on very large datasets.",
    )
    args = parser.parse_args()

    csv_path = args.csv_path.resolve()
    if not csv_path.exists() or not csv_path.is_file():
        raise SystemExit(f"CSV file not found: {csv_path}")

    configure_database()
    init_db()
    SessionLocal = get_session_factory()

    with SessionLocal() as db:
        result = ingest_csv_dataset(
            db,
            filename=csv_path.name,
            source_path=csv_path,
            dataset_name=args.name or csv_path.stem,
            is_synthetic=False,
            save_raw_copy=False,
            max_rows=args.max_rows,
            replace_existing=args.replace,
        )
        print(
            json.dumps(
                {
                    "dataset_id": result["dataset"].id,
                    "source_format": result["quality_report"]["source_format"],
                    "inserted_transactions": result["inserted_transactions"],
                    "accounts_upserted": result["accounts_upserted"],
                    "fraud_count": result["quality_report"]["fraud_count"],
                    "warnings": result["quality_report"]["warnings"],
                },
                indent=2,
            )
        )

        if args.train:
            train_report = train_classical_models_from_db(
                db,
                tune_hyperparameters=not args.no_tune,
            )
            print("\nModel Evaluation Summary:")
            for m in train_report["models"]:
                print(
                    f"  {m['model_name']:20s} | acc={m['accuracy']:.4f} "
                    f"prec={m['precision']:.4f} rec={m['recall']:.4f} "
                    f"f1={m['f1_score']:.4f} roc_auc={m['roc_auc']} pr_auc={m['pr_auc']}"
                )


if __name__ == "__main__":
    main()
