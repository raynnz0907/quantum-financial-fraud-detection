# Quantum Financial Fraud & Anti-Money Laundering (AML) Detection Platform

A full-stack financial fraud detection and AML monitoring platform combining classical machine learning, quantum machine learning (simulated locally via Qiskit Aer), NetworkX transaction graph analytics, and Isolation Forest behavioural anomaly detection.

> **Disclaimer:** All quantum machine learning models execute on the local **Qiskit Aer classical quantum simulator**. No physical quantum computer is required or claimed. Demonstration datasets are synthetic or anonymised.

---

## Project Structure

```text
├── backend/
│   └── app/
│       ├── main.py          # FastAPI entry point
│       ├── api/             # REST endpoints (dataset, transactions, accounts, detection, models, graph)
│       ├── core/            # Settings, logging, API key & upload security
│       ├── database/        # SQLAlchemy engine, session, and ORM models (6 tables)
│       ├── schemas/         # Pydantic request/response schemas
│       └── services/        # Dataset ingestion & application services
├── frontend/
│   └── src/
│       ├── components/
│       ├── pages/
│       ├── charts/
│       ├── services/
│       └── hooks/
├── ml/
│   ├── preprocessing/       # CSV loader, validation, feature engineering
│   ├── classical/           # Random Forest, XGBoost, Logistic Regression
│   ├── quantum/             # Qiskit ZZFeatureMap & VQC on Qiskit Aer
│   ├── anomaly_detection/   # Isolation Forest behavioural anomaly detector
│   └── evaluation/          # Metrics & classical vs. quantum comparison
├── graph/
│   ├── network_builder.py
│   ├── graph_metrics.py
│   └── suspicious_patterns.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/             # Bundled synthetic PaySim sample CSV
├── notebooks/               # EDA, Classical ML, Quantum ML, Graph Analysis notebooks
├── models/                  # Saved model artifacts
├── tests/                   # Automated unit & API integration tests
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup Instructions

### 1. Python Virtual Environment

From the repository root:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Environment Variables & PostgreSQL Configuration

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Create the PostgreSQL database (PostgreSQL 14+):
   ```sql
   CREATE DATABASE quantum_fraud_db;
   ```
3. Update `DATABASE_URL` or `POSTGRES_*` values in `.env` to match your PostgreSQL credentials.
   - If PostgreSQL is offline during local evaluation and `USE_SQLITE_FALLBACK=true` in `.env`, the backend automatically falls back to a local SQLite database at `data/quantum_fraud_dev.db` and reports `sqlite_fallback` in `GET /health`. Set `USE_SQLITE_FALLBACK=false` to enforce strict PostgreSQL connectivity.

### 3. Run the FastAPI Backend (Milestone 1)

```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at:
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 4. Run Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
