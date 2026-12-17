# Classical & Quantum ML Experimental Results

**Project:** Quantum Financial Fraud & Anti-Money Laundering (AML) Detection Platform  
**Team:** TheRenegadez (`PS_ID = 2.3`)  
**Dataset:** PaySim Real Dataset (`PS_20174392719_1491204439457_log.csv`)  
**Sampling:** `50,000` stratified transactions sampled from `6,362,620` rows (`8,197` fraud / `41,803` normal; `16` invalid/non-positive rows removed)  
**Train / Test Split:** `40,000` training rows (`6,558` fraud) / `10,000` held-out test rows (`1,639` fraud, `8,361` normal)

> **Quantum Simulator Notice:** All Quantum Machine Learning runs execute locally on the **Qiskit Aer (`AerSimulator`) classical quantum circuit simulator**, not on physical quantum hardware.

---

## 1. Model Performance Comparison

| Model | Type | Features Used | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time | Predict Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | Classical | 23 | `0.9994` | `0.9988` | `0.9976` | `0.9982` | `0.9996` | `0.9992` | `0.9026s` | `0.0142s` |
| **Random Forest** | Classical | 23 | `0.9992` | `0.9976` | `0.9976` | `0.9976` | `0.9995` | `0.9990` | `5.1869s` | `0.1966s` |
| **Logistic Regression** | Classical | 23 | `0.8095` | `0.4585` | `0.8969` | `0.6068` | `0.9447` | `0.8299` | `0.0740s` | `0.0033s` |
| **Isolation Forest** | Anomaly (Unsupervised) | 12 | `0.8641` | `0.8889` | `0.1952` | `0.3202` | `0.7570` | `0.5474` | `1.0308s` | `0.1939s` |
| **Quantum VQC (`6` Qubits)** | Quantum (Qiskit Aer) | 6 | `0.7000` | `0.6312` | `0.7946` | `0.7036` | `0.7638` | `0.6345` | `196.8866s` | `1.9712s` |

---

## 2. Confusion Matrices (Held-Out Test Sets)

### Classical & Anomaly Models (`10,000` Held-Out Rows: `1,639` Fraud, `8,361` Normal)
- **XGBoost** (`scale_pos_weight=5.1`): `TP = 1,635`, `TN = 8,359`, `FP = 2`, `FN = 4`
- **Random Forest** (`class_weight=balanced`): `TP = 1,635`, `TN = 8,357`, `FP = 4`, `FN = 4`
- **Logistic Regression** (`class_weight=balanced`): `TP = 1,470`, `TN = 6,625`, `FP = 1,736`, `FN = 169`
- **Isolation Forest** (threshold `0.65`, zero fraud labels used): `TP = 320`, `TN = 8,321`, `FP = 40`, `FN = 1,319`

### Quantum VQC (`250` Stratified Held-Out Rows: `112` Fraud, `138` Normal)
- **Quantum VQC (`6` Qubits)**: `TP = 89`, `TN = 86`, `FP = 52`, `FN = 23`

---

## 3. Quantum VQC Architecture & Progression

### Configuration (`models/quantum_metrics.json`)
- **Backend:** `qiskit_aer.AerSimulator` (`SamplerV2`, `512` shots, `is_hardware = false`)
- **Feature Map:** `ZZFeatureMap` (`num_qubits = 6`, `reps = 1`, `entanglement = linear`, depth `17`, gates: `17 u`, `10 cx`)
- **Variational Ansatz:** `RealAmplitudes` (`reps = 3`, `entanglement = linear`, `24` trainable parameters)
- **Optimizer:** `COBYLA` (`110` iterations; cross-entropy loss converged from `~1.05` to `0.8713`)
- **Angle Scaling:** `QuantileTransformer(output_distribution="uniform")` mapped to `[0, π]`
- **Calibrated Decision Threshold:** `0.54` (tuned strictly on the `350`-row training subset)
- **Selected Qubit Features (Train-Only Mutual Information Ranking):**
  1. `orig_balance_ratio` (`MI = 0.42551`)
  2. `orig_balance_drain_ratio` (`MI = 0.31980`)
  3. `max_tx_amount` (`MI = 0.15173`)
  4. `log_amount` (`MI = 0.15161`)
  5. `is_transfer_or_cashout` (`MI = 0.12130`)
  6. `hour_of_day` (`MI = 0.09483`)

### Quantum Model Progression (Baseline vs. Upgraded)
| Metric | Baseline VQC (`4` Qubits, `120` Train Rows, `20k` Dataset) | Upgraded VQC (`6` Qubits, `350` Train Rows, `50k` Dataset) | Change |
|---|---:|---:|---:|
| **Accuracy** | `0.6200` | `0.7000` | `+0.0800` |
| **Precision** | `0.5143` | `0.6312` | `+0.1169` |
| **Recall** | `0.9000` | `0.7946` | `-0.1054` |
| **F1-Score** | `0.6545` | `0.7036` | `+0.0491` |
| **ROC-AUC** | `0.7108` | `0.7638` | `+0.0530` |
| **PR-AUC** | `0.5962` | `0.6345` | `+0.0383` |

---

## 4. Key Observations & Limitations

1. **Quantum vs. Linear Classical Baseline:** On the `50,000`-row PaySim benchmark, the `6`-qubit Quantum VQC outperformed **Logistic Regression** on **F1-Score (`0.7036` vs `0.6068`)** and **Precision (`0.6312` vs `0.4585`)** despite training on only `350` rows and `6` features.
2. **Quantum vs. Tree Ensembles:** **XGBoost (`0.9982` F1, `0.9992` PR-AUC)** and **Random Forest (`0.9976` F1, `0.9990` PR-AUC)** substantially outperform the simulated Quantum VQC because they use all `23` engineered features across `40,000` training rows without finite-shot circuit noise. No quantum advantage over gradient-boosted trees is claimed.
3. **Simulation Constraints:** Classical quantum simulation scales exponentially with qubit count, requiring a `6`-qubit feature budget and a `350`-row stratified training subset (`196.89s` training time vs `0.90s` for XGBoost).
4. **Source Artifacts:** Full JSON metrics and circuit diagrams are saved in `models/classical_metrics.json` and `models/quantum_metrics.json` (gitignored binary/run artifacts) and served via `GET /api/models/comparison` and `GET /api/models/quantum-circuit`.
