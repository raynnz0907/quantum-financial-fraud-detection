# Classical & Quantum ML Experimental Results

**Project:** Quantum Financial Fraud & Anti-Money Laundering (AML) Detection Platform  
**Team:** TheRenegadez (`PS_ID = 2.3`)  
**Dataset:** PaySim Real Dataset (`PS_20174392719_1491204439457_log.csv`)  
**Sampling:** `50,000` stratified transactions sampled from `6,362,620` rows (`8,197` fraud / `41,803` normal; `16` invalid/non-positive rows removed)  
**Train / Test Split:** `40,000` training rows (`6,558` fraud) / `10,000` held-out test rows (`1,639` fraud, `8,361` normal)

> **Quantum Simulator Notice:** All Quantum Machine Learning runs execute locally on classical quantum simulators (**Qiskit Aer `AerSimulator`** for shot-based circuits and **Qiskit `StatevectorEstimator`** for exact statevector simulation), not on physical quantum hardware.

---

## 1. Main Promoted Model Comparison (Latest Saved Models)

| Model | Type | Features Used | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time | Predict Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | Classical | 23 | `0.9994` | `0.9988` | `0.9976` | `0.9982` | `0.9996` | `0.9992` | `0.9026s` | `0.0142s` |
| **Random Forest** | Classical | 23 | `0.9992` | `0.9976` | `0.9976` | `0.9976` | `0.9995` | `0.9990` | `5.1869s` | `0.1966s` |
| **Logistic Regression** | Classical | 23 | `0.8095` | `0.4585` | `0.8969` | `0.6068` | `0.9447` | `0.8299` | `0.0740s` | `0.0033s` |
| **Isolation Forest** | Anomaly (Unsupervised) | 12 | `0.8641` | `0.8889` | `0.1952` | `0.3202` | `0.7570` | `0.5474` | `1.0308s` | `0.1939s` |
| **Quantum VQC (`8` Qubits, Tuned)** | Quantum (Qiskit Aer, 1024 shots) | 8 | `0.7133` | `0.6310` | `0.8741` | `0.7329` | `0.7482` | `0.6609` | `189.7150s` | `1.3628s` |

### Promoted 8-Qubit Quantum VQC Confusion Matrix (`300` Stratified Held-Out Rows: `135` Fraud, `165` Normal)
- `TP = 118`, `TN = 96`, `FP = 69`, `FN = 17`
- **Tuned Hyperparameters Applied to Main Model:**
  - `num_qubits = 8`, `ZZFeatureMap(reps=1, entanglement=linear)`
  - `RealAmplitudes(reps=2, gates=ry, entanglement=linear)` (`24` trainable parameters)
  - `optimizer = COBYLA`, `learning_rate (rhobeg) = 0.25`, `maxiter = 80`
  - `simulation_mode = shot_based` (`AerSimulator`, `1024` shots), `calibrated_threshold = 0.49`
  - `train_subset_rows = 400`, `eval_subset_rows = 300`, `1,000` predictions persisted in `data/quantum_fraud.db`
  - **8 Mutual-Information Features Selected:** `orig_balance_ratio` (`0.42551`), `orig_balance_drain_ratio` (`0.31980`), `max_tx_amount` (`0.15173`), `log_amount` (`0.15161`), `is_transfer_or_cashout` (`0.12130`), `hour_of_day` (`0.09483`), `tx_type_TRANSFER` (`0.07458`), `tx_type_PAYMENT` (`0.06272`).

---

## 2. Quantum Hyperparameter Tuning Sweep (`220` Train / `250` Eval Rows)

### 2.1 Number of Qubits (`reps=2`, `RY`, `COBYLA rhobeg=0.5`, `maxiter=70`, Statevector)
| Qubits | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **4 qubits** | `0.7880` | `0.7063` | `0.9018` | `0.7922` | `0.8611` | `0.7494` | `14.30s` |
| **6 qubits** | `0.7520` | `0.6623` | `0.9107` | `0.7669` | `0.8163` | `0.7092` | `21.32s` |
| **8 qubits** | `0.4520` | `0.4481` | `0.9643` | `0.6119` | `0.5052` | `0.4981` | `29.92s` |
| **10 qubits** | `0.5200` | `0.4792` | `0.8214` | `0.6053` | `0.5216` | `0.4388` | `41.84s` |
| **12 qubits** | `0.4440` | `0.4458` | `0.9911` | `0.6150` | `0.4948` | `0.4374` | `70.62s` |

*Finding:* With default `rhobeg=0.5` and `70` iterations, `8`–`12` qubits exhibit barren-plateau / step-overshoot degradation (`ROC-AUC ~0.50`). Smaller qubit spaces (`4`–`6`) optimize easily, while `8` qubits require tighter step sizes or more layers (shown below).

### 2.2 Number of Quantum Layers at `8` Qubits (`RY`, `COBYLA rhobeg=0.5`, `maxiter=80`, Statevector)
| Layers (`reps`) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1 layer** | `0.4480` | `0.4480` | `1.0000` | `0.6188` | `0.4215` | `0.4036` | `28.19s` |
| **3 layers** | `0.6840` | `0.6012` | `0.8750` | `0.7127` | `0.7761` | `0.7596` | `39.60s` |
| **4 layers** | `0.7120` | `0.6449` | `0.7946` | `0.7120` | `0.7701` | `0.7411` | `45.32s` |

### 2.3 Rotation Gates at `8` Qubits (`reps=2`, `COBYLA rhobeg=0.5`, `maxiter=80`, Statevector)
| Rotation Gates (Ansatz) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RY+RZ (`EfficientSU2`)** | `0.6640` | `0.6167` | `0.6607` | `0.6379` | `0.7151` | `0.7181` | `43.64s` |
| **RX+RY (`n_local`)** | `0.4720` | `0.4587` | `0.9911` | `0.6271` | `0.4586` | `0.4189` | `44.73s` |
| **RX+RY+RZ (`n_local`)** | `0.4640` | `0.4545` | `0.9821` | `0.6215` | `0.5536` | `0.4793` | `55.66s` |

### 2.4 Optimizers & Learning Rates at `8` Qubits (`reps=2`, `RY`, `maxiter=80`, Statevector)
| Optimizer & Step/LR | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **COBYLA (`rhobeg=0.25`)** *(Best PR-AUC)* | **`0.7160`** | `0.6434` | `0.8214` | `0.7216` | **`0.8057`** | **`0.7851`** | `45.75s` |
| **COBYLA (`rhobeg=1.0`)** | `0.4400` | `0.4369` | `0.8661` | `0.5808` | `0.6316` | `0.6346` | `73.46s` |
| **NFT** *(Best F1/Accuracy)* | **`0.7520`** | **`0.6543`** | `0.9464` | **`0.7737`** | `0.7710` | `0.6370` | `33.96s` |
| **POWELL** | `0.5680` | `0.5094` | `0.9643` | `0.6667` | `0.6824` | `0.5800` | `29.47s` |
| **SPSA (`lr=0.05`)** | `0.4760` | `0.4609` | `1.0000` | `0.6310` | `0.5189` | `0.4393` | `169.89s` |
| **SPSA (`lr=0.20`)** | `0.4600` | `0.4515` | `0.9554` | `0.6132` | `0.6453` | `0.5897` | `180.08s` |

### 2.5 Training Iterations Sweep (`8` Qubits, `reps=2`, `RY`, `NFT`, Statevector)
| Iterations (`maxiter/maxfev`) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **40 iterations** | `0.6440` | `0.5762` | `0.7768` | `0.6616` | `0.7404` | `0.6360` | `18.14s` |
| **80 iterations** | **`0.7520`** | **`0.6543`** | **`0.9464`** | **`0.7737`** | **`0.7710`** | **`0.6370`** | `33.96s` |
| **140 iterations** | `0.7040` | `0.6105` | `0.9375` | `0.7394` | `0.7110` | `0.6075` | `57.98s` |

---

## 3. Statevector vs. Shot-Based Qiskit Aer Simulation (`8` Qubits, `COBYLA rhobeg=0.25`)

| Simulator Mode | Shots | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Statevector (`StatevectorEstimator`) — Sweep Run 12** | Exact (∞) | `0.7160` | `0.6434` | `0.8214` | `0.7216` | **`0.8057`** | **`0.7851`** | `45.75s` |
| **Statevector (`StatevectorEstimator`) — Head-to-Head** | Exact (∞) | `0.5240` | `0.4842` | `0.9554` | `0.6426` | `0.5012` | `0.4557` | `34.13s` |
| **Statevector (`StatevectorEstimator`) — Reproduction** | Exact (∞) | `0.7040` | `0.6284` | `0.8304` | `0.7154` | `0.7224` | `0.6881` | `105.44s` |
| **Shot-based Aer (`AerSimulator`)** | `512` | **`0.7200`** | `0.6265` | `0.9286` | **`0.7482`** | `0.6727` | `0.5073` | `51.78s` |
| **Shot-based Aer (`AerSimulator`)** | `1024` | `0.6840` | `0.6025` | `0.8661` | `0.7106` | `0.6717` | `0.5206` | `101.53s` |
| **Promoted Shot-based Aer (`400` train / `300` eval)** | `1024` | **`0.7133`** | **`0.6310`** | **`0.8741`** | **`0.7329`** | **`0.7482`** | **`0.6609`** | `189.72s` |

### Which Simulator Is Better?
- **Exact Statevector Simulation (`StatevectorEstimator`)** is faster (`14s`–`45s` vs `51s`–`190s`) and achieves higher peak ranking quality (`ROC-AUC = 0.8057`, `PR-AUC = 0.7851` in Run 12; `ROC-AUC = 0.8611` at `4` qubits) when training stays smooth, because there is zero finite-shot measurement noise. However, with single-qubit `Z` observable expectation on `8` qubits, `COBYLA` can occasionally stall depending on initial trajectory (`0.5012` in one head-to-head run).
- **Shot-Based Qiskit Aer (`AerSamplerV2` / `VQC`)** is slower (`101.53s`–`189.72s` at `1024` shots) and realistically mirrors physical quantum hardware sampling noise, yet proved **more consistent in the head-to-head run** (`F1 = 0.7482` at `512` shots; `F1 = 0.7329, ROC-AUC = 0.7482, PR-AUC = 0.6609` at `1024` shots / `400` train rows) because `VQC` measures full computational-basis parity bitstrings across all qubits rather than a single-qubit `Z0` expectation.

---

## 4. Quantum Progression Across Milestones

| Stage | Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline VQC** | 4 qubits, 120 train rows, 256 shots | `0.6200` | `0.5143` | `0.9000` | `0.6545` | `0.7108` | `0.5962` |
| **Upgraded VQC** | 6 qubits, 350 train rows, 512 shots | `0.7000` | `0.6312` | `0.7946` | `0.7036` | `0.7638` | `0.6345` |
| **Tuned & Promoted VQC** | **8 qubits, 400 train rows, 1024 shots, COBYLA(`0.25`)** | **`0.7133`** | `0.6310` | `0.8741` | **`0.7329`** | `0.7482` | **`0.6609`** |

- **Quantum vs. Linear Classical Baseline:** The tuned `8`-qubit Quantum VQC outperformed **Logistic Regression** on **F1-Score (`0.7329` vs `0.6068`)** and **Precision (`0.6310` vs `0.4585`)** despite using `8` features and `400` training rows.
- **Quantum vs. Tree Ensembles:** **XGBoost (`0.9982` F1, `0.9992` PR-AUC)** and **Random Forest (`0.9976` F1, `0.9990` PR-AUC)** remain far stronger on `40,000` rows × `23` tabular features; no quantum advantage over gradient-boosted trees is claimed.
