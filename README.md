# Machine Failure Prediction Module (ML Model 1)

**Part of the AI-Enabled Production Disruption Early Warning System**

## 1. Project Overview

This module provides an end-to-end, reproducible machine learning pipeline and FastAPI inference service to predict whether an industrial machine is likely to experience a failure within the next **4 hours** (`failure_next_4h`), along with a validation-calibrated risk tier (`LOW`, `MEDIUM`, `HIGH`) and recommended maintenance action.

## 2. Problem Statement

Unplanned machine breakdowns cause costly production disruptions. Given current telemetry and operational state readings available at prediction time, the system estimates:
1. `failure_probability_next_4h` (predicted probability from the trained classifier)
2. `risk_level` (`LOW`, `MEDIUM`, or `HIGH`)
3. `recommended_action` (actionable operational guidance)

## 3. Dataset Description

- **File:** `data/ai4i2020_augmented_synthetic_timeline.csv`
- **Dimensions:** `10,000` rows x `26` columns
- **Missing values:** `0` missing values in model input features or target (`failure_event_timestamp` has `9,661` nulls for non-failure rows; `failure_timestamp` has `3,397` nulls after each machine's final failure)
- **Duplicates:** `0` full-row, `UDI`, `Product ID`, or `(machine_id, timestamp)` duplicates
- **Primary target:** `failure_next_4h` (`8,835` negative / `88.35%`, `1,165` positive / `11.65%`; `7.58:1` imbalance ratio)
- **Original target (excluded from inputs):** `Machine failure` (`9,661` negative, `339` positive)

## 4. Original vs. Synthetic Data & Target-Construction Audit

The dataset combines the original **AI4I 2020 Predictive Maintenance** columns (`UDI`, `Product ID`, `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`) with **synthetically generated timeline and sensor columns** (`machine_id`, `timestamp`, `vibration`, `pressure`, `machine_load`, `operating_hours`, `days_since_maintenance`, `failure_event_timestamp`, `failure_timestamp`, `failure_next_4h`, `synthetic_data_flag`, `dataset_note`).

An explicit pre-training data audit (`src/data_loader.py` & `reports/evaluation_report.txt`) verified the following properties:
- `UDI` `1..10,000` maps 1-to-1 into 100 consecutive 100-row blocks assigned to `MCH-001` through `MCH-100`, spaced one week apart (`2025-01-01` to `2026-11-29`).
- `failure_next_4h == 1` whenever `(failure_timestamp - timestamp)` is strictly `1..4` hours ahead within the same machine block.
- Synthetic sensors (`vibration`, `pressure`, `machine_load`) are driven primarily by current-row AI4I features (`R² = 0.5422`, `0.3006`, `0.6445`) plus noise, without a progressive pre-failure degradation ramp.
- `days_since_maintenance` increments monotonically (`0.0` to `4.125`) without resetting after failures.
- `MCH-041`..`MCH-048` concentrate `120/339` (`35.4%`) of all failures (from AI4I 2020's heatwave segment), and the final 4 hours of each machine block show right-censoring (`0.00%` positive rate at hour 99).

> **Experimental Disclaimer:** Because this dataset uses synthetically generated timelines and sensor augmentations retrofitted onto static AI4I 2020 rows, all reported metrics are experimental and **are not proof of real-world factory prediction accuracy**.

## 5. Features Used & Leakage Exclusions

**Prediction-Time Features (11 raw -> 13 encoded):**
- **Numerical (10):** `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `vibration`, `pressure`, `machine_load`, `operating_hours`, `days_since_maintenance`
- **Categorical (1):** `Type` (`L`, `M`, `H`)

**Strictly Excluded (Leakage, Future Info, Identifiers, Metadata):**
- `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`
- `failure_event_timestamp`, `failure_timestamp`
- `UDI`, `Product ID`, `machine_id`, `timestamp`
- `synthetic_data_flag`, `dataset_note`

## 6. ML Workflow

1. **Inspection & EDA (`src/data_loader.py`, `src/eda.py`, `notebooks/eda.ipynb`):** Schema checks, missing/duplicate audit, target-construction verification, and plots saved in `reports/`.
2. **Chronological Machine-Aware Split (`src/preprocessing.py`):** Ordered strictly by machine timeline:
   - **Train:** `MCH-001..MCH-070` (`7,000` rows, `949` positives / `13.56%`, `2025-01-01` .. `2026-05-03`)
   - **Validation:** `MCH-071..MCH-085` (`1,500` rows, `121` positives / `8.07%`, `2026-05-06` .. `2026-08-16`)
   - **Test:** `MCH-086..MCH-100` (`1,500` rows, `95` positives / `6.33%`, `2026-08-19` .. `2026-11-29`)
3. **Leakage-Free Preprocessing (`ColumnTransformer`):** Median imputation + `StandardScaler` for numeric features; mode imputation + `OneHotEncoder` for `Type`, fitted **only** on the training split.
4. **Imbalance-Aware Training (`src/train.py`):** Uses `class_weight="balanced"` (or `scale_pos_weight`) and fixed `RANDOM_SEED = 42`.
5. **Validation-Calibrated Risk Thresholds (`src/risk.py`):**
   - `high_threshold = 0.5248` (maximizes validation F1-score along the PR curve subject to `recall >= 0.15`)
   - `low_threshold = 0.2787` (highest threshold achieving `>= 75%` validation recall)

## 7. Models Compared

1. **Logistic Regression** (`class_weight="balanced"`)
2. **Random Forest Classifier** (`n_estimators=150`, `max_depth=8`, `min_samples_leaf=10`, `class_weight="balanced"`)
3. **HistGradientBoosting Classifier** (`max_iter=150`, `max_depth=5`, `class_weight="balanced"`)
4. **XGBoost Classifier** (`n_estimators=150`, `max_depth=5`, `scale_pos_weight=6.38`)

## 8. Actual Evaluation Results

Measured on chronological machine-disjoint **Validation** (`8.07%` positive baseline) and **Test** (`6.33%` positive baseline) splits at threshold `0.50`:

| Model | Val Precision | Val Recall | Val F1 | Val ROC-AUC | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RandomForestClassifier (Selected)** | **0.3377** | **0.6364** | **0.4413** | 0.7387 | **0.2847** | **0.3448** | **0.6316** | **0.4461** | **0.8080** | **0.3353** |
| XGBClassifier | 0.3316 | 0.5289 | 0.4076 | 0.7473 | 0.2780 | 0.2877 | 0.4421 | 0.3485 | 0.7883 | 0.2980 |
| HistGradientBoostingClassifier | 0.3314 | 0.4793 | 0.3919 | **0.7551** | 0.2747 | 0.2753 | 0.5158 | 0.3590 | 0.7680 | 0.3102 |
| LogisticRegression | 0.1746 | 0.0909 | 0.1196 | 0.6591 | 0.1581 | 0.1481 | 0.0842 | 0.1074 | 0.7525 | 0.1432 |

At the validation-calibrated `HIGH` risk threshold (`>= 0.5248`), `RandomForestClassifier` achieves:
- **Validation:** Precision `0.3458`, Recall `0.6116`, F1 `0.4418`, Confusion Matrix `[[1239, 140], [47, 74]]`
- **Test:** Precision `0.3439`, Recall `0.5684`, F1 `0.4286`, Confusion Matrix `[[1302, 103], [41, 54]]`

## 9. How to Install Dependencies (Windows)

```powershell
python -m pip install -r requirements.txt
```

## 10. How to Run EDA, Train, and Test

```powershell
python -m src.eda
python -m src.train
python -m pytest -v tests/test_prediction.py
```

## 11. How to Start the API

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive Swagger UI is served at `http://127.0.0.1:8000/docs`.

Endpoints:
- `GET /health`
- `GET /model-info`
- `POST /predict`
- `POST /predict/batch`

## 12. Example API Request and Response

**Request (`POST /predict`):**
```json
{
  "machine_id": "MCH-001",
  "type": "M",
  "air_temperature_k": 302.4,
  "process_temperature_k": 311.2,
  "rotational_speed_rpm": 1410,
  "torque_nm": 48.5,
  "tool_wear_min": 215,
  "vibration": 1.12,
  "pressure": 2.85,
  "machine_load": 0.51,
  "operating_hours": 340.0,
  "days_since_maintenance": 2.5
}
```

**Response (`200 OK`):**
```json
{
  "machine_id": "MCH-001",
  "failure_probability_next_4h": 0.7141,
  "risk_level": "HIGH",
  "recommended_action": "Inspect the machine and schedule preventive maintenance."
}
```

*(Note: exact `failure_probability_next_4h` is computed dynamically by the saved `RandomForestClassifier`.)*

## 13. Limitations and Future Improvements

- **Synthetic Timeline & Non-Degrading Sensors:** `failure_next_4h` was retrofitted onto static AI4I 2020 rows without pre-failure degradation trajectories in `vibration`, `pressure`, or `machine_load`, and `Torque`/`Rotational speed` are i.i.d. per row.
- **Boundary Right-Censoring & Regime Shift:** The final 4 hours of each 100-hour block are right-censored, and `MCH-041..MCH-048` contain an anomalous failure spike.
- **Recommended Corrected Synthetic Data Process:** Simulate continuous concurrent machine state trajectories with progressive sensor degradation ramps (4–12 hours pre-failure), reset maintenance/tool-wear counters after repairs, and compute lookahead labels over an extended simulation tail before truncating evaluation windows.
