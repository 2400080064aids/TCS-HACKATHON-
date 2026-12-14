"""Comprehensive unit and integration tests for the Machine Failure Prediction module."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.data_loader import MODEL_FEATURES, TARGET_COL, inspect_dataset, load_dataset
from src.predict import MachineFailurePredictor, ModelNotTrainedError
from src.preprocessing import (
    assert_no_leakage_columns,
    build_preprocessing_pipeline,
    split_chronological_by_machine,
)
from src.risk import classify_risk

SAMPLE_READING_SNAKE = {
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
    "days_since_maintenance": 2.5,
}

SAMPLE_READING_LOW_RISK = {
    "machine_id": "MCH-002",
    "type": "L",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1550,
    "torque_nm": 38.0,
    "tool_wear_min": 12,
    "vibration": 0.62,
    "pressure": 2.65,
    "machine_load": 0.41,
    "operating_hours": 120.0,
    "days_since_maintenance": 0.5,
}


def test_dataset_loading_and_audit() -> None:
    df = load_dataset()
    assert df.shape == (10000, 26)
    assert TARGET_COL in df.columns
    audit = inspect_dataset(df)
    assert audit["duplicates"]["full_rows"] == 0
    assert audit["target_distribution_failure_next_4h"][1] == 1165
    assert audit["target_distribution_failure_next_4h"][0] == 8835


def test_preprocessing_and_leakage_prevention() -> None:
    with pytest.raises(ValueError, match="Leakage/identifier"):
        assert_no_leakage_columns(["Air temperature [K]", "Machine failure"])
    with pytest.raises(ValueError, match="Leakage/identifier"):
        assert_no_leakage_columns(["Air temperature [K]", "failure_timestamp"])

    df = load_dataset()
    split = split_chronological_by_machine(df)
    assert len(split.X_train) == 7000
    assert len(split.X_val) == 1500
    assert len(split.X_test) == 1500
    assert list(split.X_train.columns) == MODEL_FEATURES
    assert set(split.train_machines).isdisjoint(split.val_machines)
    assert set(split.val_machines).isdisjoint(split.test_machines)

    pre = build_preprocessing_pipeline()
    X_tr = pre.fit_transform(split.X_train)
    X_val = pre.transform(split.X_val)
    assert X_tr.shape == (7000, 13)
    assert X_val.shape == (1500, 13)


def test_model_loading_and_missing_artifacts_error(tmp_path: Path) -> None:
    predictor = MachineFailurePredictor()
    assert predictor.model is not None
    assert predictor.preprocessor is not None
    assert 0.0 < predictor.low_threshold < predictor.high_threshold < 1.0

    with pytest.raises(ModelNotTrainedError):
        MachineFailurePredictor(models_dir=tmp_path)


def test_risk_classification_logic() -> None:
    low = classify_risk(0.10, low_threshold=0.30, high_threshold=0.60)
    med = classify_risk(0.45, low_threshold=0.30, high_threshold=0.60)
    high = classify_risk(0.80, low_threshold=0.30, high_threshold=0.60)
    assert low.risk_level == "LOW"
    assert med.risk_level == "MEDIUM"
    assert high.risk_level == "HIGH"


def test_single_and_batch_prediction() -> None:
    predictor = MachineFailurePredictor()

    single = predictor.predict_single(SAMPLE_READING_SNAKE)
    assert single["machine_id"] == "MCH-001"
    assert 0.0 <= single["failure_probability_next_4h"] <= 1.0
    assert single["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert len(single["recommended_action"]) > 10

    # Also verify exact dataset column names are supported
    csv_style_reading = {
        "machine_id": "MCH-099",
        "Type": "H",
        "Air temperature [K]": 301.0,
        "Process temperature [K]": 310.5,
        "Rotational speed [rpm]": 1480,
        "Torque [Nm]": 42.0,
        "Tool wear [min]": 180,
        "vibration": 0.95,
        "pressure": 2.7,
        "machine_load": 0.45,
        "operating_hours": 210.0,
        "days_since_maintenance": 1.2,
    }
    csv_pred = predictor.predict_single(csv_style_reading)
    assert csv_pred["machine_id"] == "MCH-099"

    batch = predictor.predict_batch([SAMPLE_READING_SNAKE, SAMPLE_READING_LOW_RISK])
    assert len(batch) == 2
    assert [row["machine_id"] for row in batch] == ["MCH-001", "MCH-002"]


def test_invalid_inputs_raise_value_error() -> None:
    predictor = MachineFailurePredictor()

    missing_field = dict(SAMPLE_READING_SNAKE)
    del missing_field["vibration"]
    with pytest.raises(ValueError, match="Missing required sensor fields"):
        predictor.predict_single(missing_field)

    bad_type = dict(SAMPLE_READING_SNAKE, type="X")
    with pytest.raises(ValueError, match="Invalid 'Type'"):
        predictor.predict_single(bad_type)

    negative_rpm = dict(SAMPLE_READING_SNAKE, rotational_speed_rpm=-10)
    with pytest.raises(ValueError, match=">= 0"):
        predictor.predict_single(negative_rpm)

    nan_val = dict(SAMPLE_READING_SNAKE, torque_nm=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        predictor.predict_single(nan_val)

    with pytest.raises(ValueError, match="empty"):
        predictor.predict_batch([])


def test_fastapi_endpoints_and_validation(tmp_path: Path) -> None:
    app = create_app()
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["model_available"] is True

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    info_data = info_resp.json()
    assert info_data["target_column"] == TARGET_COL
    assert info_data["selected_features"] == MODEL_FEATURES

    pred_resp = client.post("/predict", json=SAMPLE_READING_SNAKE)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["machine_id"] == "MCH-001"
    assert 0.0 <= pred_data["failure_probability_next_4h"] <= 1.0
    assert pred_data["risk_level"] in {"LOW", "MEDIUM", "HIGH"}

    batch_resp = client.post(
        "/predict/batch",
        json={"machines": [SAMPLE_READING_SNAKE, SAMPLE_READING_LOW_RISK]},
    )
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert batch_data["count"] == 2
    assert len(batch_data["predictions"]) == 2

    # Invalid payload should return 422
    invalid_resp = client.post(
        "/predict",
        json={**SAMPLE_READING_SNAKE, "type": "INVALID", "rotational_speed_rpm": -5},
    )
    assert invalid_resp.status_code == 422

    # Uninitialized model dir should report degraded health and 503 on predict
    untrained_client = TestClient(create_app(models_dir=tmp_path))
    assert untrained_client.get("/health").json()["model_available"] is False
    assert untrained_client.post("/predict", json=SAMPLE_READING_SNAKE).status_code == 503
