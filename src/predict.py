"""Reusable prediction module for single and batch machine failure risk inference."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import pandas as pd

from src.data_loader import MODEL_FEATURES, PROJECT_ROOT
from src.risk import classify_risk

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
VALID_PRODUCT_TYPES = {"L", "M", "H"}

# Supports both clean API snake_case names and exact dataset column names
FIELD_ALIASES: dict[str, str] = {
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
    "type": "Type",
    "vibration": "vibration",
    "pressure": "pressure",
    "machine_load": "machine_load",
    "operating_hours": "operating_hours",
    "days_since_maintenance": "days_since_maintenance",
}

NON_NEGATIVE_FIELDS = {
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "vibration",
    "pressure",
    "machine_load",
    "operating_hours",
    "days_since_maintenance",
}

POSITIVE_FIELDS = {
    "Air temperature [K]",
    "Process temperature [K]",
}


class ModelNotTrainedError(RuntimeError):
    """Raised when required trained model artifacts are missing or corrupted."""


def _normalize_record(record: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Validate and normalize one machine sensor reading into dataset feature names."""
    if not isinstance(record, Mapping):
        raise ValueError("Each machine reading must be a mapping/dictionary.")

    machine_id = record.get("machine_id")
    if machine_id is None or not str(machine_id).strip():
        raise ValueError("Field 'machine_id' is required and cannot be empty.")
    machine_id_str = str(machine_id).strip()

    normalized: dict[str, Any] = {}
    for key, value in record.items():
        canonical = FIELD_ALIASES.get(key, key)
        if canonical in MODEL_FEATURES:
            normalized[canonical] = value

    missing = [feat for feat in MODEL_FEATURES if feat not in normalized]
    if missing:
        raise ValueError(f"Missing required sensor fields for '{machine_id_str}': {missing}")

    product_type = str(normalized["Type"]).strip().upper()
    if product_type not in VALID_PRODUCT_TYPES:
        raise ValueError(
            f"Invalid 'Type' value {normalized['Type']!r} for '{machine_id_str}'. "
            f"Expected one of {sorted(VALID_PRODUCT_TYPES)}."
        )
    normalized["Type"] = product_type

    for feat in MODEL_FEATURES:
        if feat == "Type":
            continue
        raw_val = normalized[feat]
        if raw_val is None or isinstance(raw_val, bool):
            raise ValueError(f"Invalid numeric value for '{feat}': {raw_val!r}")
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{feat}' must be numeric, got {raw_val!r}") from exc

        if not math.isfinite(num_val):
            raise ValueError(f"Field '{feat}' must be finite, got {raw_val!r}")
        if feat in POSITIVE_FIELDS and num_val <= 0:
            raise ValueError(f"Field '{feat}' must be > 0, got {num_val}")
        if feat in NON_NEGATIVE_FIELDS and num_val < 0:
            raise ValueError(f"Field '{feat}' must be >= 0, got {num_val}")

        normalized[feat] = num_val

    return machine_id_str, normalized


class MachineFailurePredictor:
    """Loads persisted model artifacts and produces validated risk predictions."""

    def __init__(self, models_dir: str | Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        self.model_path = self.models_dir / "best_model.joblib"
        self.preprocessor_path = self.models_dir / "preprocessing_pipeline.joblib"
        self.features_path = self.models_dir / "selected_features.json"
        self.metadata_path = self.models_dir / "model_metadata.json"

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        required = [
            self.model_path,
            self.preprocessor_path,
            self.features_path,
            self.metadata_path,
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise ModelNotTrainedError(
                "Trained model artifacts not found. Run `python -m src.train` first. "
                f"Missing: {missing}"
            )

        self.model = joblib.load(self.model_path)
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        self.preprocessor = joblib.load(self.preprocessor_path)
        self.features_info = json.loads(self.features_path.read_text(encoding="utf-8"))
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

        self.selected_features: list[str] = list(self.features_info["selected_features"])
        thresholds = self.metadata["risk_thresholds"]
        self.low_threshold = float(thresholds["low_threshold"])
        self.high_threshold = float(thresholds["high_threshold"])

    def predict_single(self, reading: Mapping[str, Any]) -> dict[str, Any]:
        """Predict 4-hour failure probability, risk level, and action for one machine."""
        results = self.predict_batch([reading])
        return results[0]

    def predict_batch(self, readings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Predict 4-hour failure probabilities, risk levels, and actions for multiple machines."""
        if not isinstance(readings, Sequence) or isinstance(readings, (str, bytes)):
            raise ValueError("Batch input must be a non-empty sequence of machine readings.")
        if len(readings) == 0:
            raise ValueError("Batch input cannot be empty.")

        machine_ids: list[str] = []
        rows: list[dict[str, Any]] = []
        for item in readings:
            mid, norm = _normalize_record(item)
            machine_ids.append(mid)
            rows.append(norm)

        df_input = pd.DataFrame(rows)[self.selected_features]
        X_proc = self.preprocessor.transform(df_input)
        probs = self.model.predict_proba(X_proc)[:, 1]

        outputs: list[dict[str, Any]] = []
        for mid, prob in zip(machine_ids, probs):
            risk = classify_risk(
                float(prob),
                low_threshold=self.low_threshold,
                high_threshold=self.high_threshold,
            )
            outputs.append(
                {
                    "machine_id": mid,
                    "failure_probability_next_4h": risk.failure_probability_next_4h,
                    "risk_level": risk.risk_level,
                    "recommended_action": risk.recommended_action,
                }
            )
        return outputs


def predict_single(
    reading: Mapping[str, Any],
    models_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper to predict for a single machine reading."""
    predictor = MachineFailurePredictor(models_dir=models_dir)
    return predictor.predict_single(reading)


def predict_batch(
    readings: Sequence[Mapping[str, Any]],
    models_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Convenience wrapper to predict for a batch of machine readings."""
    predictor = MachineFailurePredictor(models_dir=models_dir)
    return predictor.predict_batch(readings)
