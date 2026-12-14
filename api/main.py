"""FastAPI backend for the AI-Enabled Production Disruption Early Warning System."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.predict import FIELD_ALIASES, MachineFailurePredictor, ModelNotTrainedError

MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))


class MachineReadingRequest(BaseModel):
    """Input telemetry and operational readings available at prediction time."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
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
        },
    )

    machine_id: str = Field(..., min_length=1, description="Unique machine identifier")
    type: Literal["L", "M", "H"] = Field(..., description="Product quality variant (L, M, or H)")
    air_temperature_k: float = Field(..., gt=0, description="Air temperature in Kelvin")
    process_temperature_k: float = Field(..., gt=0, description="Process temperature in Kelvin")
    rotational_speed_rpm: float = Field(..., ge=0, description="Rotational speed in RPM")
    torque_nm: float = Field(..., ge=0, description="Torque in Nm")
    tool_wear_min: float = Field(..., ge=0, description="Accumulated tool wear in minutes")
    vibration: float = Field(..., ge=0, description="Synthetic vibration sensor reading")
    pressure: float = Field(..., ge=0, description="Synthetic pressure sensor reading")
    machine_load: float = Field(..., ge=0, description="Synthetic machine load ratio")
    operating_hours: float = Field(..., ge=0, description="Cumulative operating hours")
    days_since_maintenance: float = Field(..., ge=0, description="Days elapsed since maintenance")

    @model_validator(mode="before")
    @classmethod
    def accept_dataset_column_names(cls, data: Any) -> Any:
        """Allow callers to submit either snake_case keys or original CSV column names."""
        if not isinstance(data, dict):
            return data
        reverse_aliases = {csv_name: snake_name for snake_name, csv_name in FIELD_ALIASES.items()}
        converted = dict(data)
        for csv_name, snake_name in reverse_aliases.items():
            if csv_name in converted and snake_name not in converted:
                converted[snake_name] = converted.pop(csv_name)
        if "type" in converted and isinstance(converted["type"], str):
            converted["type"] = converted["type"].strip().upper()
        return converted


class PredictionResponse(BaseModel):
    """Prediction output for a single machine."""

    machine_id: str
    failure_probability_next_4h: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_action: str


class BatchPredictionRequest(BaseModel):
    """Batch request accepting one or more machine readings."""

    machines: list[MachineReadingRequest] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Batch prediction output."""

    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """API health and model availability status."""

    status: str
    model_available: bool
    model_name: str | None = None
    detail: str


class ModelInfoResponse(BaseModel):
    """Metadata and evaluation metrics of the active trained model."""

    model_name: str
    training_date_utc: str
    target_column: str
    selected_features: list[str]
    split_strategy: str
    risk_thresholds: dict[str, Any]
    evaluation_metrics: dict[str, Any]
    synthetic_data_disclaimer: str


def create_app(models_dir: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR

    application = FastAPI(
        title="Machine Failure Prediction API",
        description=(
            "ML Model 1 for the AI-Enabled Production Disruption Early Warning System. "
            "Predicts probability of machine failure within the next 4 hours (`failure_next_4h`) "
            "and returns validation-calibrated risk tiers."
        ),
        version="1.0.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_predictor() -> MachineFailurePredictor:
        try:
            return MachineFailurePredictor(models_dir=resolved_models_dir)
        except ModelNotTrainedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check() -> HealthResponse:
        """Return API health and whether trained model artifacts are available."""
        try:
            predictor = MachineFailurePredictor(models_dir=resolved_models_dir)
            return HealthResponse(
                status="ok",
                model_available=True,
                model_name=predictor.metadata.get("model_name"),
                detail="API is healthy and trained model artifacts are loaded.",
            )
        except ModelNotTrainedError as exc:
            return HealthResponse(
                status="degraded",
                model_available=False,
                model_name=None,
                detail=str(exc),
            )

    @application.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
    def get_model_info() -> ModelInfoResponse:
        """Return active model metadata, selected features, thresholds, and metrics."""
        predictor = _get_predictor()
        meta = predictor.metadata
        return ModelInfoResponse(
            model_name=meta["model_name"],
            training_date_utc=meta["training_date_utc"],
            target_column=meta["target_column"],
            selected_features=meta["selected_features"],
            split_strategy=meta["split_strategy"],
            risk_thresholds=meta["risk_thresholds"],
            evaluation_metrics=meta["evaluation_metrics"],
            synthetic_data_disclaimer=meta["synthetic_data_disclaimer"],
        )

    @application.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
    def predict_one(payload: MachineReadingRequest) -> PredictionResponse:
        """Predict 4-hour failure risk for a single machine."""
        predictor = _get_predictor()
        try:
            result = predictor.predict_single(payload.model_dump())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return PredictionResponse(**result)

    @application.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
    def predict_many(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        """Predict 4-hour failure risk for multiple machines in a single batch."""
        predictor = _get_predictor()
        try:
            results = predictor.predict_batch([item.model_dump() for item in payload.machines])
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return BatchPredictionResponse(
            count=len(results),
            predictions=[PredictionResponse(**row) for row in results],
        )

    return application


app = create_app()
