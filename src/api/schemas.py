"""Pydantic v2 schemas for the prediction API.

Every field is typed and documented so the auto-generated OpenAPI spec
serves as living documentation for consumers.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FlowFeatures(BaseModel):
    """Arbitrary network flow feature set.

    The API accepts a flat JSON object whose keys are CICIDS2017 feature
    names and whose values are floats.  Unknown keys are silently
    ignored; missing keys default to 0.0 at the serving layer.
    """

    features: dict[str, float] = Field(
        ...,
        description="Mapping of feature name → float value",
        json_schema_extra={
            "example": {
                "Flow Duration": 12345.0,
                "Total Fwd Packets": 10.0,
                "Total Backward Packets": 8.0,
                "Flow Bytes/s": 50000.0,
                "Flow Packets/s": 200.0,
            }
        },
    )


class PredictionResponse(BaseModel):
    """Result returned for a single flow prediction."""

    anomaly_score: float = Field(..., description="Reconstruction error (MSE)")
    is_anomalous: bool = Field(..., description="True if score > threshold")
    predicted_category: str = Field(..., description="Attack category or 'Normal'")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")


class BatchPredictionRequest(BaseModel):
    """Request body for batch prediction."""

    records: list[dict[str, float]] = Field(
        ..., description="List of feature dictionaries"
    )


class BatchPredictionResponse(BaseModel):
    """Response for batch prediction."""

    results: list[PredictionResponse]
    total: int
    anomalous_count: int


class DashboardStats(BaseModel):
    """Aggregated stats for the live dashboard."""

    total_records: int
    anomaly_rate: float
    current_threshold: float
    category_distribution: dict[str, int]


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str
    model_loaded: bool
    threshold: float | None = None
