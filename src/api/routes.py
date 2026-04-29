"""FastAPI route definitions.

The router is kept separate from the app factory so it can be tested
independently and mounted into the Reflex backend or run standalone.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, Request, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    DashboardStats,
    FlowFeatures,
    HealthResponse,
    PredictionResponse,
)
from src.config import (
    API_KEY,
    API_MAX_BATCH_RECORDS,
    API_MAX_CSV_BYTES,
    API_MAX_RECENT_LIMIT,
    API_RATE_LIMIT_PER_MINUTE,
    STORE_RAW_FEATURES,
)
from src.database.models import FlowRecord, get_session
from src.serving.predictor import ModelBundle, predict_batch, predict_single

logger = logging.getLogger(__name__)

router = APIRouter(tags=["predictions"])

# The model bundle is injected via the app's state at startup (see app.py).
_bundle: ModelBundle | None = None
_rate_limits: dict[str, deque[float]] = defaultdict(deque)


def set_bundle(bundle: ModelBundle) -> None:
    """Called once at application startup to inject the loaded models."""
    global _bundle
    _bundle = bundle


def get_bundle() -> ModelBundle:
    """Dependency that provides the model bundle to route handlers."""
    if _bundle is None:
        raise RuntimeError("Model bundle not loaded — is the server initialised?")
    return _bundle


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Require clients to send the configured API key."""
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


def enforce_rate_limit(request: Request) -> None:
    """Simple in-memory fixed-window rate limiter."""
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window_start = now - 60
    calls = _rate_limits[client_ip]

    while calls and calls[0] < window_start:
        calls.popleft()

    if len(calls) >= API_RATE_LIMIT_PER_MINUTE:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again later.",
        )
    calls.append(now)


def _serialise_features(features: dict[str, float]) -> str:
    """Avoid storing raw input unless explicitly enabled."""
    if STORE_RAW_FEATURES:
        return json.dumps(features)
    return "{}"


# ── Health ────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health():
    loaded = _bundle is not None
    return HealthResponse(
        status="ok" if loaded else "models_not_loaded",
        model_loaded=loaded,
        threshold=_bundle.threshold if loaded else None,
    )


# ── Single prediction ────────────────────────────────────────────────

@router.post("/predict", response_model=PredictionResponse)
async def predict(
    body: FlowFeatures,
    bundle: Annotated[ModelBundle, Depends(get_bundle)],
    session: Annotated[AsyncSession, Depends(get_session)],
    _: Annotated[None, Depends(require_api_key)],
    __: Annotated[None, Depends(enforce_rate_limit)],
):
    result = predict_single(bundle, body.features)

    # Persist to Postgres.
    record = FlowRecord(
        raw_features=_serialise_features(body.features),
        anomaly_score=result.anomaly_score,
        is_anomalous=result.is_anomalous,
        predicted_category=result.predicted_category,
        confidence=result.confidence,
    )
    session.add(record)
    await session.commit()

    return PredictionResponse(
        anomaly_score=result.anomaly_score,
        is_anomalous=result.is_anomalous,
        predicted_category=result.predicted_category,
        confidence=result.confidence,
    )


# ── Batch prediction (JSON body) ─────────────────────────────────────

@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_endpoint(
    body: BatchPredictionRequest,
    bundle: Annotated[ModelBundle, Depends(get_bundle)],
    session: Annotated[AsyncSession, Depends(get_session)],
    _: Annotated[None, Depends(require_api_key)],
    __: Annotated[None, Depends(enforce_rate_limit)],
):
    if len(body.records) > API_MAX_BATCH_RECORDS:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Batch too large. Max records is {API_MAX_BATCH_RECORDS}.",
        )
    results = predict_batch(bundle, body.records)

    # Persist all records.
    for rec_features, res in zip(body.records, results):
        record = FlowRecord(
            raw_features=_serialise_features(rec_features),
            anomaly_score=res.anomaly_score,
            is_anomalous=res.is_anomalous,
            predicted_category=res.predicted_category,
            confidence=res.confidence,
        )
        session.add(record)
    await session.commit()

    anomalous_count = sum(1 for r in results if r.is_anomalous)
    return BatchPredictionResponse(
        results=[
            PredictionResponse(
                anomaly_score=r.anomaly_score,
                is_anomalous=r.is_anomalous,
                predicted_category=r.predicted_category,
                confidence=r.confidence,
            )
            for r in results
        ],
        total=len(results),
        anomalous_count=anomalous_count,
    )


# ── Batch prediction (CSV upload) ────────────────────────────────────

@router.post("/predict/csv", response_model=BatchPredictionResponse)
async def predict_csv_upload(
    file: UploadFile = File(...),
    bundle: ModelBundle = Depends(get_bundle),
    session: AsyncSession = Depends(get_session),
    _: None = Depends(require_api_key),
    __: None = Depends(enforce_rate_limit),
):
    """Accept a CSV file where each row is a flow record."""
    raw_content = await file.read()
    if len(raw_content) > API_MAX_CSV_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"CSV file too large. Max bytes is {API_MAX_CSV_BYTES}.",
        )
    try:
        content = raw_content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV must be UTF-8 encoded.",
        ) from exc
    reader = csv.DictReader(io.StringIO(content))
    records = []
    for row in reader:
        features = {}
        for k, v in row.items():
            try:
                features[k.strip()] = float(v)
            except (ValueError, TypeError):
                continue
        records.append(features)
        if len(records) > API_MAX_BATCH_RECORDS:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"CSV has too many rows. Max rows is {API_MAX_BATCH_RECORDS}.",
            )

    results = predict_batch(bundle, records)

    for rec_features, res in zip(records, results):
        record = FlowRecord(
            raw_features=_serialise_features(rec_features),
            anomaly_score=res.anomaly_score,
            is_anomalous=res.is_anomalous,
            predicted_category=res.predicted_category,
            confidence=res.confidence,
        )
        session.add(record)
    await session.commit()

    anomalous_count = sum(1 for r in results if r.is_anomalous)
    return BatchPredictionResponse(
        results=[
            PredictionResponse(
                anomaly_score=r.anomaly_score,
                is_anomalous=r.is_anomalous,
                predicted_category=r.predicted_category,
                confidence=r.confidence,
            )
            for r in results
        ],
        total=len(results),
        anomalous_count=anomalous_count,
    )


# ── Dashboard stats ──────────────────────────────────────────────────

@router.get("/dashboard/stats", response_model=DashboardStats)
async def dashboard_stats(
    bundle: Annotated[ModelBundle, Depends(get_bundle)],
    session: Annotated[AsyncSession, Depends(get_session)],
    _: Annotated[None, Depends(require_api_key)],
    __: Annotated[None, Depends(enforce_rate_limit)],
):
    """Aggregated statistics for the live dashboard."""
    total_q = await session.execute(select(func.count(FlowRecord.id)))
    total = total_q.scalar() or 0

    anomalous_q = await session.execute(
        select(func.count(FlowRecord.id)).where(FlowRecord.is_anomalous.is_(True))
    )
    anomalous = anomalous_q.scalar() or 0

    rate = anomalous / total if total > 0 else 0.0

    # Category distribution.
    cat_q = await session.execute(
        select(FlowRecord.predicted_category, func.count(FlowRecord.id))
        .group_by(FlowRecord.predicted_category)
    )
    distribution = {row[0]: row[1] for row in cat_q.all()}

    return DashboardStats(
        total_records=total,
        anomaly_rate=round(rate, 4),
        current_threshold=bundle.threshold,
        category_distribution=distribution,
    )


# ── Recent records (for frontend table) ──────────────────────────────

@router.get("/dashboard/recent")
async def recent_records(
    _: Annotated[None, Depends(require_api_key)],
    __: Annotated[None, Depends(enforce_rate_limit)],
    session: Annotated[AsyncSession, Depends(get_session)],
    limit: Annotated[int, Query()] = 50,
):
    """Return the most recent flow records for the results table."""
    safe_limit = max(1, min(limit, API_MAX_RECENT_LIMIT))
    q = await session.execute(
        select(FlowRecord)
        .order_by(FlowRecord.created_at.desc())
        .limit(safe_limit)
    )
    rows = q.scalars().all()
    return [
        {
            "id": str(r.id),
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "anomaly_score": r.anomaly_score,
            "is_anomalous": r.is_anomalous,
            "predicted_category": r.predicted_category,
            "confidence": r.confidence,
        }
        for r in rows
    ]
