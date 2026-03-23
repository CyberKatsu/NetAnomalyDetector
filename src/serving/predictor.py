"""Model serving layer — loads artefacts and exposes prediction logic.

Design decision – eager loading at startup:
All model artefacts (autoencoder, classifier, scaler, threshold,
feature columns, label encoder) are loaded once when the FastAPI
application starts.  This avoids per-request I/O and keeps inference
latency low (~2–5 ms on CPU for a single record).

The ``ModelBundle`` dataclass groups every artefact into one object
so the API layer only depends on a single import.  This also makes
testing easier — you can construct a ``ModelBundle`` with mocks.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow import keras

from src.config import (
    AUTOENCODER_PATH,
    CLASSIFIER_PATH,
    FEATURE_COLUMNS_PATH,
    LABEL_ENCODER_PATH,
    SCALER_PATH,
    THRESHOLD_PATH,
)
from src.models.autoencoder import compute_reconstruction_error
from src.models.threshold import load_threshold
from src.preprocessing.scaler import load_scaler

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    """Container for all inference-time artefacts."""

    autoencoder: keras.Model
    classifier: keras.Model
    scaler: StandardScaler
    threshold: float
    feature_columns: list[str]
    label_encoder: LabelEncoder


def load_bundle() -> ModelBundle:
    """Load every artefact from ``models_store/`` into a ``ModelBundle``."""
    logger.info("Loading model bundle …")

    autoencoder = keras.models.load_model(str(AUTOENCODER_PATH))
    classifier = keras.models.load_model(str(CLASSIFIER_PATH))
    scaler = load_scaler()
    threshold = load_threshold()

    with open(FEATURE_COLUMNS_PATH) as f:
        feature_columns = json.load(f)

    import joblib

    label_encoder: LabelEncoder = joblib.load(LABEL_ENCODER_PATH)

    bundle = ModelBundle(
        autoencoder=autoencoder,
        classifier=classifier,
        scaler=scaler,
        threshold=threshold,
        feature_columns=feature_columns,
        label_encoder=label_encoder,
    )
    logger.info(
        "Bundle loaded: %d features, threshold=%.6f, %d classes",
        len(feature_columns),
        threshold,
        len(label_encoder.classes_),
    )
    return bundle


@dataclass
class PredictionResult:
    """Structured result for a single flow prediction."""

    anomaly_score: float
    is_anomalous: bool
    predicted_category: str
    confidence: float


def predict_single(bundle: ModelBundle, features: dict[str, float]) -> PredictionResult:
    """Score a single network flow record.

    Parameters
    ----------
    bundle:
        Loaded model artefacts.
    features:
        Dictionary mapping feature names to their float values.
        Missing features are filled with 0.0 (safe because the scaler
        will centre them near the mean).

    Returns
    -------
    PredictionResult
        Anomaly score, flag, predicted category, and confidence.
    """
    # Build a feature vector in the correct column order.
    row = np.array(
        [[features.get(col, 0.0) for col in bundle.feature_columns]],
        dtype=np.float32,
    )

    # Scale.
    row_scaled = bundle.scaler.transform(row).astype(np.float32)

    # Reconstruction error → anomaly score.
    recon_error = compute_reconstruction_error(bundle.autoencoder, row_scaled)
    anomaly_score = float(recon_error.numpy()[0])

    is_anomalous = anomaly_score > bundle.threshold

    # Classify attack category.
    augmented = np.hstack([row_scaled, [[anomaly_score]]])
    probs = bundle.classifier(augmented, training=False).numpy()[0]
    class_idx = int(np.argmax(probs))
    confidence = float(probs[class_idx])
    predicted_category = bundle.label_encoder.inverse_transform([class_idx])[0]

    # If not anomalous, override the category to "Normal" regardless of
    # the classifier's output — the autoencoder has the final say on
    # whether a flow is benign.
    if not is_anomalous:
        predicted_category = "Normal"
        confidence = 1.0 - (anomaly_score / bundle.threshold)

    return PredictionResult(
        anomaly_score=round(anomaly_score, 8),
        is_anomalous=is_anomalous,
        predicted_category=predicted_category,
        confidence=round(confidence, 4),
    )


def predict_batch(
    bundle: ModelBundle,
    records: list[dict[str, float]],
) -> list[PredictionResult]:
    """Score multiple records.  Vectorised for throughput."""
    if not records:
        return []

    rows = np.array(
        [[r.get(col, 0.0) for col in bundle.feature_columns] for r in records],
        dtype=np.float32,
    )

    rows_scaled = bundle.scaler.transform(rows).astype(np.float32)
    recon_errors = compute_reconstruction_error(bundle.autoencoder, rows_scaled).numpy()

    augmented = np.hstack([rows_scaled, recon_errors.reshape(-1, 1)])
    probs = bundle.classifier(augmented, training=False).numpy()

    results: list[PredictionResult] = []
    for i in range(len(records)):
        score = float(recon_errors[i])
        is_anom = score > bundle.threshold
        class_idx = int(np.argmax(probs[i]))
        conf = float(probs[i][class_idx])
        cat = bundle.label_encoder.inverse_transform([class_idx])[0]

        if not is_anom:
            cat = "Normal"
            conf = 1.0 - (score / bundle.threshold)

        results.append(
            PredictionResult(
                anomaly_score=round(score, 8),
                is_anomalous=is_anom,
                predicted_category=cat,
                confidence=round(conf, 4),
            )
        )
    return results
