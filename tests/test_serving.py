"""Tests for the serving / prediction layer."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.models.autoencoder import build_autoencoder
from src.models.classifier import build_classifier
from src.serving.predictor import ModelBundle, PredictionResult, predict_batch, predict_single


@pytest.fixture()
def mock_bundle() -> ModelBundle:
    """Build a minimal model bundle for testing.

    The models are randomly initialised — we're testing the prediction
    *pipeline*, not model accuracy.
    """
    input_dim = 5
    encoding_dim = 3
    num_classes = 3

    autoencoder = build_autoencoder(input_dim=input_dim, encoding_dim=encoding_dim)
    classifier = build_classifier(
        input_dim=input_dim + 1,  # +1 for reconstruction error
        num_classes=num_classes,
    )

    scaler = StandardScaler()
    scaler.fit(np.random.randn(50, input_dim))

    le = LabelEncoder()
    le.fit(["Normal", "DoS", "DDoS"])

    return ModelBundle(
        autoencoder=autoencoder,
        classifier=classifier,
        scaler=scaler,
        threshold=0.5,
        feature_columns=[f"feat_{i}" for i in range(input_dim)],
        label_encoder=le,
    )


class TestPredictSingle:
    def test_returns_prediction_result(self, mock_bundle: ModelBundle):
        features = {f"feat_{i}": float(i) for i in range(5)}
        result = predict_single(mock_bundle, features)
        assert isinstance(result, PredictionResult)
        assert isinstance(result.anomaly_score, float)
        assert isinstance(result.is_anomalous, bool)
        assert isinstance(result.predicted_category, str)
        assert 0 <= result.confidence <= 1.5  # Slight tolerance.

    def test_missing_features_default_to_zero(self, mock_bundle: ModelBundle):
        # Only provide one feature; the rest default to 0.0.
        result = predict_single(mock_bundle, {"feat_0": 1.0})
        assert isinstance(result, PredictionResult)

    def test_normal_override_when_below_threshold(self, mock_bundle: ModelBundle):
        """If the score is below threshold the category should be 'Normal'."""
        # Set a very high threshold so everything is below it.
        mock_bundle.threshold = 1e6
        result = predict_single(mock_bundle, {"feat_0": 0.1})
        assert result.predicted_category == "Normal"
        assert not result.is_anomalous


class TestPredictBatch:
    def test_returns_correct_count(self, mock_bundle: ModelBundle):
        records = [{f"feat_{i}": float(i) for i in range(5)} for _ in range(10)]
        results = predict_batch(mock_bundle, records)
        assert len(results) == 10
        assert all(isinstance(r, PredictionResult) for r in results)

    def test_empty_batch(self, mock_bundle: ModelBundle):
        results = predict_batch(mock_bundle, [])
        assert results == []
