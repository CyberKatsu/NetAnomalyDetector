"""Tests for FastAPI API endpoints."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.api.app import create_app
from src.api.routes import set_bundle
from src.config import API_KEY
from src.models.autoencoder import build_autoencoder
from src.models.classifier import build_classifier
from src.serving.predictor import ModelBundle


@pytest.fixture(autouse=True)
def _inject_mock_bundle():
    """Inject a mock model bundle into the API for all tests."""
    input_dim = 5
    autoencoder = build_autoencoder(input_dim=input_dim, encoding_dim=3)
    classifier = build_classifier(input_dim=input_dim + 1, num_classes=3)

    scaler = StandardScaler()
    scaler.fit(np.random.randn(50, input_dim))

    le = LabelEncoder()
    le.fit(["Normal", "DoS", "DDoS"])

    bundle = ModelBundle(
        autoencoder=autoencoder,
        classifier=classifier,
        scaler=scaler,
        threshold=0.5,
        feature_columns=[f"feat_{i}" for i in range(input_dim)],
        label_encoder=le,
    )
    set_bundle(bundle)
    yield
    set_bundle(None)  # type: ignore[arg-type]


@pytest.fixture()
def client():
    """Create a test client that bypasses the lifespan (bundle already set)."""
    app = create_app()

    # Override the DB session dependency to avoid needing Postgres.
    async def _mock_session():
        mock = AsyncMock()
        mock.commit = AsyncMock()
        mock.add = lambda x: None
        yield mock

    from src.database.models import get_session

    app.dependency_overrides[get_session] = _mock_session
    return TestClient(app, raise_server_exceptions=False)


class TestHealthEndpoint:
    def test_health_returns_ok(self, client: TestClient):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["threshold"] is not None


class TestPredictEndpoint:
    def test_predict_returns_valid_response(self, client: TestClient):
        resp = client.post(
            "/api/v1/predict",
            json={"features": {"feat_0": 1.0, "feat_1": 2.0}},
            headers={"X-API-Key": API_KEY},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "anomaly_score" in data
        assert "is_anomalous" in data
        assert "predicted_category" in data
        assert "confidence" in data

    def test_predict_empty_features(self, client: TestClient):
        resp = client.post(
            "/api/v1/predict",
            json={"features": {}},
            headers={"X-API-Key": API_KEY},
        )
        assert resp.status_code == 200

    def test_predict_invalid_body(self, client: TestClient):
        resp = client.post(
            "/api/v1/predict",
            json={"bad": "input"},
            headers={"X-API-Key": API_KEY},
        )
        assert resp.status_code == 422

    def test_predict_rejects_missing_api_key(self, client: TestClient):
        resp = client.post("/api/v1/predict", json={"features": {"feat_0": 1.0}})
        assert resp.status_code == 401


class TestBatchEndpoint:
    def test_batch_returns_results(self, client: TestClient):
        records = [{"feat_0": float(i)} for i in range(5)]
        resp = client.post(
            "/api/v1/predict/batch",
            json={"records": records},
            headers={"X-API-Key": API_KEY},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 5
        assert len(data["results"]) == 5
