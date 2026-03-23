"""Tests for model architectures and threshold computation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.models.autoencoder import build_autoencoder, compute_reconstruction_error
from src.models.threshold import compute_threshold, load_threshold, save_threshold
from src.models.classifier import build_classifier


# ── Autoencoder ───────────────────────────────────────────────────────

class TestAutoencoder:
    def test_builds_with_correct_shapes(self):
        model = build_autoencoder(input_dim=20, encoding_dim=8)
        assert model.input_shape == (None, 20)
        assert model.output_shape == (None, 20)

    def test_forward_pass(self):
        model = build_autoencoder(input_dim=10, encoding_dim=4)
        X = np.random.randn(5, 10).astype(np.float32)
        out = model(X, training=False)
        assert out.shape == (5, 10)

    def test_reconstruction_error_shape(self):
        model = build_autoencoder(input_dim=10, encoding_dim=4)
        X = np.random.randn(8, 10).astype(np.float32)
        errors = compute_reconstruction_error(model, X)
        assert errors.shape == (8,)
        assert all(e >= 0 for e in errors.numpy())

    def test_training_reduces_loss(self):
        """Verify that a few epochs of training decrease the loss."""
        model = build_autoencoder(input_dim=10, encoding_dim=4)
        X = np.random.randn(100, 10).astype(np.float32)
        history = model.fit(X, X, epochs=5, batch_size=32, verbose=0)
        assert history.history["loss"][-1] < history.history["loss"][0]


# ── Threshold ─────────────────────────────────────────────────────────

class TestThreshold:
    def test_compute_at_95th_percentile(self):
        errors = np.arange(100, dtype=np.float64)
        threshold = compute_threshold(errors, percentile=95)
        assert 94 <= threshold <= 96  # 95th percentile of 0..99

    def test_save_and_load(self, tmp_path: Path):
        path = tmp_path / "thresh.json"
        save_threshold(0.1234, path)
        loaded = load_threshold(path)
        assert abs(loaded - 0.1234) < 1e-6

    def test_saved_json_contains_metadata(self, tmp_path: Path):
        path = tmp_path / "thresh.json"
        save_threshold(0.5, path)
        with open(path) as f:
            data = json.load(f)
        assert "threshold" in data
        assert "percentile" in data
        assert "description" in data


# ── Classifier ────────────────────────────────────────────────────────

class TestClassifier:
    def test_builds_with_correct_shapes(self):
        model = build_classifier(input_dim=25, num_classes=8)
        assert model.input_shape == (None, 25)
        assert model.output_shape == (None, 8)

    def test_output_sums_to_one(self):
        model = build_classifier(input_dim=15, num_classes=5)
        X = np.random.randn(10, 15).astype(np.float32)
        probs = model(X, training=False).numpy()
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_forward_pass(self):
        model = build_classifier(input_dim=20, num_classes=6)
        X = np.random.randn(3, 20).astype(np.float32)
        out = model(X, training=False)
        assert out.shape == (3, 6)
