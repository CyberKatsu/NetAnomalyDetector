"""Tests for the preprocessing pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.features import (
    clip_outliers,
    load_feature_columns,
    save_feature_columns,
    select_numeric_features,
)
from src.preprocessing.loader import split_features_labels
from src.preprocessing.scaler import fit_scaler, load_scaler, save_scaler, transform


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """Create a minimal DataFrame mimicking CICIDS2017 structure."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame(
        {
            "Flow ID": [f"id_{i}" for i in range(n)],
            "Source IP": ["192.168.1.1"] * n,
            "Destination IP": ["10.0.0.1"] * n,
            "Source Port": np.random.randint(1024, 65535, n),
            "Destination Port": np.random.randint(1, 1024, n),
            "Protocol": [6] * n,
            "Timestamp": pd.date_range("2017-07-03", periods=n, freq="s"),
            "Flow Duration": np.random.exponential(50000, n),
            "Total Fwd Packets": np.random.poisson(5, n).astype(float),
            "Total Backward Packets": np.random.poisson(3, n).astype(float),
            "Flow Bytes/s": np.random.exponential(10000, n),
            "Flow Packets/s": np.random.exponential(200, n),
            "Label": ["BENIGN"] * 180 + ["DoS Hulk"] * 20,
        }
    )


# ── split_features_labels ────────────────────────────────────────────

class TestSplitFeaturesLabels:
    def test_returns_correct_shapes(self, sample_df: pd.DataFrame):
        X, y = split_features_labels(sample_df)
        assert len(X) == len(y) == 200
        assert "Label" not in X.columns
        assert "Flow ID" not in X.columns

    def test_label_values_preserved(self, sample_df: pd.DataFrame):
        _, y = split_features_labels(sample_df)
        assert (y == "BENIGN").sum() == 180
        assert (y == "DoS Hulk").sum() == 20


# ── select_numeric_features ──────────────────────────────────────────

class TestSelectNumericFeatures:
    def test_drops_non_numeric(self, sample_df: pd.DataFrame):
        X, _ = split_features_labels(sample_df)
        X_num = select_numeric_features(X)
        for col in X_num.columns:
            assert np.issubdtype(X_num[col].dtype, np.number)


# ── clip_outliers ─────────────────────────────────────────────────────

class TestClipOutliers:
    def test_clips_extreme_values(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 1000]})
        clipped = clip_outliers(df, percentile=99.0)
        assert clipped["a"].max() < 1000


# ── Scaler ────────────────────────────────────────────────────────────

class TestScaler:
    def test_fit_and_transform(self):
        X = np.random.randn(100, 5).astype(np.float64)
        scaler = fit_scaler(X)
        transformed = transform(scaler, X)
        # After scaling, mean ≈ 0 and std ≈ 1.
        assert np.abs(transformed.mean(axis=0)).max() < 0.1
        assert np.abs(transformed.std(axis=0) - 1).max() < 0.2

    def test_save_and_load(self, tmp_path: Path):
        X = np.random.randn(50, 3).astype(np.float64)
        scaler = fit_scaler(X)
        path = tmp_path / "test_scaler.joblib"
        save_scaler(scaler, path)
        loaded = load_scaler(path)
        np.testing.assert_array_almost_equal(scaler.mean_, loaded.mean_)


# ── Feature columns persistence ──────────────────────────────────────

class TestFeatureColumns:
    def test_save_and_load(self, tmp_path: Path):
        cols = ["col_a", "col_b", "col_c"]
        path = tmp_path / "test_cols.json"
        save_feature_columns(cols, path)
        loaded = load_feature_columns(path)
        assert loaded == cols
