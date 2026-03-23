"""Feature selection and engineering for network flow data.

Design decision: We only keep numeric columns and exclude identifier
fields.  CICIDS2017's 78 flow-level features are already well-engineered
by the CIC team (flow duration, packet counts, byte counts, IAT
statistics, flag counts, etc.).  Additional engineering is intentionally
minimal so the autoencoder learns from raw statistical flow properties.

We do, however, clip extreme outliers at the 99.9th percentile per
feature to prevent a handful of aberrant records from dominating the
StandardScaler's variance estimate.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS_PATH

logger = logging.getLogger(__name__)


def select_numeric_features(X: pd.DataFrame) -> pd.DataFrame:
    """Keep only numeric (int/float) columns, dropping any remaining
    object or categorical columns that slipped through."""
    numeric = X.select_dtypes(include=[np.number])
    dropped = set(X.columns) - set(numeric.columns)
    if dropped:
        logger.info("Dropped non-numeric columns: %s", dropped)
    return numeric


def clip_outliers(X: pd.DataFrame, percentile: float = 99.9) -> pd.DataFrame:
    """Clip each feature to its *percentile*-th value.

    This prevents extreme outliers from skewing the scaler.  The 99.9th
    percentile retains 99.9 % of the natural distribution while capping
    the occasional record with, e.g., a flow duration of 10⁹ µs.
    """
    upper = X.quantile(percentile / 100.0)
    return X.clip(upper=upper, axis=1)


def save_feature_columns(columns: list[str], path: Path | None = None) -> None:
    """Persist the ordered feature column list to JSON.

    At inference time we must ensure the incoming record is arranged in
    the exact column order the model was trained on.
    """
    path = path or FEATURE_COLUMNS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(columns, f, indent=2)
    logger.info("Saved %d feature columns to %s", len(columns), path)


def load_feature_columns(path: Path | None = None) -> list[str]:
    """Load the saved feature column order."""
    path = path or FEATURE_COLUMNS_PATH
    with open(path) as f:
        return json.load(f)
