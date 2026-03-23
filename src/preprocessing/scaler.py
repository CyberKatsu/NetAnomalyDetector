"""StandardScaler wrapper with serialisation.

Design decision – scaler consistency between training and inference:
The scaler is fitted *only* on the training split's benign traffic.
At inference time the same fitted scaler is loaded and applied to
incoming records.  This prevents data leakage (the scaler never sees
test or attack traffic distributions during fitting) and ensures the
reconstruction error is measured in the same feature space the
autoencoder was trained on.

We use ``joblib`` rather than ``pickle`` for serialisation because it
is optimised for NumPy arrays — the internal ``mean_`` and ``scale_``
arrays serialise more compactly and load faster.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import SCALER_PATH

logger = logging.getLogger(__name__)


def fit_scaler(X_train: pd.DataFrame | np.ndarray) -> StandardScaler:
    """Fit a ``StandardScaler`` on the training data.

    Parameters
    ----------
    X_train:
        Training feature matrix (benign traffic only).

    Returns
    -------
    StandardScaler
        Fitted scaler instance.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    logger.info(
        "Scaler fitted on %d samples × %d features",
        X_train.shape[0],
        X_train.shape[1],
    )
    return scaler


def save_scaler(scaler: StandardScaler, path: Path | None = None) -> None:
    """Persist the fitted scaler to disk."""
    path = path or SCALER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
    logger.info("Scaler saved to %s", path)


def load_scaler(path: Path | None = None) -> StandardScaler:
    """Load a previously fitted scaler."""
    path = path or SCALER_PATH
    scaler: StandardScaler = joblib.load(path)
    logger.info("Scaler loaded from %s", path)
    return scaler


def transform(
    scaler: StandardScaler,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Apply the fitted scaler to new data.

    Returns
    -------
    np.ndarray
        Scaled feature matrix.
    """
    return scaler.transform(X).astype(np.float32)
