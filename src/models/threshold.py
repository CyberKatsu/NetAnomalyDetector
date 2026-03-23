"""Anomaly threshold computation and persistence.

Design decision – 95th-percentile threshold:
We define the anomaly threshold as the 95th percentile of the
reconstruction error computed on the *validation* set of **benign**
traffic.  This means:

1.  ~5 % of truly benign flows will be flagged as anomalous (false
    positive rate ≈ 5 %).  This is an acceptable trade-off for a
    security monitoring tool where missing an attack (false negative)
    is more costly than a false alarm.

2.  The threshold is data-driven — it adapts to the specific feature
    distribution of the training data rather than relying on an
    arbitrary constant.

3.  Storing the threshold as a simple JSON file alongside the
    SavedModel keeps it versioned together with the model artefacts.
    At startup the API loads both in tandem.

Alternative approaches (Z-score, MAD, learned threshold) were
considered but the percentile method is the most transparent and
easiest to explain to stakeholders — a key factor for a portfolio
project.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from src.config import ANOMALY_PERCENTILE, THRESHOLD_PATH

logger = logging.getLogger(__name__)


def compute_threshold(
    reconstruction_errors: np.ndarray,
    percentile: float = ANOMALY_PERCENTILE,
) -> float:
    """Compute the anomaly threshold from reconstruction errors.

    Parameters
    ----------
    reconstruction_errors:
        1-D array of MSE values from the validation set (benign only).
    percentile:
        Percentile value for the threshold (default 95).

    Returns
    -------
    float
        The threshold above which a flow is classified as anomalous.
    """
    threshold = float(np.percentile(reconstruction_errors, percentile))
    logger.info(
        "Threshold at %.1f-th percentile: %.6f  (min=%.6f, max=%.6f, mean=%.6f)",
        percentile,
        threshold,
        reconstruction_errors.min(),
        reconstruction_errors.max(),
        reconstruction_errors.mean(),
    )
    return threshold


def save_threshold(threshold: float, path: Path | None = None) -> None:
    """Write the threshold value and metadata to a JSON file."""
    path = path or THRESHOLD_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "threshold": threshold,
        "percentile": ANOMALY_PERCENTILE,
        "description": (
            f"Reconstruction error above this value (the {ANOMALY_PERCENTILE}-th "
            "percentile of benign validation traffic) is considered anomalous."
        ),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Threshold saved to %s", path)


def load_threshold(path: Path | None = None) -> float:
    """Load a previously computed threshold."""
    path = path or THRESHOLD_PATH
    with open(path) as f:
        data = json.load(f)
    threshold = float(data["threshold"])
    logger.info("Threshold loaded: %.6f", threshold)
    return threshold
