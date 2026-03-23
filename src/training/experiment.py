"""MLflow experiment tracking utilities.

Wraps MLflow setup so the training scripts stay clean.  All parameters,
metrics, and artefacts are logged under one experiment named
``NetAnomalyDetector``.
"""

from __future__ import annotations

import logging

import mlflow

from src.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI

logger = logging.getLogger(__name__)


def init_mlflow() -> None:
    """Configure the MLflow tracking URI and experiment."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    logger.info(
        "MLflow tracking → %s  experiment=%s",
        MLFLOW_TRACKING_URI,
        MLFLOW_EXPERIMENT_NAME,
    )


def log_params(params: dict) -> None:
    """Log a dictionary of parameters to the active MLflow run."""
    mlflow.log_params(params)


def log_metrics(metrics: dict, step: int | None = None) -> None:
    """Log a dictionary of metrics to the active MLflow run."""
    mlflow.log_metrics(metrics, step=step)


def log_artifact(local_path: str) -> None:
    """Log a local file as an MLflow artefact."""
    mlflow.log_artifact(local_path)
