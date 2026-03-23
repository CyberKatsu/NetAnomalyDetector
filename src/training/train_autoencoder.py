"""Train the autoencoder on benign CICIDS2017 traffic.

Pipeline:
1. Load & clean dataset.
2. Split features / labels.
3. Select only numeric features, clip outliers.
4. Filter to benign-only traffic for autoencoder training.
5. Train/validation split (90/10).
6. Fit scaler on training split; transform both splits.
7. Train autoencoder.
8. Compute reconstruction error on the validation split.
9. Derive anomaly threshold (95th percentile).
10. Save all artefacts; log everything to MLflow.
"""

from __future__ import annotations

import logging

import mlflow
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (
    AUTOENCODER_BATCH_SIZE,
    AUTOENCODER_EPOCHS,
    AUTOENCODER_PATH,
    AUTOENCODER_VALIDATION_SPLIT,
    BENIGN_LABEL,
    ENCODING_DIM,
)
from src.models.autoencoder import build_autoencoder, compute_reconstruction_error
from src.models.threshold import compute_threshold, save_threshold
from src.preprocessing.features import (
    clip_outliers,
    save_feature_columns,
    select_numeric_features,
)
from src.preprocessing.loader import load_cicids, split_features_labels
from src.preprocessing.scaler import fit_scaler, save_scaler, transform
from src.training.experiment import init_mlflow, log_metrics, log_params

logger = logging.getLogger(__name__)


def train_autoencoder() -> None:
    """Execute the full autoencoder training pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    # ── 1. Load ───────────────────────────────────────────────────
    df = load_cicids()
    X, y = split_features_labels(df)

    # ── 2. Feature engineering ────────────────────────────────────
    X = select_numeric_features(X)
    X = clip_outliers(X)
    save_feature_columns(list(X.columns))

    # ── 3. Benign-only subset ─────────────────────────────────────
    benign_mask = y == BENIGN_LABEL
    X_benign = X[benign_mask]
    logger.info(
        "Benign samples: %d / %d total (%.1f %%)",
        len(X_benign),
        len(X),
        100 * len(X_benign) / len(X),
    )

    # ── 4. Train / validation split ───────────────────────────────
    X_train, X_val = train_test_split(
        X_benign,
        test_size=AUTOENCODER_VALIDATION_SPLIT,
        random_state=42,
    )

    # ── 5. Fit scaler on training split only ──────────────────────
    scaler = fit_scaler(X_train)
    save_scaler(scaler)

    X_train_scaled = transform(scaler, X_train)
    X_val_scaled = transform(scaler, X_val)

    input_dim = X_train_scaled.shape[1]

    # ── 6. MLflow tracking ────────────────────────────────────────
    init_mlflow()

    with mlflow.start_run(run_name="autoencoder_training"):
        log_params(
            {
                "input_dim": input_dim,
                "encoding_dim": ENCODING_DIM,
                "epochs": AUTOENCODER_EPOCHS,
                "batch_size": AUTOENCODER_BATCH_SIZE,
                "benign_train_samples": X_train_scaled.shape[0],
                "benign_val_samples": X_val_scaled.shape[0],
            }
        )

        # ── 7. Build & train ──────────────────────────────────────
        model = build_autoencoder(input_dim=input_dim)
        model.summary(print_fn=logger.info)

        history = model.fit(
            X_train_scaled,
            X_train_scaled,  # autoencoder target = input
            epochs=AUTOENCODER_EPOCHS,
            batch_size=AUTOENCODER_BATCH_SIZE,
            validation_data=(X_val_scaled, X_val_scaled),
            verbose=1,
        )

        # Log final training metrics.
        log_metrics(
            {
                "train_loss": history.history["loss"][-1],
                "val_loss": history.history["val_loss"][-1],
            }
        )

        # ── 8. Compute threshold ──────────────────────────────────
        val_errors = compute_reconstruction_error(model, X_val_scaled).numpy()
        threshold = compute_threshold(val_errors)
        save_threshold(threshold)

        log_metrics(
            {
                "threshold": threshold,
                "val_error_mean": float(np.mean(val_errors)),
                "val_error_std": float(np.std(val_errors)),
            }
        )

        # ── 9. Save model ────────────────────────────────────────
        AUTOENCODER_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(AUTOENCODER_PATH))
        logger.info("Autoencoder saved to %s", AUTOENCODER_PATH)

        # Log artefacts to MLflow.
        mlflow.log_artifact(str(AUTOENCODER_PATH))
        mlflow.log_artifact(str(AUTOENCODER_PATH.parent / "scaler.joblib"))
        mlflow.log_artifact(str(AUTOENCODER_PATH.parent / "threshold.json"))

    logger.info("✓ Autoencoder training complete.")


if __name__ == "__main__":
    train_autoencoder()
