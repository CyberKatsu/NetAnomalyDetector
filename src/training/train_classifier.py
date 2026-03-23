"""Train the secondary multi-class attack classifier.

This script assumes the autoencoder and scaler have already been trained
and saved.  The pipeline:

1.  Load dataset (full — benign + attack traffic).
2.  Preprocess identically to autoencoder training (same columns, same
    scaler).
3.  Run every record through the autoencoder to obtain its
    reconstruction error.
4.  Append the reconstruction error as an additional feature.
5.  Map raw CICIDS2017 labels to coarse attack categories.
6.  Train/test split (stratified by category).
7.  Train the classifier.
8.  Log metrics and save the model.

Design decision – using reconstruction error as a feature:
The autoencoder's reconstruction error is the single most discriminative
feature for the classifier because it encodes *how abnormal* a flow is
from the autoencoder's perspective.  Combined with the original scaled
features it gives the classifier both the anomaly signal and the raw
flow statistics to distinguish between, e.g., a DoS flood (high packet
rate) and a brute-force attempt (many short-lived connections).
"""

from __future__ import annotations

import logging

import mlflow
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (
    ATTACK_CATEGORY_MAP,
    CLASSIFIER_BATCH_SIZE,
    CLASSIFIER_EPOCHS,
    CLASSIFIER_PATH,
)
from src.models.autoencoder import compute_reconstruction_error
from src.models.classifier import (
    build_classifier,
    fit_label_encoder,
    save_label_encoder,
)
from src.preprocessing.features import (
    clip_outliers,
    load_feature_columns,
    select_numeric_features,
)
from src.preprocessing.loader import load_cicids, split_features_labels
from src.preprocessing.scaler import load_scaler, transform
from src.training.experiment import init_mlflow, log_metrics, log_params
from tensorflow import keras

logger = logging.getLogger(__name__)


def train_classifier() -> None:
    """Execute the classifier training pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    # ── 1. Load ───────────────────────────────────────────────────
    df = load_cicids()
    X, y = split_features_labels(df)

    # ── 2. Feature engineering (must match autoencoder pipeline) ──
    X = select_numeric_features(X)
    X = clip_outliers(X)

    # Ensure column order matches training.
    feature_cols = load_feature_columns()
    X = X[feature_cols]

    # ── 3. Scale with the already-fitted scaler ───────────────────
    scaler = load_scaler()
    X_scaled = transform(scaler, X)

    # ── 4. Compute reconstruction error via the saved autoencoder ─
    autoencoder = keras.models.load_model(
        str(CLASSIFIER_PATH.parent / "autoencoder")
    )
    recon_errors = compute_reconstruction_error(autoencoder, X_scaled).numpy()

    # Append reconstruction error as an extra column.
    X_augmented = np.hstack([X_scaled, recon_errors.reshape(-1, 1)])
    logger.info("Augmented feature matrix shape: %s", X_augmented.shape)

    # ── 5. Map labels to coarse categories ────────────────────────
    y_mapped = y.map(ATTACK_CATEGORY_MAP).fillna("Other")
    le = fit_label_encoder(y_mapped.values)
    save_label_encoder(le)
    y_encoded = le.transform(y_mapped.values)

    num_classes = len(le.classes_)
    logger.info("Attack categories (%d): %s", num_classes, list(le.classes_))

    # ── 6. Stratified train/test split ────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_augmented, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # ── 7. MLflow tracking ────────────────────────────────────────
    init_mlflow()

    with mlflow.start_run(run_name="classifier_training"):
        log_params(
            {
                "input_dim": X_augmented.shape[1],
                "num_classes": num_classes,
                "epochs": CLASSIFIER_EPOCHS,
                "batch_size": CLASSIFIER_BATCH_SIZE,
                "train_samples": X_train.shape[0],
                "test_samples": X_test.shape[0],
                "categories": str(list(le.classes_)),
            }
        )

        # ── 8. Build & train ──────────────────────────────────────
        model = build_classifier(
            input_dim=X_augmented.shape[1],
            num_classes=num_classes,
        )
        model.summary(print_fn=logger.info)

        history = model.fit(
            X_train,
            y_train,
            epochs=CLASSIFIER_EPOCHS,
            batch_size=CLASSIFIER_BATCH_SIZE,
            validation_data=(X_test, y_test),
            verbose=1,
        )

        # Evaluate on test set.
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

        log_metrics(
            {
                "train_loss": history.history["loss"][-1],
                "train_accuracy": history.history["accuracy"][-1],
                "val_loss": history.history["val_loss"][-1],
                "val_accuracy": history.history["val_accuracy"][-1],
                "test_loss": test_loss,
                "test_accuracy": test_acc,
            }
        )

        # ── 9. Save model ────────────────────────────────────────
        CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(CLASSIFIER_PATH))
        logger.info("Classifier saved to %s", CLASSIFIER_PATH)

        mlflow.log_artifact(str(CLASSIFIER_PATH))

    logger.info("✓ Classifier training complete.  Test accuracy: %.4f", test_acc)


if __name__ == "__main__":
    train_classifier()
