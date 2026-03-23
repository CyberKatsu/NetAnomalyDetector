"""Secondary multi-class classifier for attack categorisation.

Design decision – two-model pipeline:

1.  **Autoencoder** (unsupervised): trained only on benign traffic,
    produces a reconstruction error that serves as an anomaly score.

2.  **Classifier** (supervised): trained on *all* traffic (benign +
    attacks) using the reconstruction error as a feature alongside
    the original scaled features.  When the autoencoder flags a flow
    as anomalous, the classifier predicts the attack category.

Why not a single model?
* The autoencoder gives a principled, threshold-based anomaly signal
  that works even for attack types not seen during training (zero-day
  potential — any flow that doesn't "look normal" will have high error).
* The classifier provides *explainability*: once we know something is
  anomalous, we can tell the analyst *what kind* of attack it likely is.
* Keeping them separate means we can retrain the classifier on new
  attack categories without touching the autoencoder's notion of
  "normal".

Architecture: a small feed-forward network — the classification task
is relatively easy once the autoencoder features are available.
"""

from __future__ import annotations

import joblib
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers

from src.config import CLASSIFIER_LEARNING_RATE, LABEL_ENCODER_PATH


def build_classifier(
    input_dim: int,
    num_classes: int,
    learning_rate: float = CLASSIFIER_LEARNING_RATE,
) -> keras.Model:
    """Build a multi-class feed-forward classifier.

    Parameters
    ----------
    input_dim:
        Number of input features (original features + reconstruction error).
    num_classes:
        Number of attack categories (including "Normal").
    learning_rate:
        Adam optimiser learning rate.

    Returns
    -------
    keras.Model
        Compiled classifier.
    """
    inputs = keras.Input(shape=(input_dim,), name="classifier_input")

    x = layers.Dense(128, name="clf_dense_1")(inputs)
    x = layers.BatchNormalization(name="clf_bn_1")(x)
    x = layers.ReLU(name="clf_relu_1")(x)
    x = layers.Dropout(0.3, name="clf_drop_1")(x)

    x = layers.Dense(64, name="clf_dense_2")(x)
    x = layers.BatchNormalization(name="clf_bn_2")(x)
    x = layers.ReLU(name="clf_relu_2")(x)
    x = layers.Dropout(0.3, name="clf_drop_2")(x)

    x = layers.Dense(32, name="clf_dense_3")(x)
    x = layers.BatchNormalization(name="clf_bn_3")(x)
    x = layers.ReLU(name="clf_relu_3")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="category")(x)

    model = keras.Model(inputs, outputs, name="attack_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fit_label_encoder(labels: np.ndarray) -> LabelEncoder:
    """Fit a ``LabelEncoder`` on the attack category labels."""
    le = LabelEncoder()
    le.fit(labels)
    return le


def save_label_encoder(le: LabelEncoder) -> None:
    """Persist the label encoder."""
    LABEL_ENCODER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(le, LABEL_ENCODER_PATH)


def load_label_encoder() -> LabelEncoder:
    """Load a previously fitted label encoder."""
    return joblib.load(LABEL_ENCODER_PATH)
