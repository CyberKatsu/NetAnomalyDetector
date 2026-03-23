"""Autoencoder architecture for unsupervised anomaly detection.

Design decision – why an autoencoder?
An autoencoder trained exclusively on *benign* network traffic learns
to reconstruct the statistical fingerprint of normal flows.  When an
attack flow is presented at inference time, the model cannot reconstruct
it well — the reconstruction error spikes.  This makes the approach
**unsupervised** with respect to attack traffic: we never need labelled
attacks during training, only a clean baseline.

Architecture choices:
* **Symmetric encoder–decoder** with a narrow bottleneck (default 16
  neurons).  The bottleneck forces the model to learn a compressed
  representation of normal traffic.
* **Batch normalisation** after every dense layer stabilises training
  on the heterogeneous CICIDS2017 feature scales (even after
  StandardScaler, some features have heavier tails than others).
* **Dropout (20 %)** in the encoder prevents co-adaptation and
  improves generalisation — we want the model to capture the *general*
  structure of benign traffic, not memorise individual flows.
* **Linear output activation** because the scaled features are
  zero-centred real numbers, not bounded to [0, 1].
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import AUTOENCODER_LEARNING_RATE, ENCODING_DIM


def build_autoencoder(
    input_dim: int,
    encoding_dim: int = ENCODING_DIM,
    learning_rate: float = AUTOENCODER_LEARNING_RATE,
) -> keras.Model:
    """Construct and compile the autoencoder.

    Parameters
    ----------
    input_dim:
        Number of input features (after preprocessing).
    encoding_dim:
        Size of the bottleneck layer.
    learning_rate:
        Adam optimiser learning rate.

    Returns
    -------
    keras.Model
        Compiled autoencoder ready for ``.fit()``.
    """
    # ── Encoder ───────────────────────────────────────────────────
    inputs = keras.Input(shape=(input_dim,), name="flow_features")
    x = layers.Dense(128, name="enc_dense_1")(inputs)
    x = layers.BatchNormalization(name="enc_bn_1")(x)
    x = layers.ReLU(name="enc_relu_1")(x)
    x = layers.Dropout(0.2, name="enc_drop_1")(x)

    x = layers.Dense(64, name="enc_dense_2")(x)
    x = layers.BatchNormalization(name="enc_bn_2")(x)
    x = layers.ReLU(name="enc_relu_2")(x)
    x = layers.Dropout(0.2, name="enc_drop_2")(x)

    x = layers.Dense(32, name="enc_dense_3")(x)
    x = layers.BatchNormalization(name="enc_bn_3")(x)
    x = layers.ReLU(name="enc_relu_3")(x)

    # Bottleneck
    encoded = layers.Dense(encoding_dim, name="bottleneck")(x)
    encoded = layers.BatchNormalization(name="bn_bottleneck")(encoded)
    encoded = layers.ReLU(name="relu_bottleneck")(encoded)

    # ── Decoder ───────────────────────────────────────────────────
    x = layers.Dense(32, name="dec_dense_1")(encoded)
    x = layers.BatchNormalization(name="dec_bn_1")(x)
    x = layers.ReLU(name="dec_relu_1")(x)

    x = layers.Dense(64, name="dec_dense_2")(x)
    x = layers.BatchNormalization(name="dec_bn_2")(x)
    x = layers.ReLU(name="dec_relu_2")(x)

    x = layers.Dense(128, name="dec_dense_3")(x)
    x = layers.BatchNormalization(name="dec_bn_3")(x)
    x = layers.ReLU(name="dec_relu_3")(x)

    # Linear output — scaled features are unbounded.
    decoded = layers.Dense(input_dim, activation="linear", name="reconstruction")(x)

    model = keras.Model(inputs, decoded, name="autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return model


def compute_reconstruction_error(
    model: keras.Model,
    X: tf.Tensor,
) -> tf.Tensor:
    """Compute per-sample mean squared reconstruction error.

    Returns
    -------
    tf.Tensor
        1-D tensor of shape ``(n_samples,)`` with the MSE per record.
    """
    reconstructed = model(X, training=False)
    mse = tf.reduce_mean(tf.square(X - reconstructed), axis=1)
    return mse
