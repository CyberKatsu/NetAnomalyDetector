"""Centralised configuration for NetAnomalyDetector.

Every tunable value lives here so that training scripts, the API, and
the frontend all share one source of truth.  Values can be overridden
with environment variables prefixed ``NAD_`` (e.g. ``NAD_DB_URL``).
"""

from __future__ import annotations

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models_store"

# ── Dataset ───────────────────────────────────────────────────────────
# CICIDS2017 CSV files should be placed under DATA_DIR.
# The loader concatenates every CSV it finds in this directory.
CICIDS_DIR = DATA_DIR / "cicids2017"

# ── Feature engineering ───────────────────────────────────────────────
# Columns to drop before training (identifiers, timestamps, label column).
DROP_COLUMNS: list[str] = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
    "Protocol",
]
LABEL_COLUMN: str = "Label"

# Label value that represents normal / benign traffic.
BENIGN_LABEL: str = "BENIGN"

# ── Autoencoder ───────────────────────────────────────────────────────
ENCODING_DIM: int = int(os.getenv("NAD_ENCODING_DIM", "16"))
AUTOENCODER_EPOCHS: int = int(os.getenv("NAD_AE_EPOCHS", "50"))
AUTOENCODER_BATCH_SIZE: int = int(os.getenv("NAD_AE_BATCH", "256"))
AUTOENCODER_VALIDATION_SPLIT: float = 0.1
AUTOENCODER_LEARNING_RATE: float = 1e-3

# ── Threshold ─────────────────────────────────────────────────────────
# Percentile of reconstruction‐error on validation *benign* traffic
# that defines the anomaly boundary.
ANOMALY_PERCENTILE: float = float(os.getenv("NAD_ANOMALY_PCTILE", "95"))

# ── Classifier ────────────────────────────────────────────────────────
CLASSIFIER_EPOCHS: int = int(os.getenv("NAD_CLF_EPOCHS", "30"))
CLASSIFIER_BATCH_SIZE: int = int(os.getenv("NAD_CLF_BATCH", "256"))
CLASSIFIER_LEARNING_RATE: float = 1e-3

# ── Saved artefacts ───────────────────────────────────────────────────
AUTOENCODER_PATH = MODELS_DIR / "autoencoder"
CLASSIFIER_PATH = MODELS_DIR / "classifier"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
THRESHOLD_PATH = MODELS_DIR / "threshold.json"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"

# ── Database ──────────────────────────────────────────────────────────
DATABASE_URL: str = os.getenv(
    "NAD_DB_URL",
    "postgresql+asyncpg://nad:nad@localhost:5432/nad",
)
# Synchronous variant for Alembic migrations.
DATABASE_URL_SYNC: str = os.getenv(
    "NAD_DB_URL_SYNC",
    "postgresql://nad:nad@localhost:5432/nad",
)

# ── MLflow ────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI: str = os.getenv("NAD_MLFLOW_URI", "http://localhost:5001")
MLFLOW_EXPERIMENT_NAME: str = "NetAnomalyDetector"

# ── API ───────────────────────────────────────────────────────────────
API_HOST: str = os.getenv("NAD_API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("NAD_API_PORT", "8000"))
API_KEY: str = os.getenv("NAD_API_KEY", "change-me-in-production")
# Comma-separated list of allowed origins for CORS (dev defaults)
API_ALLOWED_ORIGINS: list[str] = [
    url.strip()
    for url in os.getenv(
        "NAD_API_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
]
API_RATE_LIMIT_PER_MINUTE: int = int(os.getenv("NAD_API_RATE_LIMIT_PER_MINUTE", "120"))
API_MAX_CSV_BYTES: int = int(os.getenv("NAD_API_MAX_CSV_BYTES", str(2 * 1024 * 1024)))
API_MAX_BATCH_RECORDS: int = int(os.getenv("NAD_API_MAX_BATCH_RECORDS", "1000"))
API_MAX_RECENT_LIMIT: int = int(os.getenv("NAD_API_MAX_RECENT_LIMIT", "100"))
STORE_RAW_FEATURES: bool = os.getenv("NAD_STORE_RAW_FEATURES", "false").lower() == "true"

# ── Attack categories in CICIDS2017 ──────────────────────────────────
# Mapping from raw label strings to human‑readable short names.
ATTACK_CATEGORY_MAP: dict[str, str] = {
    "BENIGN": "Normal",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "Heartbleed": "Heartbleed",
    "Web Attack \u2013 Brute Force": "Web Attack",
    "Web Attack \u2013 XSS": "Web Attack",
    "Web Attack \u2013 Sql Injection": "Web Attack",
    "Infiltration": "Infiltration",
    "Bot": "Botnet",
    "PortScan": "Port Scan",
    "DDoS": "DDoS",
}
