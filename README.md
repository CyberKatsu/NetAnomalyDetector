# NetAnomalyDetector

Autoencoder-based network anomaly detection trained on CICIDS2017, with a secondary supervised classifier for attack categorisation.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![TensorFlow 2.21](https://img.shields.io/badge/tensorflow-2.21-orange)
![FastAPI](https://img.shields.io/badge/fastapi-0.115+-green)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

## App Screenshot

![NetAnomalyDetector app](assets/app-screenshot.png)

---

## Architecture

```mermaid
flowchart TB
    subgraph Training Pipeline
        D[CICIDS2017 CSVs] --> L[Loader & Cleaner]
        L --> FE[Feature Engineering<br/>numeric selection, outlier clipping]
        FE --> SC[StandardScaler<br/>fit on benign train split]
        SC --> AE[Autoencoder Training<br/>benign traffic only]
        AE --> TH[Threshold Computation<br/>95th percentile of val error]
        SC --> CL[Classifier Training<br/>all traffic + recon error feature]
        AE --> CL
    end

    subgraph Saved Artefacts
        AE --> |SavedModel| MA[(autoencoder/)]
        CL --> |SavedModel| MC[(classifier/)]
        SC --> |joblib| MS[(scaler.joblib)]
        TH --> |JSON| MT[(threshold.json)]
    end

    subgraph Inference Pipeline
        IN[Incoming Flow Record] --> S2[StandardScaler<br/>transform only]
        S2 --> AE2[Autoencoder<br/>reconstruction error]
        AE2 --> DEC{error > threshold?}
        DEC --> |No| NOR[Normal]
        DEC --> |Yes| CL2[Classifier<br/>features + recon error]
        CL2 --> CAT[Attack Category<br/>+ Confidence]
    end

    subgraph Application Layer
        API[FastAPI /predict] --> S2
        API --> DB[(PostgreSQL)]
        RFX[Reflex Frontend] --> API
        MLF[MLflow Tracking] --> |logs| MA
    end
```

## Two-Model Pipeline

| Stage | Model | Training Data | Purpose |
|-------|-------|---------------|---------|
| 1 — Anomaly Detection | Autoencoder | Benign traffic only | Flags flows that deviate from normal baseline |
| 2 — Attack Classification | Feed-forward NN | All labelled traffic + reconstruction error | Identifies the specific attack category |

See [MODEL.md](MODEL.md) for a detailed explanation of the approach, threshold selection, and limitations.

---

## Dataset: CICIDS2017

The [Canadian Institute for Cybersecurity IDS 2017](https://www.unb.ca/cic/datasets/ids-2017.html) dataset contains five days of network traffic (July 3–7, 2017) with labelled benign and attack flows.

### Download Instructions

1. Visit https://www.unb.ca/cic/datasets/ids-2017.html
2. Register (free) and download the **MachineLearningCSV** archive.
3. Extract the CSV files into `data/cicids2017/`:

```
data/
└── cicids2017/
    ├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
    ├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
    ├── Friday-WorkingHours-Morning.pcap_ISCX.csv
    ├── Monday-WorkingHours.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
    ├── Tuesday-WorkingHours.pcap_ISCX.csv
    └── Wednesday-workingHours.pcap_ISCX.csv
```

### Key Features (78 total)

The dataset provides flow-level statistical features extracted by CICFlowMeter:

| Feature Group | Examples |
|---------------|----------|
| Flow metadata | Flow Duration, Protocol |
| Packet counts | Total Fwd Packets, Total Backward Packets |
| Byte statistics | Flow Bytes/s, Fwd Packet Length Mean/Max/Std |
| Timing (IAT) | Flow IAT Mean/Std, Fwd IAT Mean, Bwd IAT Mean |
| TCP flags | FIN/SYN/RST/PSH/ACK/URG Flag Count |
| Derived | Down/Up Ratio, Average Packet Size, Subflow metrics |

---

## Project Structure

```
NetAnomalyDetector/
├── src/
│   ├── config.py                  # Centralised settings
│   ├── preprocessing/
│   │   ├── loader.py              # CICIDS2017 CSV loading & cleaning
│   │   ├── features.py            # Feature selection & outlier clipping
│   │   └── scaler.py              # StandardScaler fit/save/load/transform
│   ├── models/
│   │   ├── autoencoder.py         # Encoder–decoder architecture
│   │   ├── classifier.py          # Multi-class attack classifier
│   │   └── threshold.py           # Percentile-based threshold computation
│   ├── training/
│   │   ├── experiment.py          # MLflow helper utilities
│   │   ├── train_autoencoder.py   # Autoencoder training script
│   │   └── train_classifier.py    # Classifier training script
│   ├── serving/
│   │   └── predictor.py           # Model bundle loader & predict functions
│   ├── api/
│   │   ├── app.py                 # FastAPI factory with lifespan
│   │   ├── routes.py              # /predict, /predict/batch, /dashboard
│   │   └── schemas.py             # Pydantic v2 request/response models
│   ├── database/
│   │   └── models.py              # SQLAlchemy async ORM (FlowRecord)
│   └── frontend/
│       ├── app.py                 # Reflex app entry-point
│       ├── state.py               # Reactive state & event handlers
│       ├── components/
│       │   └── layout.py          # Shared navigation layout
│       └── pages/
│           ├── index.py           # Single flow analysis form
│           ├── batch.py           # CSV upload & results table
│           └── dashboard.py       # Live stats & recent records
├── tests/
│   ├── test_preprocessing.py      # Loader, features, scaler tests
│   ├── test_models.py             # Autoencoder, threshold, classifier tests
│   ├── test_serving.py            # Prediction pipeline tests
│   └── test_api.py                # FastAPI endpoint tests
├── models_store/                  # Saved artefacts (gitignored)
├── data/                          # Dataset directory (gitignored)
├── scripts/                       # Utility scripts
├── .github/workflows/ci.yml       # GitHub Actions — pytest on push
├── docker-compose.yml              # Postgres + MLflow + API
├── Dockerfile                      # Multi-stage build
├── pyproject.toml                  # Dependencies & tool config
├── rxconfig.py                     # Reflex configuration
├── MODEL.md                        # Detailed model documentation
└── README.md                       # This file
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (for Postgres and MLflow)
- CICIDS2017 dataset (see above)

### 1. Clone & Install

```bash
git clone https://github.com/CyberKatsu/NetAnomalyDetector.git
cd NetAnomalyDetector

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### 2. Start Infrastructure

```bash
docker compose up -d postgres mlflow
```

This starts PostgreSQL (port 5432) and MLflow tracking server (port 5001).
By default on the host these are mapped to ports 35432 and 35001 (override via `.env`).

### 3. Train the Autoencoder

```bash
python -m src.training.train_autoencoder
```

This will:
- Load and preprocess CICIDS2017 from `data/cicids2017/`.
- Fit the StandardScaler on benign training data.
- Train the autoencoder for 50 epochs.
- Compute the anomaly threshold (95th percentile).
- Save all artefacts to `models_store/`.
- Log metrics and artefacts to MLflow.

### 4. Train the Classifier

```bash
python -m src.training.train_classifier
```

This loads the saved autoencoder and scaler, computes reconstruction errors for all traffic, and trains the multi-class classifier.

### 5. Start the API

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 38000
```

Interactive docs at http://localhost:38000/docs.

### 6. Start the Frontend

```bash
reflex run
```

Open http://localhost:3000 in your browser.

### All-in-One (Docker)

```bash
docker compose up --build
```

---

## Running Tests

```bash
pytest --tb=short -q --cov=src
```

Tests cover:
- Preprocessing: loader splits, feature selection, outlier clipping, scaler fit/save/load.
- Models: autoencoder shape, forward pass, training convergence, threshold computation, classifier output.
- Serving: single prediction, batch prediction, missing-feature handling.
- API: health check, predict endpoint, batch endpoint, invalid input handling.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/v1/health` | Health check — model loaded status |
| `POST` | `/api/v1/predict` | Single flow prediction |
| `POST` | `/api/v1/predict/batch` | Batch prediction (JSON body) |
| `POST` | `/api/v1/predict/csv` | Batch prediction (CSV upload) |
| `GET` | `/api/v1/dashboard/stats` | Aggregated dashboard statistics |
| `GET` | `/api/v1/dashboard/recent` | Recent flow records |

### Example Request

```bash
curl -X POST http://localhost:38000/api/v1/predict \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "Flow Duration": 12345,
      "Total Fwd Packets": 10,
      "Total Backward Packets": 8,
      "Flow Bytes/s": 50000,
      "Flow Packets/s": 200
    }
  }'
```

### Example Response

```json
{
  "anomaly_score": 0.00234567,
  "is_anomalous": false,
  "predicted_category": "Normal",
  "confidence": 0.9753
}
```

---

## Configuration

All settings are in `src/config.py` and can be overridden via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `NAD_DB_URL` | `postgresql+asyncpg://nad:nad@localhost:35432/nad` | Async database URL |
| `NAD_MLFLOW_URI` | `http://localhost:35001` | MLflow tracking server |
| `NAD_POSTGRES_HOST_PORT` | `35432` | PostgreSQL host port (docker compose mapping) |
| `NAD_MLFLOW_HOST_PORT` | `35001` | MLflow host port (docker compose mapping) |
| `NAD_API_HOST_PORT` | `38000` | API host port (docker compose mapping) |
| `NAD_ENCODING_DIM` | `16` | Autoencoder bottleneck size |
| `NAD_AE_EPOCHS` | `50` | Autoencoder training epochs |
| `NAD_CLF_EPOCHS` | `30` | Classifier training epochs |
| `NAD_ANOMALY_PCTILE` | `95` | Threshold percentile |
| `NAD_API_HOST` | `0.0.0.0` | API bind address |
| `NAD_API_PORT` | `38000` | API port |
| `NAD_API_KEY` | `nad-dev-key` | Required API key for non-health endpoints |
| `NAD_API_RATE_LIMIT_PER_MINUTE` | `120` | Per-client request cap in a 60s window |
| `NAD_API_MAX_CSV_BYTES` | `2097152` | Maximum CSV upload size in bytes |
| `NAD_API_MAX_BATCH_RECORDS` | `1000` | Maximum records for batch JSON/CSV predictions |
| `NAD_API_MAX_RECENT_LIMIT` | `100` | Maximum `limit` value for `/dashboard/recent` |
| `NAD_STORE_RAW_FEATURES` | `false` | Whether to persist submitted raw feature payloads |

---

## Technology Versions

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.11 | Runtime |
| TensorFlow | 2.21.0 | Autoencoder & classifier |
| FastAPI | ≥0.115 | REST API |
| Pydantic | ≥2.10 | Request/response validation |
| scikit-learn | ≥1.6 | StandardScaler, LabelEncoder |
| pandas | ≥2.2 | Data loading & manipulation |
| SQLAlchemy | 2.0.48 | Async ORM (PostgreSQL) |
| asyncpg | ≥0.30 | PostgreSQL async driver |
| MLflow | 3.10.x | Experiment tracking |
| Reflex | ≥0.8 | Full-stack Python frontend |
| Docker Compose | v2 | Container orchestration |
| PostgreSQL | 16 | Persistent storage |

---

## License

GNU GPL v3.0
