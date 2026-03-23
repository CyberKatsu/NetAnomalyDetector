#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# train_all.sh — Run the complete training pipeline.
#
# Usage:
#   chmod +x scripts/train_all.sh
#   ./scripts/train_all.sh
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

echo "══════════════════════════════════════════════════════════════"
echo "  NetAnomalyDetector — Full Training Pipeline"
echo "══════════════════════════════════════════════════════════════"

echo ""
echo "Step 1/2: Training autoencoder on benign traffic …"
echo "──────────────────────────────────────────────────────────────"
python -m src.training.train_autoencoder

echo ""
echo "Step 2/2: Training attack classifier …"
echo "──────────────────────────────────────────────────────────────"
python -m src.training.train_classifier

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  ✓ Training complete."
echo ""
echo "  Artefacts saved to: models_store/"
echo "  MLflow UI:          http://localhost:5001"
echo ""
echo "  Start the API:      uvicorn src.api.app:app --port 8000"
echo "  Start the frontend: reflex run"
echo "══════════════════════════════════════════════════════════════"
