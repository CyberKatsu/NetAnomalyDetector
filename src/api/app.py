"""FastAPI application factory.

The app loads all model artefacts at startup via a lifespan context
manager, ensuring they are ready before any request is served.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router, set_bundle
from src.database.models import init_db
from src.serving.predictor import load_bundle

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load models + create DB tables.  Shutdown: no-op."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    logger.info("Starting up — loading model bundle …")

    try:
        bundle = load_bundle()
        set_bundle(bundle)
        logger.info("Model bundle loaded successfully.")
    except Exception:
        logger.warning(
            "Could not load model bundle — /predict will fail until models are trained.",
            exc_info=True,
        )

    try:
        await init_db()
        logger.info("Database tables ensured.")
    except Exception:
        logger.warning("Could not connect to database.", exc_info=True)

    yield  # App is running.

    logger.info("Shutting down.")


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(
        title="NetAnomalyDetector API",
        description=(
            "Autoencoder-based network anomaly detection "
            "trained on CICIDS2017."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS — allow the Reflex frontend (port 3000) and dev tools.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1")
    return app


# Uvicorn entry-point.
app = create_app()
