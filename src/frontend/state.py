"""Reflex application state.

The state holds all reactive data for the frontend: form fields,
prediction results, dashboard statistics, and batch upload results.
Event handlers call the FastAPI backend via ``httpx``.
"""

from __future__ import annotations

import os

import httpx
import reflex as rx

API_BASE = "http://localhost:8000/api/v1"
API_HEADERS = {"X-API-Key": os.getenv("NAD_API_KEY", "nad-dev-key")}


class AppState(rx.State):
    """Global application state."""

    # ── Form fields (single record) ───────────────────────────────
    flow_duration: str = ""
    total_fwd_packets: str = ""
    total_bwd_packets: str = ""
    flow_bytes_per_s: str = ""
    flow_packets_per_s: str = ""
    fwd_packet_length_mean: str = ""
    bwd_packet_length_mean: str = ""
    flow_iat_mean: str = ""
    fwd_iat_mean: str = ""
    bwd_iat_mean: str = ""

    # ── Prediction result ─────────────────────────────────────────
    anomaly_score: float | None = None
    is_anomalous: bool | None = None
    predicted_category: str = ""
    confidence: float | None = None
    prediction_error: str = ""
    is_loading: bool = False

    # ── Batch results ─────────────────────────────────────────────
    batch_results: list[dict] = []
    batch_total: int = 0
    batch_anomalous: int = 0
    batch_loading: bool = False
    batch_error: str = ""

    # ── Dashboard ─────────────────────────────────────────────────
    total_records: int = 0
    anomaly_rate: float = 0.0
    current_threshold: float = 0.0
    category_distribution: dict[str, int] = {}
    recent_records: list[dict] = []
    dashboard_loading: bool = False

    # ── Event handlers ────────────────────────────────────────────

    @rx.event
    async def submit_single(self):
        """Submit a single flow record for prediction."""
        self.is_loading = True
        self.prediction_error = ""
        yield

        features = {
            "Flow Duration": _safe_float(self.flow_duration),
            "Total Fwd Packets": _safe_float(self.total_fwd_packets),
            "Total Backward Packets": _safe_float(self.total_bwd_packets),
            "Flow Bytes/s": _safe_float(self.flow_bytes_per_s),
            "Flow Packets/s": _safe_float(self.flow_packets_per_s),
            "Fwd Packet Length Mean": _safe_float(self.fwd_packet_length_mean),
            "Bwd Packet Length Mean": _safe_float(self.bwd_packet_length_mean),
            "Flow IAT Mean": _safe_float(self.flow_iat_mean),
            "Fwd IAT Mean": _safe_float(self.fwd_iat_mean),
            "Bwd IAT Mean": _safe_float(self.bwd_iat_mean),
        }

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    f"{API_BASE}/predict",
                    json={"features": features},
                    headers=API_HEADERS,
                )
                resp.raise_for_status()
                data = resp.json()
                self.anomaly_score = data["anomaly_score"]
                self.is_anomalous = data["is_anomalous"]
                self.predicted_category = data["predicted_category"]
                self.confidence = data["confidence"]
        except Exception as e:
            self.prediction_error = str(e)

        self.is_loading = False

    @rx.event
    async def upload_csv(self, files: list[rx.UploadFile]):
        """Handle CSV file upload for batch prediction."""
        if not files:
            return
        self.batch_loading = True
        self.batch_error = ""
        yield

        file = files[0]
        content = await file.read()

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(
                    f"{API_BASE}/predict/csv",
                    files={"file": (file.filename or "upload.csv", content, "text/csv")},
                    headers=API_HEADERS,
                )
                resp.raise_for_status()
                data = resp.json()
                self.batch_results = data["results"]
                self.batch_total = data["total"]
                self.batch_anomalous = data["anomalous_count"]
        except Exception as e:
            self.batch_error = str(e)

        self.batch_loading = False

    @rx.event
    async def load_dashboard(self):
        """Fetch dashboard statistics from the API."""
        self.dashboard_loading = True
        yield

        try:
            async with httpx.AsyncClient(timeout=15) as client:
                stats_resp = await client.get(f"{API_BASE}/dashboard/stats", headers=API_HEADERS)
                stats_resp.raise_for_status()
                stats = stats_resp.json()
                self.total_records = stats["total_records"]
                self.anomaly_rate = stats["anomaly_rate"]
                self.current_threshold = stats["current_threshold"]
                self.category_distribution = stats["category_distribution"]

                recent_resp = await client.get(f"{API_BASE}/dashboard/recent", headers=API_HEADERS)
                recent_resp.raise_for_status()
                self.recent_records = recent_resp.json()
        except Exception:
            pass

        self.dashboard_loading = False


def _safe_float(val: str) -> float:
    """Convert a string to float, defaulting to 0.0."""
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0
