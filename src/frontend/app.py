"""Reflex application entry-point.

Registers all three pages (index / batch / dashboard) and wraps each
in the shared navigation layout.
"""

from __future__ import annotations

import reflex as rx

from src.frontend.components.layout import layout
from src.frontend.pages.batch import batch_page
from src.frontend.pages.dashboard import dashboard_page
from src.frontend.pages.index import index_page

# ── Page definitions ──────────────────────────────────────────────────

app = rx.App(
    theme=rx.theme(
        appearance="dark",
        accent_color="tomato",
        radius="medium",
    ),
)


@rx.page(route="/", title="Analyse | NetAnomalyDetector")
def index() -> rx.Component:
    return layout(index_page())


@rx.page(route="/batch", title="Batch | NetAnomalyDetector")
def batch() -> rx.Component:
    return layout(batch_page())


@rx.page(route="/dashboard", title="Dashboard | NetAnomalyDetector")
def dashboard() -> rx.Component:
    return layout(dashboard_page())
