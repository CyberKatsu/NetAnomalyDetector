"""Dashboard page — live statistics and charts."""

from __future__ import annotations

import reflex as rx

from src.frontend.state import AppState


def stat_card(title: str, value: rx.Var, color: str = "blue") -> rx.Component:
    """A single metric card."""
    return rx.card(
        rx.flex(
            rx.text(title, size="2", color="gray"),
            rx.heading(value, size="5", color=color),
            direction="column",
            gap="1",
        ),
        flex="1",
        min_width="160px",
    )


def dashboard_page() -> rx.Component:
    """Live dashboard with stats and recent records."""
    return rx.box(
        rx.flex(
            rx.flex(
                rx.heading("Dashboard", size="6"),
                rx.button(
                    "Refresh",
                    on_click=AppState.load_dashboard,
                    loading=AppState.dashboard_loading,
                    size="2",
                    variant="outline",
                ),
                direction="row",
                justify="between",
                align="center",
                width="100%",
            ),
            rx.separator(),
            # KPI cards.
            rx.flex(
                stat_card(
                    "Total Records",
                    AppState.total_records.to(str),
                ),
                stat_card(
                    "Anomaly Rate",
                    (AppState.anomaly_rate * 100).to(int).to(str) + "%",
                    color="tomato",
                ),
                stat_card(
                    "Current Threshold",
                    AppState.current_threshold.to(str)[:10],
                    color="purple",
                ),
                direction="row",
                gap="4",
                wrap="wrap",
                width="100%",
            ),
            # Category distribution.
            rx.cond(
                AppState.total_records > 0,
                rx.card(
                    rx.flex(
                        rx.heading("Attack Category Distribution", size="4"),
                        rx.foreach(
                            AppState.category_distribution,
                            lambda item: rx.flex(
                                rx.text(item[0], weight="medium", min_width="120px"),
                                rx.text(item[1].to(str), color="gray"),
                                direction="row",
                                gap="3",
                            ),
                        ),
                        direction="column",
                        gap="2",
                    ),
                    width="100%",
                ),
                rx.fragment(),
            ),
            # Recent records table.
            rx.cond(
                AppState.total_records > 0,
                rx.box(
                    rx.heading("Recent Submissions", size="4"),
                    rx.table.root(
                        rx.table.header(
                            rx.table.row(
                                rx.table.column_header_cell("Time"),
                                rx.table.column_header_cell("Score"),
                                rx.table.column_header_cell("Status"),
                                rx.table.column_header_cell("Category"),
                                rx.table.column_header_cell("Confidence"),
                            ),
                        ),
                        rx.table.body(
                            rx.foreach(
                                AppState.recent_records,
                                _recent_row,
                            ),
                        ),
                        width="100%",
                    ),
                    width="100%",
                    overflow_x="auto",
                ),
                rx.callout(
                    "No records yet. Submit some flow data to see results here.",
                    icon="info",
                ),
            ),
            direction="column",
            gap="5",
            max_width="960px",
            margin="0 auto",
            padding="6",
        ),
        on_mount=AppState.load_dashboard,
    )


def _recent_row(record: dict) -> rx.Component:
    return rx.table.row(
        rx.table.cell(
            rx.text(
                record["created_at"],
                size="1",
            ),
        ),
        rx.table.cell(record["anomaly_score"].to(str)[:10]),
        rx.table.cell(
            rx.badge(
                rx.cond(record["is_anomalous"], "ANOMALOUS", "NORMAL"),
                color_scheme=rx.cond(record["is_anomalous"], "red", "green"),
            ),
        ),
        rx.table.cell(record["predicted_category"]),
        rx.table.cell(
            (record["confidence"] * 100).to(int).to(str) + "%"
        ),
        bg=rx.cond(record["is_anomalous"], "var(--red-2)", "transparent"),
    )
