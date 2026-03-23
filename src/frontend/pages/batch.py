"""Batch upload page — CSV submission with sortable results table."""

from __future__ import annotations

import reflex as rx

from src.frontend.state import AppState


def batch_page() -> rx.Component:
    """Batch prediction via CSV upload."""
    return rx.box(
        rx.flex(
            rx.heading("Batch Analysis", size="6"),
            rx.text(
                "Upload a CSV file of network flow records. "
                "Each row should contain numeric feature columns.",
                color="gray",
            ),
            rx.separator(),
            # Upload area.
            rx.upload(
                rx.flex(
                    rx.text("Drop CSV file here or click to browse", size="3"),
                    rx.text("Accepted: .csv", size="1", color="gray"),
                    direction="column",
                    align="center",
                    gap="2",
                    padding="8",
                    border="2px dashed var(--gray-6)",
                    border_radius="var(--radius-3)",
                    width="100%",
                ),
                id="csv_upload",
                accept={".csv": ["text/csv"]},
                max_files=1,
            ),
            rx.button(
                "Upload & Analyse",
                on_click=AppState.upload_csv(rx.upload_files(upload_id="csv_upload")),
                loading=AppState.batch_loading,
                size="3",
                width="100%",
            ),
            rx.cond(
                AppState.batch_error != "",
                rx.callout(
                    AppState.batch_error,
                    icon="triangle_alert",
                    color_scheme="red",
                ),
                rx.fragment(),
            ),
            # Summary.
            rx.cond(
                AppState.batch_total > 0,
                rx.flex(
                    rx.card(
                        rx.flex(
                            rx.text("Total", size="2", color="gray"),
                            rx.heading(AppState.batch_total.to(str), size="5"),
                            direction="column",
                        ),
                    ),
                    rx.card(
                        rx.flex(
                            rx.text("Anomalous", size="2", color="gray"),
                            rx.heading(
                                AppState.batch_anomalous.to(str),
                                size="5",
                                color="tomato",
                            ),
                            direction="column",
                        ),
                    ),
                    rx.card(
                        rx.flex(
                            rx.text("Normal", size="2", color="gray"),
                            rx.heading(
                                (AppState.batch_total - AppState.batch_anomalous).to(str),
                                size="5",
                                color="green",
                            ),
                            direction="column",
                        ),
                    ),
                    direction="row",
                    gap="4",
                    wrap="wrap",
                ),
                rx.fragment(),
            ),
            # Results table.
            rx.cond(
                AppState.batch_total > 0,
                rx.box(
                    rx.heading("Results", size="4"),
                    rx.table.root(
                        rx.table.header(
                            rx.table.row(
                                rx.table.column_header_cell("#"),
                                rx.table.column_header_cell("Anomaly Score"),
                                rx.table.column_header_cell("Status"),
                                rx.table.column_header_cell("Category"),
                                rx.table.column_header_cell("Confidence"),
                            ),
                        ),
                        rx.table.body(
                            rx.foreach(
                                AppState.batch_results,
                                _batch_row,
                            ),
                        ),
                        width="100%",
                    ),
                    width="100%",
                    overflow_x="auto",
                ),
                rx.fragment(),
            ),
            direction="column",
            gap="4",
            max_width="900px",
            margin="0 auto",
            padding="6",
        ),
    )


def _batch_row(result: dict) -> rx.Component:
    """Render a single batch result row."""
    return rx.table.row(
        rx.table.cell(
            rx.text(result["anomaly_score"].to(str)[:10]),
        ),
        rx.table.cell(
            rx.text(result["anomaly_score"].to(str)),
        ),
        rx.table.cell(
            rx.badge(
                rx.cond(result["is_anomalous"], "ANOMALOUS", "NORMAL"),
                color_scheme=rx.cond(result["is_anomalous"], "red", "green"),
            ),
        ),
        rx.table.cell(result["predicted_category"]),
        rx.table.cell(
            (result["confidence"] * 100).to(int).to(str) + "%"
        ),
        bg=rx.cond(result["is_anomalous"], "var(--red-2)", "transparent"),
    )
