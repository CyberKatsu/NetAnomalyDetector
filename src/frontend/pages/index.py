"""Index page — single flow record submission form."""

from __future__ import annotations

import reflex as rx

from src.frontend.state import AppState


def feature_input(label: str, state_var: rx.Var, on_change) -> rx.Component:
    """Reusable labelled numeric input."""
    return rx.box(
        rx.text(label, size="2", weight="medium", color="gray"),
        rx.input(
            placeholder="0.0",
            value=state_var,
            on_change=on_change,
            type="number",
            size="2",
        ),
        width="100%",
    )


def result_card() -> rx.Component:
    """Display the prediction result."""
    return rx.cond(
        AppState.anomaly_score != None,  # noqa: E711
        rx.card(
            rx.flex(
                rx.heading("Prediction Result", size="4"),
                rx.separator(),
                rx.flex(
                    rx.box(
                        rx.text("Anomaly Score", size="2", color="gray"),
                        rx.heading(
                            AppState.anomaly_score.to(str),
                            size="5",
                        ),
                    ),
                    rx.box(
                        rx.text("Classification", size="2", color="gray"),
                        rx.heading(
                            AppState.predicted_category,
                            size="5",
                            color=rx.cond(
                                AppState.is_anomalous,
                                "tomato",
                                "green",
                            ),
                        ),
                    ),
                    rx.box(
                        rx.text("Confidence", size="2", color="gray"),
                        rx.heading(
                            rx.cond(
                                AppState.confidence != None,  # noqa: E711
                                (AppState.confidence * 100).to(int).to(str) + "%",
                                "—",
                            ),
                            size="5",
                        ),
                    ),
                    rx.box(
                        rx.text("Status", size="2", color="gray"),
                        rx.badge(
                            rx.cond(
                                AppState.is_anomalous,
                                "ANOMALOUS",
                                "NORMAL",
                            ),
                            color_scheme=rx.cond(
                                AppState.is_anomalous,
                                "red",
                                "green",
                            ),
                            size="2",
                        ),
                    ),
                    direction="row",
                    gap="6",
                    wrap="wrap",
                ),
                direction="column",
                gap="3",
            ),
        ),
        rx.fragment(),
    )


def index_page() -> rx.Component:
    """The main prediction form page."""
    return rx.box(
        rx.flex(
            rx.heading("Network Flow Analysis", size="6"),
            rx.text(
                "Submit a single network flow record to detect anomalies.",
                color="gray",
            ),
            rx.separator(),
            # Feature input grid.
            rx.grid(
                feature_input(
                    "Flow Duration (µs)",
                    AppState.flow_duration,
                    AppState.set_flow_duration,
                ),
                feature_input(
                    "Total Fwd Packets",
                    AppState.total_fwd_packets,
                    AppState.set_total_fwd_packets,
                ),
                feature_input(
                    "Total Bwd Packets",
                    AppState.total_bwd_packets,
                    AppState.set_total_bwd_packets,
                ),
                feature_input(
                    "Flow Bytes/s",
                    AppState.flow_bytes_per_s,
                    AppState.set_flow_bytes_per_s,
                ),
                feature_input(
                    "Flow Packets/s",
                    AppState.flow_packets_per_s,
                    AppState.set_flow_packets_per_s,
                ),
                feature_input(
                    "Fwd Packet Length Mean",
                    AppState.fwd_packet_length_mean,
                    AppState.set_fwd_packet_length_mean,
                ),
                feature_input(
                    "Bwd Packet Length Mean",
                    AppState.bwd_packet_length_mean,
                    AppState.set_bwd_packet_length_mean,
                ),
                feature_input(
                    "Flow IAT Mean",
                    AppState.flow_iat_mean,
                    AppState.set_flow_iat_mean,
                ),
                feature_input(
                    "Fwd IAT Mean",
                    AppState.fwd_iat_mean,
                    AppState.set_fwd_iat_mean,
                ),
                feature_input(
                    "Bwd IAT Mean",
                    AppState.bwd_iat_mean,
                    AppState.set_bwd_iat_mean,
                ),
                columns="2",
                gap="4",
                width="100%",
            ),
            rx.button(
                "Analyse Flow",
                on_click=AppState.submit_single,
                loading=AppState.is_loading,
                size="3",
                width="100%",
            ),
            rx.cond(
                AppState.prediction_error != "",
                rx.callout(
                    AppState.prediction_error,
                    icon="triangle_alert",
                    color_scheme="red",
                ),
                rx.fragment(),
            ),
            result_card(),
            direction="column",
            gap="4",
            max_width="640px",
            margin="0 auto",
            padding="6",
        ),
    )
