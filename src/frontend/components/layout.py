"""Shared layout with navigation sidebar/header."""

from __future__ import annotations

import reflex as rx


def nav_link(text: str, href: str, icon: str) -> rx.Component:
    """A single navigation link."""
    return rx.link(
        rx.flex(
            rx.icon(icon, size=18),
            rx.text(text, size="2", weight="medium"),
            direction="row",
            align="center",
            gap="2",
            padding="2",
        ),
        href=href,
        underline="none",
        color="inherit",
    )


def layout(page_content: rx.Component) -> rx.Component:
    """Wrap a page with the shared navigation header."""
    return rx.flex(
        rx.box(
            rx.flex(
                rx.flex(
                    rx.icon("shield-alert", size=24, color="tomato"),
                    rx.heading("NetAnomalyDetector", size="4"),
                    direction="row",
                    align="center",
                    gap="2",
                ),
                rx.flex(
                    nav_link("Analyse", "/", "search"),
                    nav_link("Batch", "/batch", "upload"),
                    nav_link("Dashboard", "/dashboard", "bar-chart-3"),
                    direction="row",
                    gap="4",
                ),
                direction="row",
                justify="between",
                align="center",
                padding="4",
                width="100%",
            ),
            border_bottom="1px solid var(--gray-4)",
            width="100%",
        ),
        rx.box(page_content, flex="1", width="100%"),
        direction="column",
        min_height="100vh",
    )
