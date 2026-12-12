"""Shared helpers for the IntelliRoute Streamlit pages."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_URL = os.getenv("INTELLIROUTE_API_URL", "http://127.0.0.1:8000").rstrip("/")

# Complexity is ordered, so it uses the ordinal blue ramp (not status green/amber/red).
COMPLEXITY_STYLE = {
    "low": {"label": "Low", "fill": "#84b9f3", "ink": "#0b0b0b"},
    "medium": {"label": "Medium", "fill": "#257de0", "ink": "#ffffff"},
    "high": {"label": "High", "fill": "#0f4a96", "ink": "#ffffff"},
}
PROVIDER_LABEL = {"ollama": "Ollama (local)", "openai": "OpenAI", "gemini": "Google Gemini", "": "-"}
PREFERENCES = {
    "balanced": "Balanced",
    "cost": "Lowest cost",
    "quality": "Best quality",
    "speed": "Fastest response",
    "tokens": "Fewest tokens",
}
PREFERENCE_HELP = {
    "balanced": "Weighs quality, cost and speed (0.5 / 0.3 / 0.2).",
    "cost": "Cheapest model that is good enough for the prompt.",
    "quality": "Strongest model for the prompt's complexity, whatever it costs.",
    "speed": "Fastest model that is good enough.",
    "tokens": "Cheapest good-enough model, and asks for a short, to-the-point answer.",
}
ROUTE_REASON_LABEL = {
    "initial": "recommended route",
    "override": "model chosen by user",
    "escalation": "escalated after feedback",
    "user_choice": "model chosen by user after feedback",
    "fallback": "automatic fallback",
    "cache": "served from cache",
}

# Chart tokens (reference palette, light surface).
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
STATUS_GOOD = "#0aac23"
STATUS_CRITICAL = "#dc3c3d"
STATUS_WARNING = "#fbb315"


def api_get(path: str, params: dict | None = None):
    try:
        r = httpx.get(f"{API_URL}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json(), None
    except httpx.HTTPError as exc:
        return None, str(exc)


def api_post(path: str, **kwargs):
    try:
        r = httpx.post(f"{API_URL}{path}", timeout=300, **kwargs)
    except httpx.HTTPError as exc:
        return None, f"Could not reach the IntelliRoute backend at {API_URL}: {exc}"
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return None, str(detail)
    return r.json(), None


def fmt_usd(value: float | None) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "$0"
    return f"${value:.6f}" if value < 0.01 else f"${value:.4f}"


def fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def budget_widget(budget: dict | None) -> None:
    """Sidebar budget meter with an alert at the configured threshold."""
    if not budget:
        return
    st.markdown("**Monthly budget**")
    st.progress(min(budget["fraction"], 1.0),
                text=f"{fmt_usd(budget['spent_usd'])} of ${budget['limit_usd']:.2f} ({budget['fraction']:.0%})")
    if budget["status"] == "exceeded":
        st.error("⛔ Budget reached: paid models are disabled. Only free models and cached answers are available.")
    elif budget["status"] == "warning":
        st.warning(f"⚠️ Over {budget['alert_fraction']:.0%} of this month's budget used.")


def plotly_layout(fig, height: int = 300, **extra):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK_2, size=12),
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=AXIS),
        **extra,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", title_font_color=INK_2)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", title_font_color=INK_2)
    return fig
