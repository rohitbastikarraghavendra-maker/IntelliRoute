"""Dashboard (feature 12): per-prompt tokens, cost, latency and routing analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import (  # noqa: E402
    COMPLEXITY_STYLE, INK, INK_2, PREFERENCES, ROUTE_REASON_LABEL, SERIES_1, SERIES_2, STATUS_CRITICAL,
    STATUS_GOOD, api_get, budget_widget, fmt_pct, fmt_usd, plotly_layout,
)

st.set_page_config(page_title="IntelliRoute · Dashboard", page_icon="📊", layout="wide")
st.title("📊 Dashboard")
st.caption("Every prompt, model call, token and cent of cost, compared against sending everything to GPT-4o.")

top_l, top_r = st.columns([4, 1])
if top_r.button("↻ Refresh", width="stretch"):
    st.rerun()

data, err = api_get("/analytics")
if err or not data:
    st.error(f"Could not load analytics: {err}")
    st.stop()

s = data["summary"]
with st.sidebar:
    budget_widget(data["budget"])

if not data["requests"]:
    st.info("No requests yet. Analyze and send a few prompts on the router page, then come back.")
    st.stop()

CHART_CONFIG = {"displayModeBar": False}

# ----------------------------------------------------------------- headline numbers
st.subheader("Overview")
r1 = st.columns(5)
r1[0].metric("Prompts analysed", s["prompts"], help=f"{s['answered_prompts']} answered")
r1[1].metric("Total spend", fmt_usd(s["total_cost_usd"]))
r1[2].metric("GPT-4o-only baseline", fmt_usd(s["baseline_cost_usd"]),
             help="What sending every answered prompt once to GPT-4o would have cost (same tokens).")
r1[3].metric("Cost saving vs baseline", fmt_pct(s["cost_saving"]),
             help="Includes escalations, re-sends and fallbacks; cached answers cost nothing.")
r1[4].metric("Satisfaction", fmt_pct(s["satisfaction_rate"]), help=f"{s['rated_answers']} rated answers")
r2 = st.columns(5)
r2[0].metric("Avg model latency", f"{s['avg_latency_ms'] / 1000:.2f} s" if s["avg_latency_ms"] else "-",
             help=f"p95: {s['p95_latency_ms'] / 1000:.2f} s" if s["p95_latency_ms"] else None)
r2[1].metric("Routing decision", f"{(s['avg_classification_ms'] or 0) + (s['avg_routing_ms'] or 0):.0f} ms",
             help=f"Average classification + scoring. Slowest: {s['max_decision_ms'] or 0:.0f} ms. Target < 300 ms.")
r2[2].metric("Tokens (in / out)", f"{s['input_tokens']:,} / {s['output_tokens']:,}")
r2[3].metric("Cache hit rate", fmt_pct(s["cache_hit_rate"]), help=f"{s['cache_hits']} answers served from cache")
r2[4].metric("Escalation rate", fmt_pct(s["escalation_rate"]),
             help=f"{s['fallbacks']} automatic fallbacks, {s['failed_calls']} failed calls")

# ----------------------------------------------------------------- cumulative cost
st.subheader("Cumulative cost: IntelliRoute vs GPT-4o only")
tl = pd.DataFrame(data["timeline"])
if not tl.empty:
    tl["n"] = range(1, len(tl) + 1)
    fig = go.Figure()
    for col, name, color in (("baseline_usd", "GPT-4o only", SERIES_2), ("intelliroute_usd", "IntelliRoute", SERIES_1)):
        fig.add_trace(go.Scatter(
            x=tl["n"], y=tl[col], name=name, mode="lines", line=dict(color=color, width=2),
            hovertemplate=f"{name}<br>after %{{x}} prompts: $%{{y:.5f}}<extra></extra>",
        ))
        fig.add_annotation(x=tl["n"].iloc[-1], y=tl[col].iloc[-1], text=f"{name}  {fmt_usd(tl[col].iloc[-1])}",
                           showarrow=False, xanchor="left", xshift=8, font=dict(color=INK, size=12))
    plotly_layout(fig, height=320, showlegend=False, hovermode="x unified")
    fig.update_layout(margin=dict(l=8, r=170, t=8, b=8))
    fig.update_xaxes(title="Prompts answered", rangemode="tozero")
    fig.update_yaxes(title="USD", rangemode="tozero", tickprefix="$")
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

# ----------------------------------------------------------------- distribution charts
by_model = pd.DataFrame(data["by_model"])
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Prompts by complexity**")
    levels = ["low", "medium", "high"]
    counts = [data["by_complexity"][l] for l in levels]
    fig = go.Figure(go.Bar(
        x=[COMPLEXITY_STYLE[l]["label"] for l in levels], y=counts,
        marker=dict(color=[COMPLEXITY_STYLE[l]["fill"] for l in levels], cornerradius=4),
        text=counts, textposition="outside", cliponaxis=False, width=0.5,
        hovertemplate="%{x}: %{y} prompts<extra></extra>",
    ))
    plotly_layout(fig, height=260, showlegend=False)
    fig.update_yaxes(title="Prompts", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

with c2:
    st.markdown("**Model calls by model**")
    calls = by_model[by_model["calls"] > 0].sort_values("calls")
    fig = go.Figure(go.Bar(
        y=calls["model_id"], x=calls["calls"], orientation="h",
        marker=dict(color=SERIES_1, cornerradius=4), width=0.5,
        text=calls["calls"], textposition="outside", cliponaxis=False,
        customdata=calls[["cost_usd"]].to_numpy(),
        hovertemplate="%{y}: %{x} calls, $%{customdata[0]:.5f}<extra></extra>",
    ))
    plotly_layout(fig, height=260, showlegend=False)
    fig.update_xaxes(title="Calls", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

c3, c4 = st.columns(2)
with c3:
    st.markdown("**Average latency by model**")
    lat = by_model.dropna(subset=["avg_latency_ms"]).sort_values("avg_latency_ms")
    fig = go.Figure(go.Bar(
        y=lat["model_id"], x=lat["avg_latency_ms"] / 1000, orientation="h",
        marker=dict(color=SERIES_1, cornerradius=4), width=0.5,
        text=[f"{v / 1000:.1f} s" for v in lat["avg_latency_ms"]], textposition="outside", cliponaxis=False,
        customdata=(lat[["p95_latency_ms"]] / 1000).to_numpy(),
        hovertemplate="%{y}: avg %{x:.2f} s, p95 %{customdata[0]:.2f} s<extra></extra>",
    ))
    plotly_layout(fig, height=260, showlegend=False)
    fig.update_xaxes(title="Seconds", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

with c4:
    st.markdown("**Feedback by model**")
    fb = by_model[(by_model["satisfied"] + by_model["not_satisfied"]) > 0]
    if fb.empty:
        st.caption("No feedback yet.")
    else:
        fig = go.Figure()
        for col, name, color in (("satisfied", "👍 Satisfied", STATUS_GOOD),
                                 ("not_satisfied", "👎 Not satisfied", STATUS_CRITICAL)):
            fig.add_trace(go.Bar(y=fb["model_id"], x=fb[col], name=name, orientation="h",
                                 marker=dict(color=color, line=dict(color="white", width=2)), width=0.5,
                                 hovertemplate=f"%{{y}}: %{{x}} {name[2:].lower()}<extra></extra>"))
        plotly_layout(fig, height=260, barmode="stack",
                      legend=dict(orientation="h", y=1.12, x=0, font=dict(color=INK_2)))
        fig.update_xaxes(title="Answers", rangemode="tozero", dtick=1)
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

st.markdown("**Tokens by model**")
tok = by_model[by_model["calls"] > 0].sort_values("output_tokens")
fig = go.Figure()
for col, name, color in (("input_tokens", "Input tokens", SERIES_1), ("output_tokens", "Output tokens", SERIES_2)):
    fig.add_trace(go.Bar(y=tok["model_id"], x=tok[col], name=name, orientation="h",
                         marker=dict(color=color, line=dict(color="white", width=2)), width=0.5,
                         hovertemplate=f"%{{y}}: %{{x:,}} {name.lower()}<extra></extra>"))
plotly_layout(fig, height=220, barmode="stack", legend=dict(orientation="h", y=1.18, x=0, font=dict(color=INK_2)))
fig.update_xaxes(title="Tokens", rangemode="tozero")
st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

# ----------------------------------------------------------------- per-request table
st.subheader("Every request")
req = pd.DataFrame(data["requests"])
table = pd.DataFrame({
    "Time (UTC)": req["created_at"].str.replace("T", " ").str[:19],
    "Prompt #": req["prompt_id"],
    "Prompt": req["english_text"].str.slice(0, 80),
    "Complexity": req["complexity"],
    "Optimize for": req["preference"].map(PREFERENCES).fillna(req["preference"]),
    "Recommended": req["recommended_model"],
    "Model": req["model_id"],
    "How": req["route_reason"].map(ROUTE_REASON_LABEL).fillna(req["route_reason"]),
    "Status": req["status"],
    "Input tokens": req["input_tokens"],
    "Output tokens": req["output_tokens"],
    "Cost (USD)": req["cost_usd"],
    "GPT-4o cost (USD)": req["baseline_cost_usd"],
    "Latency (ms)": req["latency_ms"],
    "Routing decision (ms)": (req["classification_ms"].fillna(0) + req["routing_ms"].fillna(0)).round(1),
    "Feedback": req["feedback"],
    "Error": req["error"],
}).iloc[::-1]
st.dataframe(
    table, hide_index=True, width="stretch",
    column_config={
        "Cost (USD)": st.column_config.NumberColumn(format="$%.6f"),
        "GPT-4o cost (USD)": st.column_config.NumberColumn(format="$%.6f"),
        "Latency (ms)": st.column_config.NumberColumn(format="%.0f"),
    },
)
st.download_button("Download as CSV", table.to_csv(index=False).encode("utf-8"),
                   file_name="intelliroute_requests.csv", mime="text/csv")
