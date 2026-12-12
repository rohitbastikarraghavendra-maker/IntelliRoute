"""History (feature 14): search past prompts and answers."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import COMPLEXITY_STYLE, PREFERENCES, ROUTE_REASON_LABEL, api_get, fmt_usd  # noqa: E402

st.set_page_config(page_title="IntelliRoute · History", page_icon="🕘", layout="wide")
st.title("🕘 History")
st.caption("Search earlier prompts and answers. Matching prompts are also offered as cached answers on the router page.")

models, _ = api_get("/models")
model_ids = [m["id"] for m in (models or {}).get("models", [])]

c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
query = c1.text_input("Search prompts and answers", placeholder="e.g. TCP, capital, python…")
complexity = c2.selectbox("Complexity", ["", "low", "medium", "high"],
                          format_func=lambda v: "Any" if not v else COMPLEXITY_STYLE[v]["label"])
model_id = c3.selectbox("Model", [""] + model_ids, format_func=lambda v: v or "Any")
feedback = c4.selectbox("Feedback", ["", "satisfied", "not_satisfied"],
                        format_func=lambda v: {"": "Any", "satisfied": "👍 Satisfied",
                                               "not_satisfied": "👎 Not satisfied"}[v])

params = {"q": query, "limit": 100}
for key, value in (("complexity", complexity), ("model_id", model_id), ("feedback", feedback)):
    if value:
        params[key] = value
data, err = api_get("/history", params)
if err:
    st.error(f"Could not load history: {err}")
    st.stop()

results = data["results"]
st.caption(f"{len(results)} prompt(s)" + (" (showing the latest 100)" if len(results) == 100 else ""))
if not results:
    st.info("Nothing found." if any(params.get(k) for k in ("q", "complexity", "model_id", "feedback"))
            else "No prompts yet.")

for p in results:
    ok = [r for r in p["responses"] if r["status"] == "ok"]
    final = ok[-1] if ok else None
    spent = sum(r["cost_usd"] or 0 for r in ok)
    head = (f"#{p['id']} · {p['created_at'][:16].replace('T', ' ')} · "
            f"{COMPLEXITY_STYLE[p['complexity']]['label']} · "
            f"{final['model_id'] if final else 'not sent'} · {fmt_usd(spent)} — {p['original_text'][:90]}")
    with st.expander(head):
        st.markdown(f"**Prompt** ({p['language_code']}, {p['input_mode']}): {p['original_text']}")
        if p["english_text"] != p["original_text"]:
            st.markdown(f"**English:** {p['english_text']}")
        st.caption(f"Optimized for {PREFERENCES.get(p['preference'], p['preference'])} · "
                   f"recommended {p['recommended_model']} · complexity {p['complexity']} "
                   f"({p['confidence']:.0%})")
        if not p["responses"]:
            st.caption("No answer was requested for this prompt.")
        for r in p["responses"]:
            how = ROUTE_REASON_LABEL.get(r["route_reason"], r["route_reason"])
            if r["status"] != "ok":
                st.warning(f"Attempt {r['attempt_no']} · {r['model_id']} · {how}: failed ({r['error']})")
                continue
            fb = {"satisfied": "👍", "not_satisfied": "👎"}.get(r["feedback"] or "", "")
            st.markdown(f"**Answer {r['attempt_no']} · {r['model_id']}** · {how} · "
                        f"{r['input_tokens']} in / {r['output_tokens']} out · {fmt_usd(r['cost_usd'])} · "
                        f"{(r['latency_ms'] or 0) / 1000:.2f} s {fb}")
            if r.get("feedback_comment"):
                st.caption(f"Feedback comment: {r['feedback_comment']}")
            st.markdown(r["translated_text"] or r["response_text"])
            st.divider()
