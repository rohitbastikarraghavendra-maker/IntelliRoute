"""IntelliRoute Streamlit frontend: the router page.

Flow: prompt (text or voice) -> analysis, cache check and routing decision -> user confirms or
changes the model (or uses the cached answer) -> Send -> answer -> feedback -> if not satisfied,
escalate or pick another model. The Dashboard and History pages live in frontend/pages/.

Run from the project root (with the backend already running):
    .venv\\Scripts\\python -m streamlit run frontend\\streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    API_URL, COMPLEXITY_STYLE, PREFERENCE_HELP, PREFERENCES, PROVIDER_LABEL, ROUTE_REASON_LABEL,
    api_get, api_post, budget_widget, fmt_usd, plotly_layout,
)

st.set_page_config(page_title="IntelliRoute", page_icon="🧭", layout="wide")


@st.cache_data(ttl=10, show_spinner=False)
def get_health():
    return api_get("/health")


@st.cache_data(ttl=3600, show_spinner=False)
def get_languages() -> dict[str, str]:
    data, _ = api_get("/languages")
    if not data:
        return {"en-IN": "English"}
    return {item["code"]: item["name"] for item in data["languages"]}


# ----------------------------------------------------------------- state
st.session_state.setdefault("input_mode", "text")
st.session_state.setdefault("analysis", None)
st.session_state.setdefault("attempts", [])      # generate() / cache results for the current prompt
st.session_state.setdefault("feedback", {})      # response_id -> feedback() result
st.session_state.setdefault("flash_error", None)
st.session_state.setdefault("preference", "balanced")


def set_mode(mode: str) -> None:
    st.session_state.input_mode = mode


def new_analysis(data: dict | None) -> None:
    st.session_state.analysis = data
    st.session_state.attempts = []
    st.session_state.feedback = {}
    get_health.clear()


# ----------------------------------------------------------------- sidebar
health, health_error = get_health()
languages = get_languages()

with st.sidebar:
    st.header("Settings")
    preference = st.radio(
        "Optimize for",
        list(PREFERENCES),
        format_func=PREFERENCES.get,
        key="preference",
        help="Changes how the router scores models. Applies to the next prompt you analyze.",
    )
    st.caption(PREFERENCE_HELP[preference])
    input_language = st.selectbox(
        "Prompt language",
        ["auto"] + list(languages),
        format_func=lambda c: "Auto-detect" if c == "auto" else languages.get(c, c),
        help="Leave on Auto-detect unless detection gets your language wrong.",
    )
    output_language = st.selectbox(
        "Response language",
        ["same"] + list(languages),
        format_func=lambda c: "Same as prompt" if c == "same" else languages.get(c, c),
        help="Models answer in English; the answer is then translated into this language.",
    )

    st.divider()
    if health_error or not health:
        st.error(f"Backend offline at {API_URL}")
        st.caption("Start it with:  python -m uvicorn intelliroute.api.main:app")
    else:
        budget_widget(health.get("budget"))
        st.subheader("System status")
        if health["sarvam_configured"]:
            st.success("Sarvam API key configured")
        else:
            st.warning("Sarvam key missing: English text only. Add SARVAM_API_KEY to .env.")
        st.markdown("**Models**")
        for m in health["models"]:
            icon = "🟢" if m["available"] else "⚪"
            st.markdown(f"{icon} {m['display_name']}" + ("" if m["available"] else f"  \n<small>{m['reason']}</small>"),
                        unsafe_allow_html=True)
        clf = health["classifier"]
        accs = clf.get("test_accuracy") or {}
        st.caption(
            f"Classifier: `{clf['name']}` · trained on {clf.get('n_samples')} prompts"
            + "".join(f" · {name} test accuracy {acc:.0%}" for name, acc in accs.items())
        )


def resolved_output_language() -> str:
    if output_language == "same":
        analysis = st.session_state.analysis
        return analysis["language"]["code"] if analysis else "en-IN"
    return output_language


# ----------------------------------------------------------------- header + input
st.title("🧭 IntelliRoute")
st.caption("Quality-aware LLM routing for cost-optimized AI inference")

col_text, col_voice = st.columns(2)
col_text.button("⌨️  Text prompt", width="stretch",
                type="primary" if st.session_state.input_mode == "text" else "secondary",
                on_click=set_mode, args=("text",))
col_voice.button("🎤  Voice prompt", width="stretch",
                 type="primary" if st.session_state.input_mode == "voice" else "secondary",
                 on_click=set_mode, args=("voice",))

if st.session_state.input_mode == "text":
    with st.form("text_prompt", clear_on_submit=False):
        prompt = st.text_area(
            "Your prompt",
            height=130,
            placeholder="Type in English or any of 22 Indian languages, e.g. ಬೆಂಗಳೂರಿನ ಇತಿಹಾಸವನ್ನು ವಿವರಿಸಿ",
        )
        submitted = st.form_submit_button("Analyze prompt", type="primary")
    if submitted:
        if not prompt.strip():
            st.warning("Please enter a prompt.")
        else:
            with st.spinner("Detecting language, translating, classifying and routing…"):
                data, err = api_post("/analyze/text", json={"text": prompt, "source_language": input_language,
                                                            "preference": preference})
            new_analysis(data)
            if err:
                st.error(err)
else:
    st.caption("Speak in English or any supported Indian language. Keep recordings under about 30 seconds.")
    audio = st.audio_input("Record your prompt")
    if st.button("Analyze voice prompt", type="primary", disabled=audio is None):
        stt_language = "unknown" if input_language == "auto" else input_language
        with st.spinner("Transcribing, translating, classifying and routing…"):
            data, err = api_post(
                "/analyze/voice",
                files={"file": ("prompt.wav", audio.getvalue(), audio.type or "audio/wav")},
                data={"language_code": stt_language, "preference": preference},
            )
        new_analysis(data)
        if err:
            st.error(err)


# ----------------------------------------------------------------- actions
def send(model_id: str, route_reason: str | None) -> None:
    analysis = st.session_state.analysis
    payload = {"prompt_id": analysis["prompt_id"], "model_id": model_id,
               "response_language": resolved_output_language()}
    if route_reason:
        payload["route_reason"] = route_reason
    with st.spinner("Waiting for the model's answer…"):
        data, err = api_post("/generate", json=payload)
    if err:
        st.session_state.flash_error = err
    else:
        st.session_state.attempts.append(data)
    get_health.clear()


def use_cache(hit: dict) -> None:
    analysis = st.session_state.analysis
    data, err = api_post("/cache/use", json={
        "prompt_id": analysis["prompt_id"], "source_response_id": hit["source_response_id"],
        "similarity": hit["similarity"], "response_language": resolved_output_language(),
    })
    if err:
        st.session_state.flash_error = err
    else:
        st.session_state.attempts.append(data)


def give_feedback(response_id: int, satisfied: bool, comment: str) -> None:
    data, err = api_post(f"/responses/{response_id}/feedback", json={"satisfied": satisfied, "comment": comment})
    if err:
        st.session_state.flash_error = err
    else:
        st.session_state.feedback[response_id] = data


# ----------------------------------------------------------------- rendering
def probability_chart(probabilities: dict[str, float]) -> go.Figure:
    labels = ["low", "medium", "high"]
    fig = go.Figure(go.Bar(
        x=[probabilities.get(l, 0) for l in labels],
        y=[COMPLEXITY_STYLE[l]["label"] for l in labels],
        orientation="h",
        marker=dict(color=[COMPLEXITY_STYLE[l]["fill"] for l in labels], cornerradius=4),
        text=[f"{probabilities.get(l, 0):.0%}" for l in labels],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        width=0.55,
    ))
    plotly_layout(fig, height=170, showlegend=False)
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", showgrid=True)
    return fig


def render_analysis(r: dict) -> None:
    for w in r.get("warnings", []):
        st.warning(w)
    complexity = r["complexity"]
    style = COMPLEXITY_STYLE[complexity["label"]]
    lang = r["language"]
    t = r["timings"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Input", "Voice" if r["input_mode"] == "voice" else "Text")
    m2.metric("Detected language", lang["name"], help=f"Method: {lang['detection_method']}")
    m3.metric("Translated to English", "Yes" if r["translation"]["applied"] else "Not needed")
    m4.metric("Routing decision time", f"{t.get('classification_ms', 0) + t.get('routing_ms', 0):.0f} ms",
              help="Complexity classification + model scoring (target: under 300 ms)")

    if r["translation"]["applied"] or r["input_mode"] == "voice":
        left, right = st.columns(2)
        left.markdown("**Original prompt**" + (" (transcribed from voice)" if r["input_mode"] == "voice" else ""))
        left.info(r["original_text"])
        right.markdown("**English text used for routing**")
        right.info(r["english_text"])

    st.subheader("1 · Prompt complexity")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(
            f"<div style='padding:1.1rem;border-radius:0.6rem;background:{style['fill']};color:{style['ink']};"
            f"text-align:center'><div style='font-size:0.9rem;opacity:0.85'>Classified as</div>"
            f"<div style='font-size:2rem;font-weight:700'>{style['label']}</div>"
            f"<div style='font-size:0.9rem'>probability {complexity['confidence']:.0%}</div></div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Classifier: `{complexity['classifier']}` (sentence embedding + learned model). "
                   "The label minimises expected misrouting cost, so a hard prompt is not sent to a weak model "
                   "on a coin flip.")
    with c2:
        st.plotly_chart(probability_chart(complexity["probabilities"]), width="stretch",
                        config={"displayModeBar": False})
    with st.expander("Structural features and timing"):
        f1, f2 = st.columns(2)
        f1.dataframe([{"feature": k, "value": v} for k, v in complexity["features"].items()],
                     hide_index=True, width="stretch")
        f2.dataframe([{"stage": k.removesuffix("_ms").replace("_", " "), "ms": v} for k, v in t.items()],
                     hide_index=True, width="stretch")


def render_cache_offer(hit: dict) -> None:
    kind = "Same prompt" if hit["kind"] == "exact" else f"Very similar prompt (similarity {hit['similarity']:.2f})"
    age = hit["age_minutes"]
    age_text = f"{age:.0f} min ago" if age < 120 else f"{age / 60:.0f} h ago"
    st.markdown(
        f"<div style='padding:0.8rem 1rem;border-radius:0.6rem;border:1px solid #c2c2c2;margin-bottom:0.6rem'>"
        f"⚡ <b>Cached answer available</b>: {kind}, answered by <b>{hit['model_id']}</b> {age_text}.<br>"
        f"<small>Earlier prompt: <i>{hit['source_prompt']}</i></small></div>",
        unsafe_allow_html=True,
    )
    with st.expander("Preview cached answer"):
        st.markdown(hit["preview"] + ("…" if len(hit["preview"]) >= 300 else ""))
    if st.button("⚡ Use cached answer (free, instant)", key="use_cache"):
        use_cache(hit)
        st.rerun()


def render_routing(r: dict) -> None:
    routing = r["routing"]
    candidates = routing["candidates"]
    by_id = {c["model_id"]: c for c in candidates}
    recommended = routing["recommended_model"]

    st.subheader("2 · Model routing")
    if recommended:
        rec = by_id[recommended]
        st.markdown(
            f"<div style='padding:0.9rem 1.1rem;border-radius:0.6rem;border:2px solid #257de0;"
            f"background:rgba(37,125,224,0.07)'><span style='opacity:0.75'>Routed to</span> "
            f"<span style='font-size:1.4rem;font-weight:700'>➜ {rec['display_name']}</span> "
            f"<span style='opacity:0.75'>({PROVIDER_LABEL.get(rec['provider'], rec['provider'])})</span><br>"
            f"<small>Optimizing for <b>{PREFERENCES.get(routing['preference'], routing['preference'])}</b>. "
            f"{routing['reason']} Estimated cost {fmt_usd(rec['est_cost_usd'])}, "
            f"about {rec['est_latency_ms'] / 1000:.1f} s.</small></div>",
            unsafe_allow_html=True,
        )
    else:
        st.error(routing["reason"])

    w = routing["weights"]
    st.caption(
        f"Selection score  S = {w['quality']}·Quality − {w['cost']}·Cost − {w['latency']}·Latency "
        f"(cost on a log scale and latency normalised to 0–1 across available models). "
        f"Only models with expected quality ≥ {routing['min_quality']:.2f} are eligible."
    )
    st.dataframe(
        [{
            "Model": c["display_name"],
            "Provider": PROVIDER_LABEL.get(c["provider"], c["provider"]),
            "Expected quality": c["expected_quality"],
            "Est. cost": fmt_usd(c["est_cost_usd"]),
            "Est. latency (s)": round(c["est_latency_ms"] / 1000, 2),
            "Score": c["score"],
            "Status": c["status"] if c["available"] else f"unavailable: {c['unavailable_reason']}",
        } for c in candidates],
        hide_index=True, width="stretch",
    )

    if st.session_state.attempts:
        return
    if r.get("cache"):
        render_cache_offer(r["cache"])
    available = [c["model_id"] for c in candidates if c["available"]]
    if not available:
        return
    choice = st.selectbox(
        "Send to model (you can change the routed model)",
        available,
        index=available.index(recommended) if recommended in available else 0,
        format_func=lambda m: by_id[m]["display_name"] + ("  ★ recommended" if m == recommended else ""),
    )
    if st.button("Send ➤", type="primary"):
        send(choice, None)
        st.rerun()


def render_attempt(a: dict, is_latest: bool) -> None:
    model = a["model"]
    title = f"#### Answer {a['attempt_no']} · {model['display_name']}"
    if a["route_reason"] == "cache":
        title += " ⚡ cached"
    st.markdown(title)
    st.caption(f"{PROVIDER_LABEL.get(model['provider'], model['provider'])} · "
               f"{ROUTE_REASON_LABEL.get(a['route_reason'], a['route_reason'])}")
    for failed in a.get("failed_attempts", []):
        st.warning(f"{failed['display_name']} failed ({failed['error']}). Fell back automatically.")
    for w in a.get("warnings", []):
        st.warning(w)

    if a.get("translated_text"):
        st.markdown(a["translated_text"])
        with st.expander("English answer from the model"):
            st.markdown(a["text"])
    else:
        st.markdown(a["text"])
    if a.get("finish_reason") in {"length", "MAX_TOKENS"}:
        st.caption("The answer reached the length limit and may be cut off.")

    u = a["usage"]
    k1, k2, k3, k4, k5 = st.columns(5)
    if a["route_reason"] == "cache":
        k1.metric("Model call", "None")
        k2.metric("Tokens", 0)
        k3.metric("Cost", "$0", help=f"Avoided {fmt_usd(a['cache']['avoided_cost_usd'])} on the routed model.")
        k4.metric("Latency", f"{u['latency_ms']:.0f} ms")
        k5.metric("Saved vs GPT-4o", "100%")
    else:
        saving = (1 - u["cost_usd"] / u["baseline_cost_usd"]) if u["baseline_cost_usd"] else None
        k1.metric("Input tokens", u["input_tokens"])
        k2.metric("Output tokens", u["output_tokens"])
        k3.metric("Cost", fmt_usd(u["cost_usd"]))
        k4.metric("Latency", f"{u['latency_ms'] / 1000:.2f} s")
        k5.metric("Saved vs GPT-4o", f"{saving:.0%}" if saving is not None else "-",
                  help=f"GPT-4o would have cost {fmt_usd(u['baseline_cost_usd'])} for the same tokens.")

    if is_latest:
        render_feedback(a)


def render_feedback(a: dict) -> None:
    rid = a["response_id"]
    result = st.session_state.feedback.get(rid)
    if result is None:
        st.markdown("**Was this answer satisfactory?**")
        comment = st.text_input("Comment (optional)", key=f"comment_{rid}")
        b1, b2, _ = st.columns([1, 1, 3])
        if b1.button("👍 Satisfied", key=f"yes_{rid}", width="stretch"):
            give_feedback(rid, True, comment)
            st.rerun()
        if b2.button("👎 Not satisfied", key=f"no_{rid}", width="stretch"):
            give_feedback(rid, False, comment)
            st.rerun()
        return

    if result["feedback"] == "satisfied":
        st.success("Thanks for the feedback!")
        return

    st.info("Sorry the answer wasn't good enough. What would you like to do?")
    nxt = result.get("next_model")
    if nxt:
        if st.button(f"⬆️ Route to the next model: {nxt['display_name']}", key=f"esc_{rid}", type="primary"):
            send(nxt["id"], "escalation")
            st.rerun()
    else:
        st.caption("This was already the strongest available model for this prompt.")
    alternatives = result.get("alternatives", [])
    if alternatives:
        names = {m["id"]: m["display_name"] for m in alternatives}
        c1, c2 = st.columns([3, 1])
        pick = c1.selectbox("Or choose a model yourself", list(names), format_func=names.get, key=f"pick_{rid}")
        c2.write("")
        if c2.button("Send to this model", key=f"pick_send_{rid}", width="stretch"):
            send(pick, "user_choice")
            st.rerun()


if st.session_state.flash_error:
    st.error(st.session_state.flash_error)
    st.session_state.flash_error = None

if st.session_state.analysis:
    st.divider()
    render_analysis(st.session_state.analysis)
    render_routing(st.session_state.analysis)
    if st.session_state.attempts:
        st.subheader("3 · Answers")
        lang = languages.get(resolved_output_language(), resolved_output_language())
        st.caption(f"Response language: {lang}")
        for i, attempt in enumerate(st.session_state.attempts):
            render_attempt(attempt, is_latest=i == len(st.session_state.attempts) - 1)
            st.divider()
