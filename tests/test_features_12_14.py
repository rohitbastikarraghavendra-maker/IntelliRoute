"""Dashboard analytics, routing preferences, budget guard, history and caching."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fakes import FakeProvider
from intelliroute.config import get_settings
from intelliroute.llm.providers import CONCISE_SYSTEM_PROMPT
from intelliroute.routing.router import TOKEN_SAVER_MAX_OUTPUT, Router
from intelliroute.services.cache import ResponseCache, normalise, numbers
from intelliroute.storage.db import Database
from test_routing import FLASH_LITE, GPT4O, LLAMA, MINI, TEST_MODELS, make_router

S = get_settings()


# ----------------------------------------------------------------- preferences (feature 13)
def test_quality_preference_picks_strongest_model():
    router = make_router()
    for c in ("low", "medium", "high"):
        assert router.rank("x", c, "quality").recommended_model == GPT4O


def test_tokens_preference_halves_expected_output():
    router = make_router()
    normal = router.rank("x", "medium", "cost").candidates[0].est_output_tokens
    saver = router.rank("x", "medium", "tokens").candidates[0].est_output_tokens
    assert saver == normal // 2


def test_unknown_preference_rejected():
    with pytest.raises(ValueError):
        make_router().rank("x", "low", "cheapest-ever")


def test_budget_exhausted_disables_paid_models_only():
    providers = {"ollama": FakeProvider(), "gemini": FakeProvider(), "openai": FakeProvider()}
    router = Router(TEST_MODELS, providers, budget_exhausted=lambda: True)
    status = {c.model_id: c for c in router.rank("x", "low").candidates}
    assert status[LLAMA].available
    assert not status[MINI].available and "budget" in status[MINI].unavailable_reason.lower()
    assert router.rank("x", "low").recommended_model == LLAMA


# ----------------------------------------------------------------- cache (feature 14)
def test_normalise_and_numbers():
    assert normalise("  What's the Capital of FRANCE?? ") == "what s the capital of france"
    assert numbers("what is 15 + 27.5") == ["15", "27.5"]


def _seed(db, text, embedding, feedback=None, route_reason="initial"):
    analysis = {"input_mode": "text", "original_text": text, "language": {"code": "en-IN"}, "english_text": text,
                "complexity": {"label": "low", "confidence": 0.9, "probabilities": {}}, "timings": {"total_ms": 1}}
    pid = db.create_prompt(analysis, {"recommended_model": MINI}, embedding)
    rid = db.create_response(prompt_id=pid, attempt_no=1, model_id=MINI, provider="openai", route_reason=route_reason,
                             was_recommended=1, status="ok", response_text=f"answer to {text}", input_tokens=10,
                             output_tokens=20, cost_usd=0.0001, baseline_cost_usd=0.001, latency_ms=900)
    if feedback is not None:
        db.set_feedback(rid, feedback, None)
    return pid, rid


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_cache_exact_and_semantic_hits(tmp_path):
    db = Database(tmp_path / "c.db")
    cache = ResponseCache(db, similarity=0.97)
    _, rid = _seed(db, "What is the capital of France?", unit([1, 0, 0]))
    hit = cache.lookup("what is the capital of france", unit([0, 1, 0]))
    assert hit["kind"] == "exact" and hit["source_response_id"] == rid
    hit = cache.lookup("Tell me France's capital city", unit([1, 0.05, 0]))
    assert hit["kind"] == "semantic" and hit["similarity"] >= 0.97
    assert cache.lookup("Something unrelated", unit([0, 0, 1])) is None


def test_cache_requires_same_numbers(tmp_path):
    db = Database(tmp_path / "c.db")
    cache = ResponseCache(db, similarity=0.9)
    _seed(db, "What is 15 plus 27?", unit([1, 0, 0]))
    assert cache.lookup("What is 15 plus 28?", unit([1, 0.01, 0])) is None
    assert cache.lookup("what's 15 plus 27", unit([1, 0.01, 0]))["kind"] == "semantic"


def test_cache_skips_rejected_and_cached_answers(tmp_path):
    db = Database(tmp_path / "c.db")
    cache = ResponseCache(db)
    _seed(db, "Who wrote Hamlet?", unit([1, 0, 0]), feedback=False)
    _seed(db, "Who painted the Mona Lisa?", unit([0, 1, 0]), route_reason="cache")
    assert cache.lookup("Who wrote Hamlet?", unit([1, 0, 0])) is None
    assert cache.lookup("Who painted the Mona Lisa?", unit([0, 1, 0])) is None


def test_cache_disabled(tmp_path):
    db = Database(tmp_path / "c.db")
    _seed(db, "hi", unit([1, 0, 0]))
    assert ResponseCache(db, enabled=False).lookup("hi", unit([1, 0, 0])) is None


def test_old_database_is_migrated(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE prompts (id INTEGER PRIMARY KEY, created_at TEXT, input_mode TEXT, original_text TEXT, "
                "language_code TEXT, english_text TEXT, complexity TEXT, confidence REAL, probabilities TEXT, "
                "recommended_model TEXT, routing TEXT, analysis_ms REAL)")
    con.commit()
    con.close()
    Database(path)
    cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(prompts)")}
    assert {"preference", "embedding", "routing_ms"} <= cols


# ----------------------------------------------------------------- API
@pytest.fixture()
def client():
    from intelliroute.api.main import app
    with TestClient(app) as c:
        c.app.state.inference.providers.update({"ollama": FakeProvider(False, reason="Ollama is not running"),
                                                "gemini": FakeProvider(), "openai": FakeProvider()})
        yield c


def analyze(client, text, preference="balanced"):
    r = client.post("/analyze/text", json={"text": text, "preference": preference})
    assert r.status_code == 200, r.text
    return r.json()


def test_tokens_preference_sends_concise_instruction(client):
    a = analyze(client, "Explain how vaccines work in the human body", "tokens")
    assert a["routing"]["preference"] == "tokens"
    model = a["routing"]["recommended_model"]
    client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": model})
    provider = client.app.state.inference.providers[client.app.state.router.get(model).provider]
    call = provider.calls[-1]
    assert call["system_prompt"] == CONCISE_SYSTEM_PROMPT
    assert call["max_tokens"] == TOKEN_SAVER_MAX_OUTPUT[a["complexity"]["label"]]


def test_reroute_changes_preference_and_is_used_by_generate(client):
    a = analyze(client, "Explain how vaccines work in the human body", "balanced")
    r = client.post(f"/prompts/{a['prompt_id']}/route", json={"preference": "quality"})
    assert r.status_code == 200, r.text
    routing = r.json()["routing"]
    assert routing["preference"] == "quality" and routing["weights"]["cost"] == 0
    stored = client.get(f"/prompts/{a['prompt_id']}").json()
    assert stored["preference"] == "quality"
    assert stored["recommended_model"] == routing["recommended_model"]

    # Switching to token saver after analysis must change how the answer is generated.
    client.post(f"/prompts/{a['prompt_id']}/route", json={"preference": "tokens"})
    model = client.get(f"/prompts/{a['prompt_id']}").json()["recommended_model"]
    client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": model})
    provider = client.app.state.inference.providers[client.app.state.router.get(model).provider]
    assert provider.calls[-1]["system_prompt"] == CONCISE_SYSTEM_PROMPT

    assert client.post(f"/prompts/{a['prompt_id']}/route", json={"preference": "nope"}).status_code == 422
    assert client.post("/prompts/999999/route", json={"preference": "cost"}).status_code == 404


def test_transcribe_then_analyze_as_voice(client, monkeypatch):
    from intelliroute.services.sarvam import Transcription
    sarvam = client.app.state.pipeline.sarvam
    monkeypatch.setattr(sarvam, "transcribe", lambda audio, **kw: Transcription("What is photosynthesis?", "en-IN", 0.9))
    r = client.post("/transcribe", files={"file": ("a.wav", b"RIFF....", "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json()["transcript"] == "What is photosynthesis?" and r.json()["language_name"] == "English"
    a = client.post("/analyze/text", json={"text": r.json()["transcript"], "input_mode": "voice"}).json()
    assert a["input_mode"] == "voice"
    assert client.post("/transcribe", files={"file": ("a.wav", b"", "audio/wav")}).status_code == 422


def test_cache_offer_and_use(client):
    text = "What is the boiling point of mercury in kelvin, approximately?"
    first = analyze(client, text)
    sent = client.post("/generate", json={"prompt_id": first["prompt_id"],
                                          "model_id": first["routing"]["recommended_model"]}).json()

    again = analyze(client, text.upper())
    hit = again["cache"]
    assert hit and hit["kind"] == "exact" and hit["source_response_id"] == sent["response_id"]

    cached = client.post("/cache/use", json={"prompt_id": again["prompt_id"],
                                             "source_response_id": hit["source_response_id"],
                                             "similarity": hit["similarity"]}).json()
    assert cached["route_reason"] == "cache" and cached["usage"]["cost_usd"] == 0
    assert cached["text"] == sent["text"]

    # A rejected answer is no longer offered.
    client.post(f"/responses/{sent['response_id']}/feedback", json={"satisfied": False})
    assert analyze(client, text)["cache"] is None


def test_analytics_budget_and_history(client):
    a = analyze(client, "Write a haiku about the monsoon in Kerala")
    r = client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": a["routing"]["recommended_model"]})
    client.post(f"/responses/{r.json()['response_id']}/feedback", json={"satisfied": True, "comment": "lovely"})

    data = client.get("/analytics").json()
    s = data["summary"]
    assert s["prompts"] >= 1 and s["model_calls"] >= 1
    assert s["total_cost_usd"] <= s["baseline_cost_usd"]
    assert data["timeline"] and data["by_model"] and data["requests"]
    assert set(data["by_complexity"]) == {"low", "medium", "high"}

    budget = client.get("/budget").json()
    assert budget["status"] in {"ok", "warning", "exceeded"} and budget["limit_usd"] == S.budget_limit_usd

    found = client.get("/history", params={"q": "monsoon in Kerala"}).json()["results"]
    assert found and found[0]["id"] == a["prompt_id"]
    assert found[0]["responses"][0]["feedback_comment"] == "lovely"
    assert client.get("/history", params={"q": "zzzz-no-such-text"}).json()["results"] == []
    assert client.get("/history", params={"complexity": "extreme"}).status_code == 422
