import json

import httpx
import pytest

from fakes import FakeProvider
from intelliroute.config import get_settings
from intelliroute.llm.providers import GeminiProvider, OllamaProvider, OpenAIProvider, ProviderError
from intelliroute.routing.registry import ModelSpec, default_models
from intelliroute.routing.router import Router
from intelliroute.storage.db import Database

S = get_settings()
LLAMA, FLASH_LITE, MINI, GPT4O = "local-small", "cloud-lite", "cloud-mid", "cloud-strong"

# A fixed registry so these tests check the routing logic, not the current price list.
TEST_MODELS = [
    ModelSpec(LLAMA, "Local small", "ollama", 1, True, 0.0, 0.0,
              {"low": 0.80, "medium": 0.55, "high": 0.30}, 300, 25),
    ModelSpec(FLASH_LITE, "Cloud lite", "gemini", 1, False, 0.10, 0.40,
              {"low": 0.86, "medium": 0.70, "high": 0.45}, 500, 5),
    ModelSpec(MINI, "Cloud mid", "openai", 2, False, 0.15, 0.60,
              {"low": 0.90, "medium": 0.82, "high": 0.62}, 600, 12.5),
    ModelSpec(GPT4O, "Cloud strong", "openai", 3, False, 2.50, 10.00,
              {"low": 0.93, "medium": 0.90, "high": 0.85}, 700, 16.7),
]


def make_router(ollama=True, gemini=True, openai=True, models=TEST_MODELS):
    providers = {"ollama": FakeProvider(ollama), "gemini": FakeProvider(gemini), "openai": FakeProvider(openai)}
    return Router(models, providers)


def test_default_registry_sends_high_complexity_to_strongest_model():
    router = make_router(models=default_models(S))
    assert router.rank("Design a distributed system", "high").recommended_model == S.openai_high_model


@pytest.mark.parametrize("complexity,expected", [("low", LLAMA), ("medium", MINI), ("high", GPT4O)])
def test_routes_follow_phase1_hierarchy_when_all_available(complexity, expected):
    assert make_router().rank("Some prompt text", complexity).recommended_model == expected


def test_preferences_change_the_low_complexity_route():
    router = make_router()
    assert router.rank("What is RAM?", "low", "cost").recommended_model == LLAMA      # free local model
    assert router.rank("What is RAM?", "low", "speed").recommended_model == FLASH_LITE  # fastest
    assert router.rank("Explain TCP vs UDP", "medium", "quality").recommended_model == GPT4O


def test_low_without_ollama_uses_cheap_cloud_model():
    decision = make_router(ollama=False).rank("What is RAM?", "low")
    assert decision.recommended_model == FLASH_LITE
    llama = next(c for c in decision.candidates if c.model_id == LLAMA)
    assert llama.status == "unavailable" and llama.score is None


def test_models_below_quality_bar_are_not_eligible():
    decision = make_router().rank("Design a distributed database", "high")
    statuses = {c.model_id: c.status for c in decision.candidates}
    assert statuses[GPT4O] == "recommended"
    assert statuses[LLAMA] == statuses[MINI] == "below quality bar"


def test_no_models_available():
    decision = make_router(False, False, False).rank("hello", "low")
    assert decision.recommended_model is None


def test_strongest_used_when_none_reach_bar():
    decision = make_router(openai=False).rank("Prove a theorem", "high")
    assert decision.recommended_model == FLASH_LITE  # strongest available for high


def test_next_model_escalates_to_cheapest_stronger():
    router = make_router(ollama=False)
    assert router.next_model("low", {FLASH_LITE}, FLASH_LITE).id == MINI
    assert router.next_model("medium", {MINI}, MINI).id == GPT4O
    assert router.next_model("high", {GPT4O}, GPT4O) is None


def test_observed_latency_replaces_prior():
    router = make_router()
    router.latency_stats = lambda: {(MINI, "medium"): {"n": 5, "avg_latency_ms": 1234.0}}
    mini = next(c for c in router.rank("x", "medium").candidates if c.model_id == MINI)
    assert mini.latency_source == "observed" and mini.est_latency_ms == 1234.0


def test_routing_is_fast():
    assert make_router().rank("Explain recursion " * 50, "medium").routing_ms < 300


# ----------------------------------------------------------------- provider clients
def transport(handler):
    return httpx.MockTransport(handler)


def test_openai_provider_parses_usage():
    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions" and body["model"] == "gpt-4o-mini"
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 12, "completion_tokens": 3}})

    c = OpenAIProvider("k", transport=transport(handler)).generate("gpt-4o-mini", "hello", 100)
    assert (c.text, c.input_tokens, c.output_tokens, c.finish_reason) == ("Hi", 12, 3, "stop")


def test_gemini_provider_skips_thoughts_and_counts_them():
    def handler(request):
        assert request.url.path == "/v1beta/models/gemini-2.5-flash-lite:generateContent"
        assert request.headers["x-goog-api-key"] == "k"
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "Answer"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "thoughtsTokenCount": 6}})

    c = GeminiProvider("k", transport=transport(handler)).generate("gemini-2.5-flash-lite", "hello", 100)
    assert (c.text, c.input_tokens, c.output_tokens) == ("Answer", 9, 10)


def test_ollama_provider_and_availability():
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})
        return httpx.Response(200, json={"message": {"content": "Local hi"}, "prompt_eval_count": 7,
                                         "eval_count": 2, "done_reason": "stop"})

    p = OllamaProvider(transport=transport(handler))
    assert p.available("llama3.2:3b") == (True, "")
    assert p.available("mistral")[0] is False
    assert p.generate("llama3.2:3b", "hi", 50).text == "Local hi"


def test_provider_retries_then_fails():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    p = OpenAIProvider("k", transport=transport(handler), max_retries=2, backoff_seconds=0)
    with pytest.raises(ProviderError, match="overloaded"):
        p.generate("gpt-4o", "x", 10)
    assert calls["n"] == 3


def test_out_of_credits_is_not_retried_and_blocks_model():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={"error": {"message": "You have no credits remaining.",
                                                   "code": "insufficient_quota"}})

    p = OpenAIProvider("k", transport=transport(handler), max_retries=2, backoff_seconds=0)
    with pytest.raises(ProviderError) as info:
        p.generate("gpt-4o", "x", 10)
    assert info.value.persistent and calls["n"] == 1
    ok, reason = p.available("gpt-4o")
    assert not ok and "credits" in reason
    assert p.available("gpt-4o-mini") == (True, "")


def test_provider_does_not_retry_auth_error():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    with pytest.raises(ProviderError):
        OpenAIProvider("k", transport=transport(handler), backoff_seconds=0).generate("gpt-4o", "x", 10)
    assert calls["n"] == 1


# ----------------------------------------------------------------- storage
def test_database_round_trip(tmp_path):
    db = Database(tmp_path / "t.db")
    analysis = {"input_mode": "text", "original_text": "hi", "language": {"code": "en-IN"}, "english_text": "hi",
                "complexity": {"label": "low", "confidence": 0.9, "probabilities": {"low": 0.9}},
                "timings": {"total_ms": 3}}
    pid = db.create_prompt(analysis, {"recommended_model": MINI})
    assert db.get_prompt(pid)["routing"]["recommended_model"] == MINI
    for i in range(3):
        db.create_response(prompt_id=pid, attempt_no=db.next_attempt_no(pid), model_id=MINI, provider="openai",
                           route_reason="initial", was_recommended=1, status="ok", latency_ms=1000 + i * 100)
    rid = db.list_responses(pid)[-1]["id"]
    db.set_feedback(rid, False, "too short")
    assert db.get_response(rid)["feedback"] == "not_satisfied"
    assert db.latency_stats()[(MINI, "low")] == {"n": 3, "avg_latency_ms": 1100.0}


def test_offline_best_fit_is_reported_with_the_fallback():
    decision = make_router(openai=False).rank("Design a distributed database", "high")
    assert decision.recommended_model == FLASH_LITE
    assert decision.ideal_model == GPT4O
    assert "Cloud strong" in decision.reason and "falling back" in decision.reason


def test_no_ideal_model_when_best_fit_is_online():
    decision = make_router().rank("Design a distributed database", "high")
    assert decision.recommended_model == GPT4O and decision.ideal_model is None
