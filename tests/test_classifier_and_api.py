import pytest
from fastapi.testclient import TestClient

from fakes import FakeProvider
from intelliroute.classifier.model import ComplexityClassifier
from intelliroute.classifier.training import train_and_save
from intelliroute.config import get_settings

S = get_settings()


@pytest.fixture(scope="module")
def classifier(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("model")
    train_and_save(S.dataset_path, {"challenge": S.challenge_dataset_path}, tmp / "m.joblib", tmp / "metrics.json",
                   fast=True, verbose=False)
    return ComplexityClassifier.load(tmp / "m.joblib", tmp / "metrics.json")


def test_classifier_output_shape(classifier):
    result = classifier.predict("What is the capital of France?")
    assert result.label in {"low", "medium", "high"}
    assert abs(sum(result.probabilities.values()) - 1) < 1e-3
    assert result.latency_ms < 300
    assert "log_words" in result.features


@pytest.mark.parametrize("prompt,expected", [
    ("Who wrote the Ramayana?", "low"),
    ("Design a fault tolerant distributed message queue with exactly once delivery, partitioning, "
     "replication and consumer group rebalancing, and analyze the trade-offs.", "high"),
])
def test_classifier_clear_cases(classifier, prompt, expected):
    assert classifier.predict(prompt).label == expected


def test_metrics_recorded(classifier):
    m = classifier.metrics
    assert m["selected_model"] == classifier.name
    assert "challenge" in m["selected"]["tests"]
    assert m["decision_rule"]["type"] == "minimum expected cost"


def test_cost_sensitive_decision_prefers_safer_label():
    import numpy as np
    from intelliroute.classifier.decision import min_expected_cost
    # 60% medium / 40% high: argmax says medium, but under-routing a hard prompt costs more.
    assert min_expected_cost(np.array([[0.0, 0.6, 0.4]]))[0] == 2
    assert min_expected_cost(np.array([[0.0, 0.8, 0.2]]))[0] == 1
    assert min_expected_cost(np.array([[0.9, 0.1, 0.0]]))[0] == 0


@pytest.fixture()
def client():
    from intelliroute.api.main import app
    with TestClient(app) as c:
        providers = c.app.state.inference.providers  # same dict the router uses
        providers.update({"ollama": FakeProvider(False, reason="Ollama is not running"),
                          "gemini": FakeProvider(), "openai": FakeProvider()})
        yield c


def analyze(client, text):
    r = client.post("/analyze/text", json={"text": text})
    assert r.status_code == 200, r.text
    return r.json()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["classifier"]["name"] and body["models"]


def test_analyze_english_text_includes_routing(client):
    body = analyze(client, "  What is the capital of France?  ")
    assert body["language"]["code"] == "en-IN" and body["translation"]["applied"] is False
    assert body["english_text"] == "What is the capital of France?"
    assert body["prompt_id"] > 0
    rec = body["routing"]["recommended_model"]
    assert rec and rec != S.ollama_model  # Ollama faked as offline
    assert {c["model_id"]: c["status"] for c in body["routing"]["candidates"]}[rec] == "recommended"
    assert body["timings"]["routing_ms"] < 300


def test_analyze_rejects_blank(client):
    assert client.post("/analyze/text", json={"text": "   "}).status_code == 422


def test_send_feedback_escalate_flow(client):
    a = analyze(client, "Who painted the Mona Lisa?")
    rec = a["routing"]["recommended_model"]

    first = client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": rec}).json()
    assert first["route_reason"] == "initial" and first["was_recommended"]
    assert first["text"] == f"answer from {rec}"
    assert first["usage"]["cost_usd"] < first["usage"]["baseline_cost_usd"]

    fb = client.post(f"/responses/{first['response_id']}/feedback",
                     json={"satisfied": False, "comment": "too vague"}).json()
    assert fb["feedback"] == "not_satisfied"
    nxt = fb["next_model"]["id"]
    router = client.app.state.router
    assert nxt == router.next_model(a["complexity"]["label"], {rec}, rec).id
    assert router.get(nxt).quality[a["complexity"]["label"]] > router.get(rec).quality[a["complexity"]["label"]]
    assert rec not in {m["id"] for m in fb["alternatives"]}

    second = client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": nxt,
                                            "route_reason": "escalation"}).json()
    assert second["attempt_no"] == 2 and second["route_reason"] == "escalation"

    ok = client.post(f"/responses/{second['response_id']}/feedback", json={"satisfied": True}).json()
    assert ok["feedback"] == "satisfied" and ok["next_model"] is None

    history = client.get(f"/prompts/{a['prompt_id']}").json()
    assert [r["feedback"] for r in history["responses"]] == ["not_satisfied", "satisfied"]


def test_user_override_is_recorded(client):
    a = analyze(client, "What is 2 plus 2?")
    r = client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": S.openai_high_model}).json()
    assert r["route_reason"] == "override" and not r["was_recommended"]


def test_automatic_fallback_on_provider_failure(client):
    client.app.state.inference.providers["gemini"] = FakeProvider(fail_models={S.gemini_low_model})
    a = analyze(client, "What is the capital of Japan?")
    r = client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": S.gemini_low_model}).json()
    assert r["route_reason"] == "fallback"
    assert r["model"]["provider"] == "openai"
    assert r["failed_attempts"][0]["model_id"] == S.gemini_low_model


def test_unavailable_model_rejected(client):
    a = analyze(client, "Hello there")
    r = client.post("/generate", json={"prompt_id": a["prompt_id"], "model_id": S.ollama_model})
    assert r.status_code == 422 and "unavailable" in r.json()["detail"]


def test_translate_to_english_is_passthrough(client):
    r = client.post("/translate", json={"text": "Hello", "target_language": "en-IN"})
    assert r.status_code == 200 and r.json()["text"] == "Hello"
