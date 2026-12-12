import json

import httpx
import pytest

from intelliroute.services.language import LanguageService
from intelliroute.services.sarvam import SarvamClient, SarvamError, SarvamNotConfiguredError


def make_client(handler, **kwargs):
    return SarvamClient("test-key", transport=httpx.MockTransport(handler), backoff_seconds=0, **kwargs)


def test_translate_sends_expected_request():
    seen = {}

    def handler(request: httpx.Request):
        seen["path"] = request.url.path
        seen["key"] = request.headers["api-subscription-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"translated_text": "Hello", "source_language_code": "hi-IN"})

    text, src = make_client(handler).translate("नमस्ते", source="hi-IN", target="en-IN", model="mayura:v1")
    assert (text, src) == ("Hello", "hi-IN")
    assert seen["path"] == "/translate" and seen["key"] == "test-key"
    assert seen["body"]["source_language_code"] == "hi-IN"
    assert seen["body"]["target_language_code"] == "en-IN"


def test_transcribe_multipart():
    def handler(request: httpx.Request):
        assert request.url.path == "/speech-to-text"
        assert b"saaras:v4" in request.content and b"unknown" in request.content
        return httpx.Response(200, json={"transcript": " ನಮಸ್ಕಾರ ", "language_code": "kn-IN"})

    result = make_client(handler).transcribe(b"RIFF....", filename="a.wav", content_type="audio/wav")
    assert result.transcript == "ನಮಸ್ಕಾರ" and result.language_code == "kn-IN"


def test_retries_on_503_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, json={"language_code": "ta-IN", "script_code": "Taml"})

    assert make_client(handler, max_retries=2).identify_language("வணக்கம்") == ("ta-IN", "Taml")
    assert calls["n"] == 3


def test_no_retry_on_400():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "bad input"}})

    with pytest.raises(SarvamError, match="bad input"):
        make_client(handler).identify_language("x")
    assert calls["n"] == 1


def test_not_configured():
    with pytest.raises(SarvamNotConfiguredError):
        SarvamClient("").identify_language("hello")


def test_language_service_translates_long_text_in_chunks():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json={"translated_text": "ok.", "source_language_code": "en-IN"})

    service = LanguageService(make_client(handler))
    long_text = "यह एक वाक्य है। " * 120  # > 1000 chars
    out = service.to_english(long_text, "hi-IN")
    assert out.translated and out.chunks == len(calls) > 1
    assert all(len(c["input"]) <= 1000 for c in calls)
