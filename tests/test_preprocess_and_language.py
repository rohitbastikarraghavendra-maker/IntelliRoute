import pytest

from intelliroute.languages import MAYURA_MODEL, SARVAM_TRANSLATE_MODEL, pick_translation_model
from intelliroute.services.language import LanguageService, chunk_text, looks_english, script_language
from intelliroute.services.preprocess import preprocess
from intelliroute.services.sarvam import SarvamClient, SarvamNotConfiguredError


def test_preprocess_cleans_whitespace_and_control_chars():
    result = preprocess("  hello\x00   world \r\n\r\n\r\n\r\nbye\t\t ")
    assert result.text == "hello world\n\nbye"
    assert not result.truncated


def test_preprocess_rejects_empty():
    with pytest.raises(ValueError):
        preprocess("   \n\t ")


def test_preprocess_truncates():
    result = preprocess("a" * 50, max_chars=10)
    assert result.text == "a" * 10 and result.truncated and result.warnings


@pytest.mark.parametrize("text,expected", [
    ("नमस्ते, आप कैसे हैं?", "hi-IN"),
    ("ಬೆಂಗಳೂರಿನ ಇತಿಹಾಸ", "kn-IN"),
    ("வணக்கம்", "ta-IN"),
    ("What is AI?", None),
])
def test_script_language(text, expected):
    assert script_language(text) == expected


def test_looks_english():
    assert looks_english("What is the capital of France?")
    assert not looks_english("mujhe python sikhao kaise karna hai")


def test_chunk_text_respects_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, 100)
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_pick_translation_model():
    assert pick_translation_model("kn-IN", "en-IN") == MAYURA_MODEL
    assert pick_translation_model("sa-IN", "en-IN") == SARVAM_TRANSLATE_MODEL


def test_detection_without_sarvam_key():
    service = LanguageService(SarvamClient(""))
    assert service.detect("Explain how DNS works").language_code == "en-IN"
    assert service.detect("ಬೆಂಗಳೂರಿನ ಇತಿಹಾಸ").language_code == "kn-IN"
    assert service.detect("anything", hint="ta-IN").method == "user"
    with pytest.raises(SarvamNotConfiguredError):
        service.to_english("ಬೆಂಗಳೂರಿನ ಇತಿಹಾಸ", "kn-IN")
