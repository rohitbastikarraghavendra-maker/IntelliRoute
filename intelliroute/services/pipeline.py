"""Prompt intake pipeline (features 1-5).

text or voice -> preprocess -> detect language -> translate to English -> classify complexity
"""

from __future__ import annotations

import time
from dataclasses import asdict

from intelliroute.classifier.model import ComplexityClassifier
from intelliroute.languages import is_supported, language_name
from intelliroute.services.language import LanguageService
from intelliroute.services.preprocess import preprocess
from intelliroute.services.sarvam import SarvamClient


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


class PromptPipeline:
    def __init__(self, sarvam: SarvamClient, language: LanguageService, classifier: ComplexityClassifier,
                 max_prompt_chars: int = 4000):
        self.sarvam = sarvam
        self.language = language
        self.classifier = classifier
        self.max_prompt_chars = max_prompt_chars

    def analyze_text(self, text: str, source_language: str = "auto", *, input_mode: str = "text",
                     transcript_info: dict | None = None, timings: dict | None = None) -> dict:
        timings = dict(timings or {})
        total_start = time.perf_counter()
        warnings: list[str] = []

        start = time.perf_counter()
        pre = preprocess(text, self.max_prompt_chars)
        warnings += pre.warnings
        timings["preprocess_ms"] = _ms(start)

        start = time.perf_counter()
        detection = self.language.detect(pre.text, source_language)
        warnings += detection.warnings
        timings["language_detection_ms"] = _ms(start)

        start = time.perf_counter()
        translation = self.language.to_english(pre.text, detection.language_code)
        timings["translation_ms"] = _ms(start)

        english = preprocess(translation.text, self.max_prompt_chars).text
        complexity = self.classifier.predict(english)
        timings["classification_ms"] = complexity.latency_ms
        timings["total_ms"] = round(_ms(total_start) + timings.get("speech_to_text_ms", 0.0), 2)

        return {
            "input_mode": input_mode,
            "original_text": pre.text,
            "transcript": transcript_info,
            "language": {
                "code": detection.language_code,
                "name": language_name(detection.language_code),
                "detection_method": detection.method,
                "script_code": detection.script_code,
            },
            "translation": {
                "applied": translation.translated,
                "model": translation.model,
                "chunks": translation.chunks,
            },
            "english_text": english,
            "complexity": {
                "label": complexity.label,
                "confidence": complexity.confidence,
                "probabilities": complexity.probabilities,
                "most_likely": complexity.most_likely,
                "features": complexity.features,
                "classifier": self.classifier.name,
            },
            "timings": timings,
            "warnings": warnings,
            "_embedding": complexity.embedding,  # internal: removed by the API before responding
        }

    def analyze_voice(self, audio: bytes, *, filename: str, content_type: str,
                      language_code: str = "unknown") -> dict:
        if not audio:
            raise ValueError("The audio file is empty.")
        start = time.perf_counter()
        result = self.sarvam.transcribe(audio, filename=filename, content_type=content_type,
                                        language_code=language_code)
        stt_ms = _ms(start)
        if not result.transcript:
            raise ValueError("No speech was detected in the recording. Please try again.")

        # Use the language Sarvam heard; fall back to text-based detection if it returned none.
        hint = result.language_code if result.language_code and is_supported(result.language_code) else "auto"
        return self.analyze_text(
            result.transcript,
            hint,
            input_mode="voice",
            transcript_info={
                "text": result.transcript,
                "language_code": result.language_code,
                "language_probability": result.language_probability,
                "stt_model": self.sarvam.stt_model,
            },
            timings={"speech_to_text_ms": stt_ms},
        )

    def translate_output(self, text: str, target_language: str) -> dict:
        """Feature 4: translate an English response into the user's chosen output language."""
        pre = preprocess(text, self.max_prompt_chars * 2)
        start = time.perf_counter()
        translation = self.language.from_english(pre.text, target_language)
        return {
            **asdict(translation),
            "target_language_name": language_name(target_language),
            "latency_ms": _ms(start),
        }
