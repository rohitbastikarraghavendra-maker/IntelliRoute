"""Thin client for the Sarvam AI REST API: speech-to-text, language identification, translation.

Retries transient failures (timeouts, connection errors, HTTP 429/5xx) with exponential backoff.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class SarvamError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class SarvamNotConfiguredError(SarvamError):
    pass


@dataclass(frozen=True)
class Transcription:
    transcript: str
    language_code: str | None
    language_probability: float | None


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(body, dict) and body.get("detail"):
            return str(body["detail"])
    except ValueError:
        pass
    return response.text[:300] or response.reason_phrase


class SarvamClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.sarvam.ai",
        stt_model: str = "saaras:v4",
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ):
        self.api_key = (api_key or "").strip()
        self.stt_model = stt_model
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = backoff_seconds
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            headers={"api-subscription-key": self.api_key},
        )

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def close(self) -> None:
        self._http.close()

    def _post(self, path: str, *, json_body: dict | None = None, data: dict | None = None,
              files: dict | None = None) -> dict:
        if not self.configured:
            raise SarvamNotConfiguredError(
                "SARVAM_API_KEY is not set. Add it to .env to enable voice and non-English prompts."
            )

        last_error: SarvamError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post(path, json=json_body, data=data, files=files)
            except httpx.TimeoutException:
                last_error = SarvamError(f"Sarvam request to {path} timed out")
            except httpx.TransportError as exc:
                last_error = SarvamError(f"Could not reach the Sarvam API: {exc}")
            else:
                if response.status_code < 400:
                    return response.json()
                last_error = SarvamError(
                    f"Sarvam {path} failed (HTTP {response.status_code}): {_error_message(response)}",
                    status_code=response.status_code,
                )
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_error

            if attempt < self.max_retries:
                time.sleep(self.backoff_seconds * (2 ** attempt))

        assert last_error is not None
        raise last_error

    def identify_language(self, text: str) -> tuple[str | None, str | None]:
        """Return (language_code, script_code) for a piece of text (first 1000 chars are used)."""
        body = self._post("/text-lid", json_body={"input": text[:1000]})
        return body.get("language_code"), body.get("script_code")

    def translate(self, text: str, *, source: str, target: str, model: str) -> tuple[str, str]:
        """Translate text. Return (translated_text, source_language_code as reported by Sarvam)."""
        body = self._post(
            "/translate",
            json_body={
                "input": text,
                "source_language_code": source,
                "target_language_code": target,
                "model": model,
                "mode": "formal",
            },
        )
        return body["translated_text"], body.get("source_language_code") or source

    def transcribe(self, audio: bytes, *, filename: str = "prompt.wav", content_type: str = "audio/wav",
                   language_code: str = "unknown") -> Transcription:
        """Speech-to-text. language_code 'unknown' lets Sarvam auto-detect the spoken language."""
        form = {"model": self.stt_model, "language_code": language_code}
        if self.stt_model.startswith("saaras"):
            form["mode"] = "transcribe"
        body = self._post("/speech-to-text", data=form, files={"file": (filename, audio, content_type)})
        return Transcription(
            transcript=(body.get("transcript") or "").strip(),
            language_code=body.get("language_code"),
            language_probability=body.get("language_probability"),
        )
