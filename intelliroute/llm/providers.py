"""LLM provider clients: OpenAI (cloud), Google Gemini (cloud), Ollama (local).

Each provider exposes:
    available(model_name) -> (bool, reason)
    generate(model_name, prompt, max_tokens) -> Completion

Transient failures (timeouts, connection errors, HTTP 408/409/429/5xx) are retried with
exponential backoff; other errors fail immediately with ProviderError.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer accurately and clearly in English. "
    "Use Markdown formatting where it improves readability."
)
CONCISE_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer accurately in English, as briefly as possible: "
    "give only the essential answer, with no preamble, repetition or optional detail."
)


# Errors that will not fix themselves within seconds: retrying wastes time, so the model is
# instead marked unavailable for BLOCK_SECONDS and the router stops recommending it.
_ACCOUNT_ERROR_MARKERS = ("insufficient_quota", "no credits", "exceeded your current quota", "billing",
                          "no longer available", "not found")
BLOCK_SECONDS = 600


class ProviderError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, persistent: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.persistent = persistent


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    finish_reason: str | None = None


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300] or response.reason_phrase
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
    return str(body)[:300]


class _HTTPProvider:
    name = "provider"

    def __init__(self, *, base_url: str, headers: dict | None = None, timeout: float = 60.0,
                 max_retries: int = 2, backoff_seconds: float = 1.0,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = backoff_seconds
        self._http = httpx.Client(base_url=self.base_url, headers=headers or {}, timeout=timeout,
                                  transport=transport)
        self._blocked: dict[str, tuple[float, str]] = {}

    def close(self) -> None:
        self._http.close()

    def blocked_reason(self, model_name: str) -> str:
        """Non-empty while a model is temporarily unavailable after a quota/billing/model error."""
        until, reason = self._blocked.get(model_name, (0.0, ""))
        return reason if time.monotonic() < until else ""

    def _post(self, path: str, payload: dict, model_name: str | None = None) -> dict:
        last_error: ProviderError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post(path, json=payload)
            except httpx.TimeoutException:
                last_error = ProviderError(f"{self.name}: request timed out")
            except httpx.TransportError as exc:
                last_error = ProviderError(f"{self.name}: could not connect ({exc})")
            else:
                if response.status_code < 400:
                    return response.json()
                message = _error_message(response)
                persistent = response.status_code in {402, 404, 429} and any(
                    marker in message.lower() for marker in _ACCOUNT_ERROR_MARKERS)
                last_error = ProviderError(f"{self.name} HTTP {response.status_code}: {message}",
                                           response.status_code, persistent)
                if persistent and model_name:
                    self._blocked[model_name] = (time.monotonic() + BLOCK_SECONDS,
                                                 f"{self.name} refused the last request: {message[:120]}")
                if persistent or response.status_code not in RETRYABLE_STATUS:
                    raise last_error
            if attempt < self.max_retries:
                time.sleep(self.backoff_seconds * (2 ** attempt))
        assert last_error is not None
        raise last_error


class OpenAIProvider(_HTTPProvider):
    name = "OpenAI"

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1", **kwargs):
        self.api_key = (api_key or "").strip()
        super().__init__(base_url=base_url, headers={"Authorization": f"Bearer {self.api_key}"}, **kwargs)

    def available(self, model_name: str) -> tuple[bool, str]:
        if not self.api_key:
            return False, "OPENAI_API_KEY is not set"
        blocked = self.blocked_reason(model_name)
        return (False, blocked) if blocked else (True, "")

    def generate(self, model_name: str, prompt: str, max_tokens: int,
                 system_prompt: str = SYSTEM_PROMPT) -> Completion:
        start = time.perf_counter()
        body = self._post("/chat/completions", {
            "model": model_name,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            "max_completion_tokens": max_tokens,
        }, model_name)
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            choice = body["choices"][0]
            text = (choice["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"OpenAI returned an unexpected response: {exc}") from exc
        if not text:
            raise ProviderError("OpenAI returned an empty response")
        usage = body.get("usage") or {}
        return Completion(text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)),
                          round(latency_ms, 1), choice.get("finish_reason"))


class GeminiProvider(_HTTPProvider):
    name = "Gemini"

    def __init__(self, api_key: str, base_url: str = "https://generativelanguage.googleapis.com", **kwargs):
        self.api_key = (api_key or "").strip()
        super().__init__(base_url=base_url, headers={"x-goog-api-key": self.api_key}, **kwargs)

    def available(self, model_name: str) -> tuple[bool, str]:
        if not self.api_key:
            return False, "GEMINI_API_KEY is not set"
        blocked = self.blocked_reason(model_name)
        return (False, blocked) if blocked else (True, "")

    def generate(self, model_name: str, prompt: str, max_tokens: int,
                 system_prompt: str = SYSTEM_PROMPT) -> Completion:
        start = time.perf_counter()
        body = self._post(f"/v1beta/models/{model_name}:generateContent", {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }, model_name)
        latency_ms = (time.perf_counter() - start) * 1000
        candidates = body.get("candidates") or []
        if not candidates:
            reason = (body.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
            raise ProviderError(f"Gemini returned no answer ({reason})")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            raise ProviderError(f"Gemini returned an empty response ({candidate.get('finishReason')})")
        usage = body.get("usageMetadata") or {}
        output_tokens = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        return Completion(text, int(usage.get("promptTokenCount", 0)), output_tokens, round(latency_ms, 1),
                          candidate.get("finishReason"))


class OllamaProvider(_HTTPProvider):
    name = "Ollama"
    _CACHE_SECONDS = 15.0

    def __init__(self, base_url: str = "http://localhost:11434", **kwargs):
        super().__init__(base_url=base_url, **kwargs)
        self._tags: set[str] | None = None
        self._tags_error = ""
        self._tags_checked = 0.0

    def _installed_models(self) -> tuple[set[str] | None, str]:
        if time.monotonic() - self._tags_checked > self._CACHE_SECONDS:
            try:
                response = self._http.get("/api/tags", timeout=2.0)
                response.raise_for_status()
                self._tags = {m.get("name", "") for m in response.json().get("models", [])}
                self._tags_error = ""
            except (httpx.HTTPError, ValueError):
                self._tags = None
                self._tags_error = f"Ollama is not running at {self.base_url}"
            self._tags_checked = time.monotonic()
        return self._tags, self._tags_error

    def available(self, model_name: str) -> tuple[bool, str]:
        tags, error = self._installed_models()
        if tags is None:
            return False, error
        blocked = self.blocked_reason(model_name)
        if blocked:
            return False, blocked
        if model_name in tags or f"{model_name}:latest" in tags:
            return True, ""
        return False, f"Model not pulled yet (run: ollama pull {model_name})"

    def generate(self, model_name: str, prompt: str, max_tokens: int,
                 system_prompt: str = SYSTEM_PROMPT) -> Completion:
        start = time.perf_counter()
        body = self._post("/api/chat", {
            "model": model_name,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": {"num_predict": max_tokens},
        }, model_name)
        latency_ms = (time.perf_counter() - start) * 1000
        text = ((body.get("message") or {}).get("content") or "").strip()
        if not text:
            raise ProviderError("Ollama returned an empty response")
        return Completion(text, int(body.get("prompt_eval_count", 0)), int(body.get("eval_count", 0)),
                          round(latency_ms, 1), body.get("done_reason"))
