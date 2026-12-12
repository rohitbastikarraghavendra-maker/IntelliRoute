"""Sending a prompt to a model (features 8, 10, 11).

generate(): call the chosen model, fall back to another model if the provider fails,
            translate the English answer into the response language, record everything.
feedback(): store the user's verdict; when they are not satisfied, suggest the next model.
"""

from __future__ import annotations

import time

from intelliroute.languages import ENGLISH, is_supported, language_name
from intelliroute.llm.providers import CONCISE_SYSTEM_PROMPT, SYSTEM_PROMPT, ProviderError
from intelliroute.routing.router import MAX_OUTPUT_TOKENS, TOKEN_SAVER_MAX_OUTPUT, Router
from intelliroute.services.language import LanguageService
from intelliroute.services.sarvam import SarvamError
from intelliroute.storage.db import Database

ROUTE_REASONS = {"initial", "override", "escalation", "user_choice", "fallback", "cache"}


class InferenceService:
    def __init__(self, db: Database, router: Router, providers: dict, language: LanguageService):
        self.db = db
        self.router = router
        self.providers = providers
        self.language = language

    def _model_summary(self, model_id: str) -> dict:
        spec = self.router.get(model_id)
        if spec is None:  # a model that has since been removed from the registry
            return {"id": model_id, "display_name": model_id, "provider": "", "local": False, "tier": 0,
                    "available": False, "unavailable_reason": "No longer in the model registry"}
        ok, reason = self.router.availability(spec)
        return {"id": spec.id, "display_name": spec.display_name, "provider": spec.provider,
                "local": spec.local, "tier": spec.tier, "available": ok, "unavailable_reason": reason}

    def _baseline_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Cost of the same request on the strongest model (the premium-only baseline)."""
        strongest = max(self.router.models, key=lambda m: m.tier)
        return strongest.cost(input_tokens, output_tokens)

    def generate(self, prompt_id: int, model_id: str, response_language: str = ENGLISH,
                 route_reason: str | None = None) -> dict:
        prompt = self.db.get_prompt(prompt_id)
        if prompt is None:
            raise LookupError(f"Prompt {prompt_id} not found")
        spec = self.router.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown model: {model_id}")
        ok, reason = self.router.availability(spec)
        if not ok:
            raise ValueError(f"{spec.display_name} is unavailable: {reason}")
        if not is_supported(response_language):
            raise ValueError(f"Unsupported response language: {response_language}")
        if route_reason is not None and route_reason not in ROUTE_REASONS:
            raise ValueError(f"Unknown route reason: {route_reason}")

        complexity = prompt["complexity"]
        previous = self.db.list_responses(prompt_id)
        if route_reason is None:
            if previous:
                route_reason = "user_choice"
            else:
                route_reason = "initial" if model_id == prompt["recommended_model"] else "override"
        tried = {r["model_id"] for r in previous}

        token_saver = prompt.get("preference") == "tokens"
        max_tokens = (TOKEN_SAVER_MAX_OUTPUT if token_saver else MAX_OUTPUT_TOKENS)[complexity]
        system_prompt = CONCISE_SYSTEM_PROMPT if token_saver else SYSTEM_PROMPT

        failures: list[dict] = []
        fallback_from = None
        current = spec
        while True:
            provider = self.providers[current.provider]
            try:
                completion = provider.generate(current.id, prompt["english_text"], max_tokens, system_prompt)
                break
            except ProviderError as exc:
                self.db.create_response(
                    prompt_id=prompt_id, attempt_no=self.db.next_attempt_no(prompt_id), model_id=current.id,
                    provider=current.provider, route_reason=route_reason,
                    was_recommended=int(current.id == prompt["recommended_model"]), status="error",
                    error=str(exc), fallback_from=fallback_from,
                )
                failures.append({"model_id": current.id, "display_name": current.display_name, "error": str(exc)})
                tried.add(current.id)
                nxt = self.router.fallback_model(complexity, tried, current.id)
                if nxt is None:
                    raise ProviderError(
                        f"{current.display_name} failed and no model that hasn't already been tried for this "
                        f"prompt is left to fall back to. Error: {exc}"
                    ) from exc
                fallback_from, route_reason, current = current.id, "fallback", nxt

        warnings: list[str] = []
        translated_text, translation_ms = self._translate(completion.text, response_language, warnings)

        cost = current.cost(completion.input_tokens, completion.output_tokens)
        baseline = self._baseline_cost(completion.input_tokens, completion.output_tokens)
        attempt_no = self.db.next_attempt_no(prompt_id)
        response_id = self.db.create_response(
            prompt_id=prompt_id, attempt_no=attempt_no, model_id=current.id, provider=current.provider,
            route_reason=route_reason, was_recommended=int(current.id == prompt["recommended_model"]),
            status="ok", response_text=completion.text, response_language=response_language,
            translated_text=translated_text, input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens, cost_usd=cost, baseline_cost_usd=baseline,
            latency_ms=completion.latency_ms, translation_ms=translation_ms, fallback_from=fallback_from,
        )
        return {
            "response_id": response_id,
            "prompt_id": prompt_id,
            "attempt_no": attempt_no,
            "model": self._model_summary(current.id),
            "route_reason": route_reason,
            "was_recommended": current.id == prompt["recommended_model"],
            "text": completion.text,
            "response_language": response_language,
            "translated_text": translated_text,
            "finish_reason": completion.finish_reason,
            "usage": {
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "cost_usd": round(cost, 8),
                "baseline_cost_usd": round(baseline, 8),
                "latency_ms": completion.latency_ms,
                "translation_ms": translation_ms,
            },
            "failed_attempts": failures,
            "warnings": warnings,
        }

    def _translate(self, text: str, response_language: str, warnings: list[str]) -> tuple[str | None, float | None]:
        if response_language == ENGLISH:
            return None, None
        start = time.perf_counter()
        try:
            translated = self.language.from_english(text, response_language).text
            return translated, round((time.perf_counter() - start) * 1000, 1)
        except SarvamError as exc:
            warnings.append(f"Could not translate the answer into {language_name(response_language)}: {exc}")
            return None, None

    def serve_from_cache(self, prompt_id: int, source_response_id: int, similarity: float,
                         response_language: str = ENGLISH) -> dict:
        """Answer a prompt with an earlier answer (feature 14). Costs nothing, logged like any answer."""
        start = time.perf_counter()
        prompt = self.db.get_prompt(prompt_id)
        source = self.db.get_response(source_response_id)
        if prompt is None:
            raise LookupError(f"Prompt {prompt_id} not found")
        if source is None or source["status"] != "ok" or source["feedback"] == "not_satisfied":
            raise LookupError("The cached answer is no longer available")
        if not is_supported(response_language):
            raise ValueError(f"Unsupported response language: {response_language}")

        warnings: list[str] = []
        translated_text, translation_ms = self._translate(source["response_text"], response_language, warnings)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        # What the routed model would have cost, had it been called (tokens of the original answer).
        rec = self.router.get(prompt["recommended_model"] or source["model_id"]) or self.router.get(source["model_id"])
        avoided = rec.cost(source["input_tokens"] or 0, source["output_tokens"] or 0) if rec else 0.0
        baseline = self._baseline_cost(source["input_tokens"] or 0, source["output_tokens"] or 0)
        attempt_no = self.db.next_attempt_no(prompt_id)
        response_id = self.db.create_response(
            prompt_id=prompt_id, attempt_no=attempt_no, model_id=source["model_id"], provider=source["provider"],
            route_reason="cache", was_recommended=0, status="ok", response_text=source["response_text"],
            response_language=response_language, translated_text=translated_text, input_tokens=0, output_tokens=0,
            cost_usd=0.0, baseline_cost_usd=baseline, latency_ms=latency_ms, translation_ms=translation_ms,
            cache_source_id=source_response_id, cache_similarity=similarity,
        )
        return {
            "response_id": response_id,
            "prompt_id": prompt_id,
            "attempt_no": attempt_no,
            "model": self._model_summary(source["model_id"]),
            "route_reason": "cache",
            "was_recommended": False,
            "text": source["response_text"],
            "response_language": response_language,
            "translated_text": translated_text,
            "finish_reason": None,
            "cache": {"source_response_id": source_response_id, "similarity": similarity,
                      "avoided_cost_usd": round(avoided, 8)},
            "usage": {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                      "baseline_cost_usd": round(baseline, 8), "latency_ms": latency_ms,
                      "translation_ms": translation_ms},
            "failed_attempts": [],
            "warnings": warnings,
        }

    def feedback(self, response_id: int, satisfied: bool, comment: str | None = None) -> dict:
        response = self.db.get_response(response_id)
        if response is None or response["status"] != "ok":
            raise LookupError(f"Response {response_id} not found")
        self.db.set_feedback(response_id, satisfied, comment)
        result = {"response_id": response_id, "feedback": "satisfied" if satisfied else "not_satisfied",
                  "next_model": None, "alternatives": []}
        if satisfied:
            return result

        prompt = self.db.get_prompt(response["prompt_id"])
        tried = {r["model_id"] for r in self.db.list_responses(prompt["id"]) if r["status"] == "ok"}
        nxt = self.router.next_model(prompt["complexity"], tried, response["model_id"])
        if nxt:
            result["next_model"] = self._model_summary(nxt.id)
        result["alternatives"] = [
            self._model_summary(m.id) for m in self.router.models
            if m.id != response["model_id"] and self.router.availability(m)[0]
        ]
        return result
