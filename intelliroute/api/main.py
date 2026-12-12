"""IntelliRoute FastAPI backend.

Run from the project root:
    .venv\\Scripts\\python -m uvicorn intelliroute.api.main:app --reload
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from intelliroute import __version__
from intelliroute.classifier.model import ComplexityClassifier
from intelliroute.classifier.training import train_and_save
from intelliroute.config import Settings, get_settings
from intelliroute.languages import ENGLISH, LANGUAGES
from intelliroute.llm.providers import GeminiProvider, OllamaProvider, OpenAIProvider, ProviderError
from intelliroute.routing.registry import default_models
from intelliroute.routing.router import PREFERENCE_WEIGHTS, Router
from intelliroute.services.analytics import budget_status, build_analytics
from intelliroute.services.cache import ResponseCache
from intelliroute.services.inference import InferenceService
from intelliroute.services.language import LanguageService
from intelliroute.services.pipeline import PromptPipeline
from intelliroute.services.sarvam import SarvamClient, SarvamError, SarvamNotConfiguredError
from intelliroute.storage.db import Database

log = logging.getLogger("intelliroute")
MAX_AUDIO_BYTES = 10 * 1024 * 1024


def load_classifier(settings: Settings) -> ComplexityClassifier:
    if not settings.classifier_path.exists():
        train = settings.generated_dataset_path if settings.generated_dataset_path.exists() else settings.dataset_path
        log.warning("No trained classifier found; training a quick one from %s "
                    "(run scripts/train_classifier.py for the full comparison)", train.name)
        train_and_save(train, {"challenge": settings.challenge_dataset_path}, settings.classifier_path,
                       settings.classifier_metrics_path, fast=True, verbose=False)
    classifier = ComplexityClassifier.load(settings.classifier_path, settings.classifier_metrics_path)
    classifier.predict("Warm-up prompt so the first real request is not slow.")
    return classifier


def build_providers(settings: Settings) -> dict:
    common = {"max_retries": settings.llm_max_retries}
    return {
        "openai": OpenAIProvider(settings.openai_api_key, settings.openai_base_url,
                                 timeout=settings.llm_timeout_seconds, **common),
        "gemini": GeminiProvider(settings.gemini_api_key, settings.gemini_base_url,
                                 timeout=settings.llm_timeout_seconds, **common),
        # Local models can take a while to load on first use.
        "ollama": OllamaProvider(settings.ollama_base_url, timeout=max(120.0, settings.llm_timeout_seconds),
                                 **common),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    sarvam = SarvamClient(
        settings.sarvam_api_key,
        base_url=settings.sarvam_base_url,
        stt_model=settings.sarvam_stt_model,
        timeout=settings.sarvam_timeout_seconds,
        max_retries=settings.sarvam_max_retries,
    )
    language = LanguageService(sarvam)
    db = Database(settings.database_path)
    providers = build_providers(settings)
    router = Router(
        default_models(settings), providers, latency_stats=db.latency_stats,
        budget_exhausted=lambda: settings.budget_limit_usd > 0 and db.month_spend() >= settings.budget_limit_usd,
    )

    app.state.settings = settings
    app.state.db = db
    app.state.router = router
    app.state.pipeline = PromptPipeline(sarvam, language, load_classifier(settings), settings.max_prompt_chars)
    app.state.inference = InferenceService(db, router, providers, language)
    app.state.cache = ResponseCache(db, enabled=settings.cache_enabled, similarity=settings.cache_similarity,
                                    ttl_hours=settings.cache_ttl_hours)
    yield
    sarvam.close()
    for provider in providers.values():
        provider.close()
    db.close()


app = FastAPI(title="IntelliRoute API", version=__version__, lifespan=lifespan)


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(LookupError)
async def lookup_error_handler(_: Request, exc: LookupError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(SarvamNotConfiguredError)
async def sarvam_not_configured_handler(_: Request, exc: SarvamNotConfiguredError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(SarvamError)
async def sarvam_error_handler(_: Request, exc: SarvamError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(ProviderError)
async def provider_error_handler(_: Request, exc: ProviderError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


# ----------------------------------------------------------------- request bodies
class TextPrompt(BaseModel):
    text: str = Field(..., min_length=1, description="The user's prompt, in any supported language.")
    source_language: str = Field("auto", description="'auto' or a language code such as hi-IN.")
    preference: str = Field("balanced", description="Routing preference: " + ", ".join(PREFERENCE_WEIGHTS))
    input_mode: Literal["text", "voice"] = Field(
        "text", description="'voice' when the text was dictated with the mic button (see /transcribe).")


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    target_language: str = Field(..., description="Language code to translate the English text into.")


class GenerateRequest(BaseModel):
    prompt_id: int
    model_id: str
    response_language: str = ENGLISH
    route_reason: str | None = Field(None, description="initial | override | escalation | user_choice")


class FeedbackRequest(BaseModel):
    satisfied: bool
    comment: str | None = Field(None, max_length=2000)


# ----------------------------------------------------------------- helpers
def _route(request: Request, analysis: dict, preference: str) -> dict:
    """Routing decision + cache lookup for an analysed prompt, then log it."""
    router: Router = request.app.state.router
    embedding = analysis.pop("_embedding", None)
    decision = router.rank(analysis["english_text"], analysis["complexity"]["label"], preference).to_dict()
    analysis["timings"]["routing_ms"] = decision["routing_ms"]
    start = time.perf_counter()
    cache_hit = request.app.state.cache.lookup(analysis["english_text"], embedding)
    analysis["timings"]["cache_lookup_ms"] = round((time.perf_counter() - start) * 1000, 2)
    prompt_id = request.app.state.db.create_prompt(analysis, decision, embedding)
    return {**analysis, "prompt_id": prompt_id, "routing": decision, "cache": cache_hit}


# ----------------------------------------------------------------- endpoints
@app.get("/health")
def health(request: Request):
    pipeline: PromptPipeline = request.app.state.pipeline
    router: Router = request.app.state.router
    metrics = pipeline.classifier.metrics
    return {
        "status": "ok",
        "version": __version__,
        "sarvam_configured": pipeline.sarvam.configured,
        "budget": budget_status(request.app.state.db, request.app.state.settings),
        "cache_enabled": request.app.state.cache.enabled,
        "models": [{"id": m.id, "display_name": m.display_name, "available": router.availability(m)[0],
                    "reason": router.availability(m)[1]} for m in router.models],
        "classifier": {
            "name": pipeline.classifier.name,
            "trained_at": metrics.get("trained_at"),
            "n_samples": metrics.get("final_model_trained_on"),
            "test_accuracy": {
                name: res["cost_sensitive"]["accuracy"]
                for name, res in metrics.get("selected", {}).get("tests", {}).items()
            },
        },
    }


@app.get("/languages")
def languages():
    return {"default": ENGLISH, "languages": [{"code": c, "name": n} for c, n in LANGUAGES.items()]}


@app.get("/models")
def models(request: Request):
    router: Router = request.app.state.router
    out = []
    for m in router.models:
        ok, reason = router.availability(m)
        out.append({**m.public(), "available": ok, "unavailable_reason": reason})
    return {"models": out, "min_quality": router.min_quality, "preferences": PREFERENCE_WEIGHTS}


@app.get("/classifier/metrics")
def classifier_metrics(request: Request):
    return request.app.state.pipeline.classifier.metrics


@app.post("/analyze/text")
def analyze_text(body: TextPrompt, request: Request):
    analysis = request.app.state.pipeline.analyze_text(body.text, body.source_language, input_mode=body.input_mode)
    return _route(request, analysis, body.preference)


@app.post("/transcribe")
async def transcribe(request: Request, file: UploadFile = File(...), language_code: str = Form("unknown")):
    """Speech-to-text only: the frontend's mic button puts the transcript into the prompt box for editing."""
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=422, detail="The recording is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording is too large; keep it under about 30 seconds.")
    if language_code != "unknown" and language_code not in LANGUAGES:
        raise HTTPException(status_code=422, detail=f"Unsupported language code: {language_code}")
    pipeline: PromptPipeline = request.app.state.pipeline
    start = time.perf_counter()
    result = await run_in_threadpool(
        pipeline.sarvam.transcribe, audio, filename=file.filename or "prompt.wav",
        content_type=file.content_type or "audio/wav", language_code=language_code,
    )
    if not result.transcript:
        raise HTTPException(status_code=422, detail="No speech was detected in the recording. Please try again.")
    code = result.language_code if result.language_code in LANGUAGES else None
    return {"transcript": result.transcript, "language_code": code,
            "language_name": LANGUAGES.get(code) if code else None,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1)}


@app.post("/analyze/voice")
async def analyze_voice(request: Request, file: UploadFile = File(...), language_code: str = Form("unknown"),
                        preference: str = Form("balanced")):
    audio = await file.read()
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording is too large; keep it under about 30 seconds.")
    if language_code != "unknown" and language_code not in LANGUAGES:
        raise HTTPException(status_code=422, detail=f"Unsupported language code: {language_code}")
    pipeline: PromptPipeline = request.app.state.pipeline
    # Sync network calls: run them in the threadpool so the event loop stays free.
    analysis = await run_in_threadpool(
        pipeline.analyze_voice,
        audio,
        filename=file.filename or "prompt.wav",
        content_type=file.content_type or "audio/wav",
        language_code=language_code,
    )
    return _route(request, analysis, preference)


@app.post("/generate")
def generate(body: GenerateRequest, request: Request):
    return request.app.state.inference.generate(body.prompt_id, body.model_id, body.response_language,
                                                body.route_reason)


@app.post("/responses/{response_id}/feedback")
def feedback(response_id: int, body: FeedbackRequest, request: Request):
    return request.app.state.inference.feedback(response_id, body.satisfied, body.comment)


@app.get("/prompts/{prompt_id}")
def get_prompt(prompt_id: int, request: Request):
    db: Database = request.app.state.db
    prompt = db.get_prompt(prompt_id)
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt {prompt_id} not found")
    return {**prompt, "responses": db.list_responses(prompt_id)}


class RerouteRequest(BaseModel):
    preference: str = Field(..., description="Routing preference: " + ", ".join(PREFERENCE_WEIGHTS))


@app.post("/prompts/{prompt_id}/route")
def reroute(prompt_id: int, body: RerouteRequest, request: Request):
    """Re-score an analysed prompt for a different preference (the 'Optimise for' setting).

    The new decision replaces the stored one, so a later /generate uses it (e.g. token-saver mode)."""
    db: Database = request.app.state.db
    prompt = db.get_prompt(prompt_id)
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt {prompt_id} not found")
    decision = request.app.state.router.rank(prompt["english_text"], prompt["complexity"], body.preference).to_dict()
    db.update_routing(prompt_id, decision)
    return {"prompt_id": prompt_id, "routing": decision}


class CacheUseRequest(BaseModel):
    prompt_id: int
    source_response_id: int
    similarity: float = Field(1.0, ge=0, le=1)
    response_language: str = ENGLISH


@app.post("/cache/use")
def use_cache(body: CacheUseRequest, request: Request):
    return request.app.state.inference.serve_from_cache(body.prompt_id, body.source_response_id, body.similarity,
                                                        body.response_language)


@app.get("/analytics")
def analytics(request: Request):
    return build_analytics(request.app.state.db, request.app.state.settings)


@app.get("/budget")
def budget(request: Request):
    return budget_status(request.app.state.db, request.app.state.settings)


@app.get("/history")
def history(request: Request, q: str = "", complexity: str | None = None, model_id: str | None = None,
            feedback: str | None = None, limit: int = 50):
    if complexity and complexity not in {"low", "medium", "high"}:
        raise HTTPException(status_code=422, detail="complexity must be low, medium or high")
    if feedback and feedback not in {"satisfied", "not_satisfied"}:
        raise HTTPException(status_code=422, detail="feedback must be satisfied or not_satisfied")
    return {"results": request.app.state.db.search_history(q, complexity, model_id, feedback, min(max(limit, 1), 500))}


@app.post("/translate")
def translate(body: TranslateRequest, request: Request):
    return request.app.state.pipeline.translate_output(body.text, body.target_language)
