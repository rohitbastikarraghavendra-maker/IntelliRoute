"""Application settings, read from environment variables and the .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def _float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    sarvam_api_key: str
    sarvam_base_url: str
    sarvam_stt_model: str
    sarvam_timeout_seconds: float
    sarvam_max_retries: int

    openai_api_key: str
    openai_base_url: str
    gemini_api_key: str
    gemini_base_url: str
    ollama_base_url: str

    ollama_model: str
    gemini_low_model: str
    openai_medium_model: str
    openai_high_model: str
    llm_timeout_seconds: float
    llm_max_retries: int

    max_prompt_chars: int

    budget_limit_usd: float
    budget_alert_fraction: float
    cache_enabled: bool
    cache_similarity: float
    cache_ttl_hours: float

    database_path: Path
    dataset_path: Path
    generated_dataset_path: Path
    challenge_dataset_path: Path
    classifier_path: Path
    classifier_metrics_path: Path

    @classmethod
    def from_env(cls) -> "Settings":
        artifacts = PROJECT_ROOT / "artifacts"
        return cls(
            sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip(),
            sarvam_base_url=os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai").strip(),
            sarvam_stt_model=os.getenv("SARVAM_STT_MODEL", "saaras:v4").strip(),
            sarvam_timeout_seconds=_float("SARVAM_TIMEOUT_SECONDS", 30.0),
            sarvam_max_retries=_int("SARVAM_MAX_RETRIES", 2),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").strip(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip(),
            gemini_low_model=os.getenv("GEMINI_LOW_MODEL", "gemini-3.5-flash-lite").strip(),
            openai_medium_model=os.getenv("OPENAI_MEDIUM_MODEL", "gpt-4o-mini").strip(),
            openai_high_model=os.getenv("OPENAI_HIGH_MODEL", "gpt-4o").strip(),
            llm_timeout_seconds=_float("LLM_TIMEOUT_SECONDS", 60.0),
            llm_max_retries=_int("LLM_MAX_RETRIES", 2),
            max_prompt_chars=_int("MAX_PROMPT_CHARS", 4000),
            budget_limit_usd=_float("BUDGET_LIMIT_USD", 5.0),
            budget_alert_fraction=_float("BUDGET_ALERT_FRACTION", 0.8),
            cache_enabled=os.getenv("CACHE_ENABLED", "true").strip().lower() not in {"0", "false", "no"},
            cache_similarity=_float("CACHE_SIMILARITY", 0.97),
            cache_ttl_hours=_float("CACHE_TTL_HOURS", 168.0),
            database_path=Path(os.getenv("DATABASE_PATH", "").strip() or PROJECT_ROOT / "data" / "intelliroute.db"),
            dataset_path=PROJECT_ROOT / "data" / "complexity_dataset.csv",
            generated_dataset_path=PROJECT_ROOT / "data" / "training_prompts.csv",
            challenge_dataset_path=PROJECT_ROOT / "data" / "challenge_prompts.csv",
            classifier_path=artifacts / "complexity_classifier.joblib",
            classifier_metrics_path=artifacts / "classifier_metrics.json",
        )


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
