"""The models IntelliRoute can route to, with their cost, expected quality and latency priors.

Prices are USD per 1M tokens (provider list prices; update them if the providers change pricing).

Expected quality (0-1, per complexity level) and latency figures are *priors* chosen by the team
from public benchmark standings and model sizes. They are a starting point for the selection
score, not measurements: latency is replaced by observed averages once enough requests have
been logged, and the quality priors should be recalibrated from the evaluation results.
"""

from __future__ import annotations

from dataclasses import dataclass

from intelliroute.config import Settings


@dataclass(frozen=True)
class ModelSpec:
    id: str                 # stable key used by the API and database (= provider model name)
    display_name: str
    provider: str           # "ollama" | "gemini" | "openai"
    tier: int               # 1 = smallest/cheapest ... 3 = strongest
    local: bool
    input_cost_per_m: float
    output_cost_per_m: float
    quality: dict           # {"low": q, "medium": q, "high": q}
    base_latency_ms: float  # time to first token, roughly
    ms_per_output_token: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_cost_per_m + output_tokens * self.output_cost_per_m) / 1_000_000

    def estimated_latency_ms(self, output_tokens: int) -> float:
        return self.base_latency_ms + self.ms_per_output_token * output_tokens

    def public(self) -> dict:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "provider": self.provider,
            "tier": self.tier,
            "local": self.local,
            "input_cost_per_m": self.input_cost_per_m,
            "output_cost_per_m": self.output_cost_per_m,
            "quality": dict(self.quality),
        }


def default_models(settings: Settings) -> list[ModelSpec]:
    return [
        ModelSpec(
            id=settings.ollama_model, display_name="Llama 3.2 3B (local)", provider="ollama", tier=1, local=True,
            input_cost_per_m=0.0, output_cost_per_m=0.0,
            quality={"low": 0.80, "medium": 0.55, "high": 0.30},
            base_latency_ms=300, ms_per_output_token=25,
        ),
        ModelSpec(
            id=settings.gemini_low_model, display_name="Gemini 3.5 Flash-Lite", provider="gemini", tier=1,
            local=False, input_cost_per_m=0.30, output_cost_per_m=2.50,
            quality={"low": 0.90, "medium": 0.80, "high": 0.62},
            base_latency_ms=500, ms_per_output_token=5,
        ),
        ModelSpec(
            id=settings.openai_medium_model, display_name="GPT-4o-mini", provider="openai", tier=2, local=False,
            input_cost_per_m=0.15, output_cost_per_m=0.60,
            quality={"low": 0.90, "medium": 0.82, "high": 0.62},
            base_latency_ms=600, ms_per_output_token=12.5,
        ),
        ModelSpec(
            id=settings.openai_high_model, display_name="GPT-4o", provider="openai", tier=3, local=False,
            input_cost_per_m=2.50, output_cost_per_m=10.00,
            quality={"low": 0.93, "medium": 0.90, "high": 0.85},
            base_latency_ms=700, ms_per_output_token=16.7,
        ),
    ]
