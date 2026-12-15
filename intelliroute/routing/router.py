"""Cost-aware model selection.

For a prompt of complexity c, each available model m gets the selection score

    S(m) = w_q * Q(m, c)  -  w_c * C_n(m)  -  w_l * L(m) / L_max

  Q    expected quality of m on prompts of complexity c (0-1)
  C    estimated cost of this request on m (USD), from estimated input and output tokens
  C_n  cost normalised on a log scale:  log(1 + C/e) / log(1 + C_max/e),  e = 1 micro-dollar.
       Prices differ by orders of magnitude (free local model, ~$0.00006, ~$0.0016), so a
       linear C / C_max would make every model except the most expensive look free.
  L    estimated latency on m (ms): observed average when available, otherwise the prior
  C_max, L_max  the largest cost / latency among available models (normalises both to 0-1)

Only models whose expected quality reaches MIN_QUALITY are eligible, so the cheapest model
cannot win on prompts it is not good enough for. The highest-scoring eligible model is
recommended. If no available model reaches the bar, the strongest available model is used.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Callable

from intelliroute.llm.providers import SYSTEM_PROMPT
from intelliroute.routing.registry import ModelSpec

COMPLEXITY_LEVELS = ("low", "medium", "high")

# Typical answer lengths, used to estimate cost and latency before the request is sent.
EXPECTED_OUTPUT_TOKENS = {"low": 150, "medium": 500, "high": 1200}
# Hard caps sent to the provider, to bound the cost of any single answer.
MAX_OUTPUT_TOKENS = {"low": 1024, "medium": 2048, "high": 4096}

# Routing preferences (feature 13): (w_quality, w_cost, w_latency) and the quality bar.
#   quality  pure quality: the strongest model expected for the prompt's complexity
#   tokens   like cost, and the answer itself is kept short (concise instruction + lower token cap)
PREFERENCE_WEIGHTS = {
    "balanced": (0.5, 0.3, 0.2),
    "cost": (0.3, 0.6, 0.1),
    "quality": (1.0, 0.0, 0.0),
    "speed": (0.3, 0.1, 0.6),
    "tokens": (0.3, 0.6, 0.1),
}
PREFERENCE_MIN_QUALITY = {"quality": 0.85}

# Answer-length caps when the preference is "tokens" (MAX_OUTPUT_TOKENS otherwise).
TOKEN_SAVER_MAX_OUTPUT = {"low": 256, "medium": 768, "high": 1536}
TOKEN_SAVER_OUTPUT_FACTOR = 0.5  # expected answer length relative to EXPECTED_OUTPUT_TOKENS

MIN_QUALITY = 0.75
MIN_LATENCY_SAMPLES = 3

_SYSTEM_TOKENS = math.ceil(len(SYSTEM_PROMPT) / 4)


COST_SCALE_USD = 1e-6


def normalised_cost(cost: float, max_cost: float) -> float:
    """Log-scale cost in [0, 1]: 0 for a free model, 1 for the most expensive available model."""
    if max_cost <= 0:
        return 0.0
    return math.log1p(cost / COST_SCALE_USD) / math.log1p(max_cost / COST_SCALE_USD)


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English), including the system prompt."""
    return max(1, math.ceil(len(text) / 4)) + _SYSTEM_TOKENS


@dataclass
class Candidate:
    model_id: str
    display_name: str
    provider: str
    tier: int
    local: bool
    available: bool
    unavailable_reason: str
    expected_quality: float
    est_input_tokens: int
    est_output_tokens: int
    est_cost_usd: float
    est_latency_ms: float
    latency_source: str  # "prior" | "observed"
    score: float | None
    eligible: bool
    status: str  # recommended | eligible | below quality bar | unavailable


@dataclass
class RoutingDecision:
    recommended_model: str | None
    complexity: str
    preference: str
    weights: dict
    min_quality: float
    reason: str
    candidates: list[Candidate]
    routing_ms: float
    # The model that would be picked if every model were online. Set only when it differs from
    # recommended_model because it is unavailable, so the UI can say "best fit is X, but it is offline".
    ideal_model: str | None = None
    ideal_unavailable_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class Router:
    def __init__(self, models: list[ModelSpec], providers: dict, *,
                 latency_stats: Callable[[], dict] | None = None, min_quality: float = MIN_QUALITY,
                 budget_exhausted: Callable[[], bool] | None = None):
        self.models = models
        self.providers = providers
        self.latency_stats = latency_stats or (lambda: {})
        self.min_quality = min_quality
        self.budget_exhausted = budget_exhausted or (lambda: False)

    def get(self, model_id: str) -> ModelSpec | None:
        return next((m for m in self.models if m.id == model_id), None)

    def availability(self, spec: ModelSpec) -> tuple[bool, str]:
        provider = self.providers.get(spec.provider)
        if provider is None:
            return False, f"No client configured for provider '{spec.provider}'"
        paid = spec.input_cost_per_m > 0 or spec.output_cost_per_m > 0
        if paid and self.budget_exhausted():
            return False, "Monthly budget reached (raise BUDGET_LIMIT_USD to continue)"
        return provider.available(spec.id)

    def rank(self, text: str, complexity: str, preference: str = "balanced") -> RoutingDecision:
        if complexity not in COMPLEXITY_LEVELS:
            raise ValueError(f"Unknown complexity level: {complexity}")
        if preference not in PREFERENCE_WEIGHTS:
            raise ValueError(f"Unknown routing preference: {preference}")
        start = time.perf_counter()
        wq, wc, wl = PREFERENCE_WEIGHTS[preference]
        min_quality = PREFERENCE_MIN_QUALITY.get(preference, self.min_quality)
        observed = self.latency_stats()
        in_tokens = estimate_tokens(text)
        out_tokens = EXPECTED_OUTPUT_TOKENS[complexity]
        if preference == "tokens":
            out_tokens = int(out_tokens * TOKEN_SAVER_OUTPUT_FACTOR)

        candidates: list[Candidate] = []
        for spec in self.models:
            ok, reason = self.availability(spec)
            stats = observed.get((spec.id, complexity))
            if stats and stats["n"] >= MIN_LATENCY_SAMPLES:
                latency, source = stats["avg_latency_ms"], "observed"
            else:
                latency, source = spec.estimated_latency_ms(out_tokens), "prior"
            quality = spec.quality[complexity]
            candidates.append(Candidate(
                model_id=spec.id, display_name=spec.display_name, provider=spec.provider, tier=spec.tier,
                local=spec.local, available=ok, unavailable_reason=reason, expected_quality=quality,
                est_input_tokens=in_tokens, est_output_tokens=out_tokens,
                est_cost_usd=round(spec.cost(in_tokens, out_tokens), 8), est_latency_ms=round(latency, 1),
                latency_source=source, score=None, eligible=ok and quality >= min_quality,
                status="unavailable" if not ok else "below quality bar",
            ))

        available = [c for c in candidates if c.available]
        if available:
            max_cost = max(c.est_cost_usd for c in available)
            max_latency = max(c.est_latency_ms for c in available) or 1.0
            for c in available:
                c.score = round(wq * c.expected_quality - wc * normalised_cost(c.est_cost_usd, max_cost)
                                - wl * c.est_latency_ms / max_latency, 4)
                if c.eligible:
                    c.status = "eligible"

        eligible = [c for c in available if c.eligible]
        if eligible:
            best = max(eligible, key=lambda c: c.score)
            reason = (f"Highest selection score among models expected to reach quality "
                      f"{min_quality:.2f} on {complexity}-complexity prompts.")
        elif available:
            best = max(available, key=lambda c: c.expected_quality)
            reason = "No available model reaches the quality bar; using the strongest available model."
        else:
            best = None
            reason = "No model is available. Add an API key or start Ollama."
        if best:
            best.status = "recommended"

        ideal = self._ideal(candidates, min_quality, wq, wc, wl)
        ideal_model, ideal_reason = None, ""
        if ideal is not None and not ideal.available and (best is None or ideal.model_id != best.model_id):
            ideal_model, ideal_reason = ideal.model_id, ideal.unavailable_reason
            if best:
                reason = (f"{ideal.display_name} is the best fit for this prompt but is unavailable right now; "
                          f"falling back to {best.display_name}, the best available model.")

        return RoutingDecision(
            recommended_model=best.model_id if best else None, complexity=complexity, preference=preference,
            weights={"quality": wq, "cost": wc, "latency": wl}, min_quality=min_quality, reason=reason,
            candidates=candidates, routing_ms=round((time.perf_counter() - start) * 1000, 2),
            ideal_model=ideal_model, ideal_unavailable_reason=ideal_reason,
        )

    @staticmethod
    def _ideal(candidates: list[Candidate], min_quality: float, wq: float, wc: float, wl: float) -> Candidate | None:
        """The pick the same score would make if every model were available."""
        if not candidates:
            return None
        max_cost = max(c.est_cost_usd for c in candidates)
        max_latency = max(c.est_latency_ms for c in candidates) or 1.0
        pool = [c for c in candidates if c.expected_quality >= min_quality]
        if not pool:
            return max(candidates, key=lambda c: c.expected_quality)
        return max(pool, key=lambda c: wq * c.expected_quality - wc * normalised_cost(c.est_cost_usd, max_cost)
                   - wl * c.est_latency_ms / max_latency)

    def next_model(self, complexity: str, tried: set[str], current: str | None) -> ModelSpec | None:
        """The cheapest untried, available model expected to do better than `current`."""
        current_spec = self.get(current) if current else None
        floor = current_spec.quality[complexity] if current_spec else -1.0
        stronger = [m for m in self.models
                    if m.id not in tried and m.quality[complexity] > floor and self.availability(m)[0]]
        return min(stronger, key=lambda m: (m.tier, m.output_cost_per_m), default=None)

    def fallback_model(self, complexity: str, tried: set[str], failed: str) -> ModelSpec | None:
        """After a provider failure: prefer a stronger model, else any untried available model."""
        nxt = self.next_model(complexity, tried, failed)
        if nxt:
            return nxt
        others = [m for m in self.models if m.id not in tried and self.availability(m)[0]]
        return max(others, key=lambda m: m.quality[complexity], default=None)
