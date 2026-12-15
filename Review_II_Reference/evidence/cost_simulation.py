"""Cost simulation behind section 13 of IntelliRoute_Master_Reference.md.

Runs the real classifier and the real Router over the 261 labelled test prompts. It makes NO model
calls: costs are ESTIMATES (list price x estimated input tokens and the router's expected answer
lengths of 150 / 500 / 1200 tokens). Quality figures are the team's priors, not measurements.

Usage (from the project root):
    .venv\\Scripts\\python Review_II_Reference\\evidence\\cost_simulation.py
"""

import collections
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from fakes import FakeProvider  # noqa: E402
from intelliroute.classifier.model import ComplexityClassifier  # noqa: E402
from intelliroute.config import get_settings  # noqa: E402
from intelliroute.routing.registry import default_models  # noqa: E402
from intelliroute.routing.router import (COMPLEXITY_LEVELS, EXPECTED_OUTPUT_TOKENS, PREFERENCE_WEIGHTS,  # noqa: E402
                                         Router, estimate_tokens)

settings = get_settings()
MODELS = default_models(settings)
STRONGEST = max(MODELS, key=lambda m: m.tier)


def make_router(openai=True, ollama=True):
    return Router(MODELS, {"ollama": FakeProvider(ollama), "gemini": FakeProvider(), "openai": FakeProvider(openai)})


SCENARIOS = {
    "A. All models online": make_router(),
    "B. OpenAI offline (no credits)": make_router(openai=False),
    "C. No local Ollama": make_router(ollama=False),
}

classifier = ComplexityClassifier.load(settings.classifier_path)
rows = []  # (prompt, predicted level)
for name in ("complexity_dataset", "challenge_prompts"):
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf-8") as f:
        rows += [(r["prompt"], classifier.predict(r["prompt"]).label) for r in csv.DictReader(f)]
print(f"{len(rows)} prompts, predicted levels: {dict(collections.Counter(c for _, c in rows))}\n")


def standalone_cost(model):
    return sum(model.cost(estimate_tokens(p), EXPECTED_OUTPUT_TOKENS[c]) for p, c in rows)


baseline = standalone_cost(STRONGEST)
print("STANDALONE (every prompt to one model)")
for m in MODELS:
    quality = sum(m.quality[c] for _, c in rows) / len(rows)
    meets = sum(m.quality[c] >= 0.75 for _, c in rows) / len(rows)
    print(f"  {m.id:<24} ${standalone_cost(m):.5f}  mean quality prior {quality:.3f}  meets 0.75 bar {meets:.0%}")

print("\nINTELLIROUTE")
for scenario, router in SCENARIOS.items():
    print(f"  {scenario}")
    for pref in PREFERENCE_WEIGHTS:
        cost = quality = 0.0
        picks = collections.Counter()
        for p, c in rows:
            d = router.rank(p, c, pref)
            cand = next(x for x in d.candidates if x.model_id == d.recommended_model)
            cost += cand.est_cost_usd
            quality += cand.expected_quality
            picks[cand.model_id] += 1
        print(f"    {pref:<9} ${cost:.5f}  saving vs {STRONGEST.id} {1 - cost / baseline:6.1%}  "
              f"mean quality prior {quality / len(rows):.3f}  {dict(picks)}")

print("\nCOST PER 1,000 REQUESTS BY TRAFFIC MIX (100-character prompt, all models online)")
text = "x" * 100
router = SCENARIOS["A. All models online"]
for mix in ((0.6, 0.3, 0.1), (0.5, 0.35, 0.15), (1 / 3, 1 / 3, 1 / 3), (0.2, 0.3, 0.5)):
    def per_1000(pick):
        return 1000 * sum(w * pick(c).cost(estimate_tokens(text), EXPECTED_OUTPUT_TOKENS[c])
                          for w, c in zip(mix, COMPLEXITY_LEVELS))
    line = "  ".join(f"{m.id} ${per_1000(lambda c, m=m: m):.3f}" for m in MODELS)
    ir = {p: per_1000(lambda c, p=p: router.get(router.rank(text, c, p).recommended_model)) for p in ("balanced", "cost")}
    top = per_1000(lambda c: STRONGEST)
    print(f"  L/M/H {mix[0]:.0%}/{mix[1]:.0%}/{mix[2]:.0%}: {line}")
    for p, v in ir.items():
        print(f"      IntelliRoute {p:<9} ${v:.3f}  saving {1 - v / top:.1%}")
