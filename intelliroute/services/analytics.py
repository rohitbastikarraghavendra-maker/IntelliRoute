"""Analytics for the dashboard (feature 12) and the monthly budget (Phase-I feature).

Cost saving is measured against the Phase-I baseline: sending every prompt once to the strongest
model (GPT-4o). For each answered prompt:
    baseline = GPT-4o price x the tokens of the prompt's first answer
    actual   = everything IntelliRoute actually spent on that prompt, including escalations,
               user re-sends and failed fallbacks (cached answers cost 0)
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from intelliroute.config import Settings
from intelliroute.storage.db import Database


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]


def budget_status(db: Database, settings: Settings) -> dict:
    spent = db.month_spend()
    limit = settings.budget_limit_usd
    fraction = spent / limit if limit > 0 else 0.0
    if limit > 0 and fraction >= 1:
        status = "exceeded"
    elif limit > 0 and fraction >= settings.budget_alert_fraction:
        status = "warning"
    else:
        status = "ok"
    return {"spent_usd": round(spent, 6), "limit_usd": limit, "fraction": round(fraction, 4),
            "alert_fraction": settings.budget_alert_fraction, "status": status}


def build_analytics(db: Database, settings: Settings) -> dict:
    rows = db.analytics_rows()
    ok = [r for r in rows if r["status"] == "ok"]
    model_calls = [r for r in ok if r["route_reason"] != "cache"]
    cache_hits = [r for r in ok if r["route_reason"] == "cache"]
    failed = [r for r in rows if r["status"] == "error"]

    by_prompt: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_prompt[r["prompt_id"]].append(r)

    timeline, cum_actual, cum_baseline = [], 0.0, 0.0
    total_actual = total_baseline = 0.0
    escalated = overridden = 0
    for pid in sorted(by_prompt):
        calls = by_prompt[pid]
        first_ok = next((c for c in calls if c["status"] == "ok"), None)
        if first_ok is None:
            continue
        actual = sum(c["cost_usd"] or 0 for c in calls if c["status"] == "ok")
        baseline = first_ok["baseline_cost_usd"] or 0
        total_actual += actual
        total_baseline += baseline
        cum_actual += actual
        cum_baseline += baseline
        timeline.append({"prompt_id": pid, "time": first_ok["created_at"],
                         "intelliroute_usd": round(cum_actual, 8), "baseline_usd": round(cum_baseline, 8)})
        reasons = {c["route_reason"] for c in calls}
        escalated += bool(reasons & {"escalation", "user_choice"})
        overridden += "override" in reasons

    answered = len(timeline)
    rated = [r for r in ok if r["feedback"] in ("satisfied", "not_satisfied")]
    satisfied = sum(r["feedback"] == "satisfied" for r in rated)

    models = defaultdict(lambda: {"calls": 0, "failures": 0, "cost_usd": 0.0, "latencies": [], "input_tokens": 0,
                                  "output_tokens": 0, "satisfied": 0, "not_satisfied": 0, "cache_hits": 0})
    for r in rows:
        m = models[r["model_id"]]
        if r["status"] == "error":
            m["failures"] += 1
            continue
        if r["route_reason"] == "cache":
            m["cache_hits"] += 1
        else:
            m["calls"] += 1
            m["cost_usd"] += r["cost_usd"] or 0
            m["latencies"].append(r["latency_ms"] or 0)
            m["input_tokens"] += r["input_tokens"] or 0
            m["output_tokens"] += r["output_tokens"] or 0
        if r["feedback"] in ("satisfied", "not_satisfied"):
            m[r["feedback"]] += 1
    by_model = []
    for model_id, m in models.items():
        lat = m.pop("latencies")
        by_model.append({"model_id": model_id, **m, "cost_usd": round(m["cost_usd"], 8),
                         "avg_latency_ms": round(mean(lat), 1) if lat else None,
                         "p95_latency_ms": _p95(lat)})

    complexity_counts = defaultdict(int)
    for pid, calls in by_prompt.items():
        complexity_counts[calls[0]["complexity"]] += 1

    latencies = [r["latency_ms"] or 0 for r in model_calls]
    summary = {
        "prompts": db.prompt_count(),
        "answered_prompts": answered,
        "model_calls": len(model_calls),
        "failed_calls": len(failed),
        "fallbacks": sum(r["route_reason"] == "fallback" for r in ok),
        "cache_hits": len(cache_hits),
        "cache_hit_rate": round(len(cache_hits) / answered, 4) if answered else None,
        "total_cost_usd": round(total_actual, 8),
        "baseline_cost_usd": round(total_baseline, 8),
        "cost_saving": round(1 - total_actual / total_baseline, 4) if total_baseline else None,
        "input_tokens": sum(r["input_tokens"] or 0 for r in model_calls),
        "output_tokens": sum(r["output_tokens"] or 0 for r in model_calls),
        "avg_latency_ms": round(mean(latencies), 1) if latencies else None,
        "p95_latency_ms": _p95(latencies),
        "satisfaction_rate": round(satisfied / len(rated), 4) if rated else None,
        "rated_answers": len(rated),
        "escalation_rate": round(escalated / answered, 4) if answered else None,
        "override_rate": round(overridden / answered, 4) if answered else None,
        **db.routing_overhead(),
    }
    return {
        "summary": summary,
        "budget": budget_status(db, settings),
        "by_model": sorted(by_model, key=lambda m: -m["calls"]),
        "by_complexity": {k: complexity_counts.get(k, 0) for k in ("low", "medium", "high")},
        "timeline": timeline,
        "requests": rows,
    }
