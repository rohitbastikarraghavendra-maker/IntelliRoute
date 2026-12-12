"""Generate a larger, more varied labelled training set with Gemini.

The hand-written prompts in data/complexity_dataset.csv are kept OUT of training-set generation
and used as an external test set, so the reported accuracy measures generalisation to prompts
written by people rather than by the generator.

Usage (from the project root; needs GEMINI_API_KEY):
    .venv\\Scripts\\python scripts\\generate_training_prompts.py
Output: data/generated_prompts.csv  (prompt, label, domain, source)
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intelliroute.config import get_settings  # noqa: E402

MODEL = "gemini-3.5-flash"
PER_REQUEST = 12
# Merged into data/training_prompts.csv by scripts/build_training_set.py.
# Note: free-tier Gemini keys allow only about 20 requests/day for gemini-3.5-flash.
OUT = ROOT / "data" / "training" / "gemini_generated.csv"
HELD_OUT = [ROOT / "data" / "complexity_dataset.csv", ROOT / "data" / "challenge_prompts.csv"]

DOMAINS = [
    "programming and software engineering", "data science and machine learning", "web and mobile development",
    "databases and SQL", "computer networks and cloud/DevOps", "cybersecurity", "mathematics", "physics",
    "chemistry and biology", "history", "geography and travel", "economics and personal finance",
    "business, startups and marketing", "law, government and public policy (India and global)",
    "creative writing and poetry", "education and exam preparation", "health, fitness and nutrition",
    "cooking and everyday life", "careers, resumes and interviews", "Indian culture, cricket and festivals",
    "product management and UX design", "electronics and IoT", "environment and climate", "philosophy and ethics",
]

RUBRIC = (ROOT / "data" / "LABELING_RUBRIC.md").read_text(encoding="utf-8")

STYLE = """Vary the prompts a lot:
- lengths from 3 words to about 60 words
- questions, commands, casual chat, formal requests
- some in Indian English (lakh, crore, rupees and so on), some with small typos or lowercase
- different user types: students, developers, business owners, curious people
Do not number the prompts. Do not repeat a template. Each prompt must be something a real user would type to a chatbot."""


def build_request(label: str, domain: str) -> str:
    extra = {
        "low": "Include a few long, chatty prompts whose real question is still simple.",
        "medium": "Mix explanations, comparisons, writing tasks, single pieces of code and how-to plans.",
        "high": "Include a few very short prompts that ask for something big (for example 'build a complete X "
                "app for N users'), as well as detailed multi-constraint prompts.",
    }[label]
    return (f"{RUBRIC}\n\nWrite {PER_REQUEST} distinct user prompts in the domain '{domain}' that belong "
            f"to the {label.upper()} complexity class under this rubric. {extra}\n{STYLE}\n"
            'Return JSON: {"prompts": ["...", "..."]}')


def call_gemini(client: httpx.Client, key: str, text: str) -> list[str]:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {
            "temperature": 1.0,
            "responseMimeType": "application/json",
            "responseSchema": {"type": "OBJECT", "properties": {"prompts": {"type": "ARRAY", "items": {"type": "STRING"}}},
                               "required": ["prompts"]},
        },
    }
    for attempt in range(5):
        r = client.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                        headers={"x-goog-api-key": key}, json=payload)
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"]["parts"]
            body = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return [p.strip() for p in json.loads(body)["prompts"] if isinstance(p, str) and p.strip()]
        if r.status_code in (429, 500, 503):
            time.sleep(5 * (attempt + 1))
            continue
        raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError("Gemini kept failing after retries")


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def too_similar(a: set[str], b: set[str]) -> bool:
    return bool(a) and bool(b) and len(a & b) / len(a | b) >= 0.7


def main() -> None:
    key = get_settings().gemini_api_key
    if not key:
        sys.exit("GEMINI_API_KEY is not set")
    held_out = []
    for path in HELD_OUT:
        if path.exists():
            with path.open(encoding="utf-8") as f:
                held_out += [words(row["prompt"]) for row in csv.DictReader(f)]

    jobs = [(label, domain) for label in ("low", "medium", "high") for domain in DOMAINS]
    rows: list[dict] = []
    with httpx.Client(timeout=120) as client, ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(call_gemini, client, key, build_request(l, d)): (l, d) for l, d in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            label, domain = futures[fut]
            try:
                prompts = fut.result()
            except Exception as exc:  # keep going; report at the end
                print(f"[{i}/{len(jobs)}] {label:<6} {domain}: FAILED {exc}")
                continue
            rows += [{"prompt": p, "label": label, "domain": domain, "source": MODEL} for p in prompts]
            print(f"[{i}/{len(jobs)}] {label:<6} {domain}: {len(prompts)}")

    # De-duplicate, and drop anything too close to the held-out test prompts (no leakage).
    kept, seen = [], []
    dropped_dup = dropped_leak = 0
    for row in rows:
        w = words(row["prompt"])
        if any(too_similar(w, h) for h in held_out):
            dropped_leak += 1
            continue
        if any(too_similar(w, s) for s in seen):
            dropped_dup += 1
            continue
        seen.append(w)
        kept.append(row)

    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "label", "domain", "source"], quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(kept)
    counts = {l: sum(r["label"] == l for r in kept) for l in ("low", "medium", "high")}
    print(f"Saved {len(kept)} prompts to {OUT} {counts} "
          f"(dropped {dropped_dup} near-duplicates, {dropped_leak} too close to the test sets)")


if __name__ == "__main__":
    main()
