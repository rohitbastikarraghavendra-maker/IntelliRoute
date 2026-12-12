"""Merge data/training/*.csv into data/training_prompts.csv.

Removes near-duplicates, and removes any training prompt too similar to a prompt in the test sets
(data/complexity_dataset.csv, data/challenge_prompts.csv), so test accuracy is not inflated by leakage.

Usage (from the project root):
    .venv\\Scripts\\python scripts\\build_training_set.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = sorted((ROOT / "data" / "training").glob("*.csv"))
TEST_SETS = [ROOT / "data" / "complexity_dataset.csv", ROOT / "data" / "challenge_prompts.csv"]
OUT = ROOT / "data" / "training_prompts.csv"
# Jaccard similarity of word sets. 0.8 removes near-identical prompts but keeps prompts that only
# share a template ("capital of Kerala" vs "capital of France" ask different questions).
SIMILARITY = 0.8


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def similar(a: set[str], b: set[str]) -> bool:
    return bool(a) and bool(b) and len(a & b) / len(a | b) >= SIMILARITY


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    test_words = [(words(r["prompt"]), r["prompt"]) for p in TEST_SETS if p.exists() for r in read(p)]
    kept, seen = [], []
    leaks, dups = [], 0
    for path in SOURCES:
        for row in read(path):
            prompt, label = row["prompt"].strip(), row["label"].strip().lower()
            w = words(prompt)
            match = next((t for tw, t in test_words if similar(w, tw)), None)
            if match:
                leaks.append((prompt, match))
                continue
            if any(similar(w, s) for s in seen):
                dups += 1
                continue
            seen.append(w)
            kept.append({"prompt": prompt, "label": label, "source": path.stem})

    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "label", "source"], quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(kept)
    counts = {l: sum(r["label"] == l for r in kept) for l in ("low", "medium", "high")}
    print(f"{OUT.name}: {len(kept)} prompts {counts}; removed {dups} near-duplicates and "
          f"{len(leaks)} too similar to a test prompt")
    for prompt, match in leaks:
        print(f"  leak removed: {prompt!r}  ~  {match!r}")


if __name__ == "__main__":
    main()
