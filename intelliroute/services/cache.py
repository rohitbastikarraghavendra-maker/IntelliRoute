"""Response cache (feature 14): reuse an earlier good answer instead of calling a model again.

Two levels, checked in order:
  1. exact     the normalised English prompt matches an earlier prompt word for word
  2. semantic  cosine similarity of the prompts' sentence embeddings >= threshold (default 0.97;
               0.95 would match "reverse a string in Python" with the Java version).
               The embedding is the one the complexity classifier has already computed, so the
               lookup adds no model call.

Only answers that succeeded, were not marked "not satisfied", and are younger than the TTL are
reused. A semantic hit also needs the same numbers in both prompts: "what is 15 + 27" and
"what is 15 + 28" embed almost identically but need different answers.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np

from intelliroute.storage.db import Database

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NON_WORD = re.compile(r"[^\w\s]")


def normalise(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def numbers(text: str) -> list[str]:
    return sorted(_NUMBER.findall(text))


class ResponseCache:
    def __init__(self, db: Database, *, enabled: bool = True, similarity: float = 0.97, ttl_hours: float = 168):
        self.db = db
        self.enabled = enabled
        self.similarity = similarity
        self.ttl_hours = ttl_hours

    def lookup(self, english_text: str, embedding: np.ndarray | None, exclude_prompt: int | None = None) -> dict | None:
        if not self.enabled:
            return None
        candidates = [c for c in self.db.cache_candidates(self.ttl_hours) if c["prompt_id"] != exclude_prompt]
        if not candidates:
            return None

        key = normalise(english_text)
        exact = [c for c in candidates if normalise(c["english_text"]) == key]
        if exact:
            return self._hit(max(exact, key=lambda c: c["response_id"]), "exact", 1.0)

        if embedding is None:
            return None
        nums = numbers(english_text)
        with_vectors = [c for c in candidates if c["embedding"] is not None and c["embedding"].shape == embedding.shape]
        if not with_vectors:
            return None
        matrix = np.stack([c["embedding"] for c in with_vectors])
        sims = matrix @ embedding  # embeddings are unit length, so the dot product is cosine similarity
        for idx in np.argsort(-sims):
            if sims[idx] < self.similarity:
                break
            cand = with_vectors[idx]
            if numbers(cand["english_text"]) == nums:
                return self._hit(cand, "semantic", float(sims[idx]))
        return None

    @staticmethod
    def _hit(cand: dict, kind: str, similarity: float) -> dict:
        created = datetime.fromisoformat(cand["created_at"])
        age_minutes = (datetime.now(timezone.utc) - created).total_seconds() / 60
        return {
            "kind": kind,
            "similarity": round(similarity, 4),
            "source_prompt_id": cand["prompt_id"],
            "source_response_id": cand["response_id"],
            "source_prompt": cand["english_text"],
            "model_id": cand["model_id"],
            "age_minutes": round(age_minutes, 1),
            "preview": cand["response_text"][:300],
        }
