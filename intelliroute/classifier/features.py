"""Structural prompt features, used alongside the sentence embedding.

These describe the *shape* of a prompt (length, enumerations, code, maths, numbers). There are no
keyword lists: what a prompt *means* comes from the transformer embedding, and how each feature
affects the label is learned from data.
"""

from __future__ import annotations

import math
import re

import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?]+(?:\s|$)")
_LIST_ITEM = re.compile(r"(?:^|\n)\s*(?:\d+[.)]|[-*•])\s+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_CODE = re.compile(r"```|\bdef\s+\w+\(|\bclass\s+\w+|[{};]\s*$|==|!=|=>|\w+\(\)", re.MULTILINE)
_MATH = re.compile(r"\d\s*[-+*/^=]\s*\d|\bd[xy]/d[xy]\b|[∫∑√≤≥]|\^\d")

STRUCTURAL_FEATURES = [
    "log_words",
    "log_chars",
    "sentences",
    "questions",
    "commas",
    "avg_word_length",
    "numbers",
    "list_items",
    "has_code",
    "has_math",
]


def structural_features(text: str) -> dict[str, float]:
    words = _WORD.findall(text)
    n = len(words)
    return {
        "log_words": math.log1p(n),
        "log_chars": math.log1p(len(text)),
        "sentences": float(max(1, len(_SENTENCE_END.findall(text)))),
        "questions": float(text.count("?")),
        "commas": float(text.count(",")),
        "avg_word_length": sum(len(w) for w in words) / n if n else 0.0,
        "numbers": float(len(_NUMBER.findall(text))),
        "list_items": float(len(_LIST_ITEM.findall(text))),
        "has_code": 1.0 if _CODE.search(text) else 0.0,
        "has_math": 1.0 if _MATH.search(text) else 0.0,
    }


def structural_matrix(texts: list[str]) -> np.ndarray:
    return np.array([[structural_features(t)[k] for k in STRUCTURAL_FEATURES] for t in texts], dtype=float)
