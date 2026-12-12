"""Load the trained complexity classifier and classify prompts.

Prediction: sentence embedding (+ structural features) -> trained classifier -> class
probabilities -> minimum-expected-cost decision (see decision.py).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from intelliroute.classifier.decision import LABELS, min_expected_cost
from intelliroute.classifier.embeddings import configure_for_serving, embed
from intelliroute.classifier.features import structural_features, structural_matrix


@dataclass
class ComplexityResult:
    label: str
    confidence: float
    probabilities: dict[str, float]
    most_likely: str
    features: dict[str, float]
    latency_ms: float
    embedding: np.ndarray | None = None  # unit-length sentence embedding, reused by the semantic cache


class ComplexityClassifier:
    def __init__(self, bundle: dict, metrics: dict | None = None):
        self.bundle = bundle
        self.name = bundle["name"]
        self.estimator = bundle["estimator"]
        self.metrics = metrics or {}

    @classmethod
    def load(cls, model_path: Path, metrics_path: Path | None = None) -> "ComplexityClassifier":
        bundle = joblib.load(model_path)
        if "estimator" not in bundle:
            raise ValueError("Classifier file is from an older version; retrain with scripts/train_classifier.py")
        metrics = {}
        if metrics_path and metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        clf = cls(bundle, metrics)
        if bundle["kind"] == "embedding":
            configure_for_serving()
        clf.predict("warm up")  # load the transformer now rather than on the first request
        return clf

    def _inputs(self, texts: list[str]):
        """Return (classifier input, embeddings or None)."""
        if self.bundle["kind"] == "tfidf":
            return np.array(texts, dtype=object), None
        emb = embed(texts, self.bundle["embedding_model"])
        X = np.hstack([emb, structural_matrix(texts)]) if self.bundle["use_structural"] else emb
        return X, emb

    def predict(self, text: str) -> ComplexityResult:
        start = time.perf_counter()
        X, emb = self._inputs([text])
        proba = self.estimator.predict_proba(X)[0]
        classes = list(self.estimator.classes_)
        ordered = np.array([proba[classes.index(l)] for l in LABELS])
        label = LABELS[int(min_expected_cost(ordered[None, :])[0])]
        latency_ms = (time.perf_counter() - start) * 1000
        probabilities = {l: round(float(p), 4) for l, p in zip(LABELS, ordered)}
        return ComplexityResult(
            label=label,
            confidence=probabilities[label],
            probabilities=probabilities,
            most_likely=LABELS[int(ordered.argmax())],
            features={k: round(v, 3) for k, v in structural_features(text).items()},
            latency_ms=round(latency_ms, 2),
            embedding=emb[0] if emb is not None else None,
        )
