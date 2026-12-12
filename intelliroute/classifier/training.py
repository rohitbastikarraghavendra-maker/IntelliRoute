"""Train, compare and select the prompt-complexity classifier.

Data
  training set   data/generated_prompts.csv   (generated with Gemini under data/LABELING_RUBRIC.md)
  test set A     data/complexity_dataset.csv  (hand-written by the team; never used for training
                                               or model selection)
  test set B     data/challenge_prompts.csv   (hand-written hard cases: short-but-hard and
                                               long-but-easy prompts)

Candidates
  tfidf+logreg          baseline: TF-IDF word n-grams + Logistic Regression
  <emb>+logreg          sentence embedding + structural features + Logistic Regression
  <emb>+svm             ... + SVM with RBF kernel (Platt-scaled probabilities)
  <emb>+mlp             ... + multi-layer perceptron (one hidden layer of 256)
  <emb>+logreg-nostruct ablation: embedding only
  where <emb> is all-MiniLM-L6-v2 ("minilm") or bge-small-en-v1.5 ("bge-small").

Protocol
  Nested cross-validation on the training set: the inner 3-fold grid search tunes
  hyper-parameters, and the outer stratified 5-fold split measures the tuned model. The candidate
  with the best outer macro-F1 (using the cost-sensitive decision rule) is selected, then scored
  on test sets A and B. The deployed model is refit on the training set plus test set A.
  Test set B is never trained on.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from intelliroute.classifier.decision import COST_MATRIX, LABELS, min_expected_cost
from intelliroute.classifier.embeddings import EMBEDDING_MODELS, embed
from intelliroute.classifier.features import STRUCTURAL_FEATURES, structural_matrix

RANDOM_STATE = 42
N_STRUCT = len(STRUCTURAL_FEATURES)


# ----------------------------------------------------------------- candidates
@dataclass
class Candidate:
    name: str
    kind: str                      # "tfidf" (input: texts) | "embedding" (input: feature matrix)
    embedding_key: str | None
    use_structural: bool
    make: Callable[[int], Pipeline]  # dim of the embedding -> unfitted pipeline
    grid: dict


def _embedding_pipeline(clf, dim: int, use_structural: bool) -> Pipeline:
    if use_structural:
        pre = ColumnTransformer([
            ("embedding", "passthrough", list(range(dim))),
            ("structure", StandardScaler(), list(range(dim, dim + N_STRUCT))),
        ])
    else:
        pre = "passthrough"
    return Pipeline([("pre", pre), ("clf", clf)])


def _logreg() -> LogisticRegression:
    return LogisticRegression(max_iter=5000, class_weight="balanced")


def build_candidates(embedding_keys: list[str], fast: bool = False) -> list[Candidate]:
    if fast:  # quick single model, used for tests and first start-up without a trained model
        key = embedding_keys[0]
        return [Candidate(f"{key}+logreg", "embedding", key, True,
                          lambda d: _embedding_pipeline(_logreg(), d, True), {"clf__alpha": [0.1]})]
    cands = [Candidate(
        "tfidf+logreg", "tfidf", None, False,
        lambda d: Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", _logreg())]),
        {"clf__alpha": [0.03, 0.1, 0.3]},
    )]
    for key in embedding_keys:
        cands += [
            Candidate(f"{key}+logreg", "embedding", key, True,
                      lambda d: _embedding_pipeline(_logreg(), d, True), {"clf__alpha": [0.03, 0.1, 0.3, 1.0]}),
            Candidate(f"{key}+svm", "embedding", key, True,
                      lambda d: _embedding_pipeline(SVC(kernel="rbf", probability=True, class_weight="balanced",
                                                        random_state=RANDOM_STATE), d, True),
                      {"clf__C": [1.0, 3.0, 10.0]}),
            Candidate(f"{key}+mlp", "embedding", key, True,
                      lambda d: _embedding_pipeline(MLPClassifier(hidden_layer_sizes=(256,), max_iter=1000,
                                                                  random_state=RANDOM_STATE), d, True),
                      {"clf__alpha": [1e-3, 1e-2, 1e-1]}),
        ]
    key = embedding_keys[0]
    cands.append(Candidate(f"{key}+logreg-nostruct", "embedding", key, False,
                           lambda d: _embedding_pipeline(_logreg(), d, False), {"clf__alpha": [0.03, 0.1, 0.3, 1.0]}))
    return cands


# ----------------------------------------------------------------- data and features
def load_labelled(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["prompt"] = df["prompt"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {path.name}: {sorted(unknown)}")
    return df[["prompt", "label"]].drop_duplicates(subset="prompt").reset_index(drop=True)


class FeatureCache:
    """Embeds every distinct prompt once per embedding model."""

    def __init__(self, texts: list[str]):
        self.texts = list(dict.fromkeys(texts))
        self.index = {t: i for i, t in enumerate(self.texts)}
        self.struct = structural_matrix(self.texts)
        self.embeddings: dict[str, np.ndarray] = {}

    def matrix(self, cand: Candidate, texts: list[str]):
        if cand.kind == "tfidf":
            return np.array(texts, dtype=object)
        if cand.embedding_key not in self.embeddings:
            self.embeddings[cand.embedding_key] = embed(self.texts, EMBEDDING_MODELS[cand.embedding_key])
        rows = [self.index[t] for t in texts]
        emb = self.embeddings[cand.embedding_key][rows]
        return np.hstack([emb, self.struct[rows]]) if cand.use_structural else emb

    def dim(self, cand: Candidate) -> int:
        return 0 if cand.kind == "tfidf" else self.embeddings[cand.embedding_key].shape[1]


# ----------------------------------------------------------------- metrics
def _ordered_proba(model, X) -> np.ndarray:
    proba = model.predict_proba(X)
    order = [list(model.classes_).index(l) for l in LABELS]
    return proba[:, order]


def score_predictions(y_true: list[str], y_pred: list[str]) -> dict:
    t = np.array([LABELS.index(l) for l in y_true])
    p = np.array([LABELS.index(l) for l in y_pred])
    return {
        "accuracy": round(float(accuracy_score(t, p)), 4),
        "f1_macro": round(float(f1_score(t, p, average="macro", labels=[0, 1, 2], zero_division=0)), 4),
        "under_classification_rate": round(float(np.mean(p < t)), 4),
        "severe_under_rate": round(float(np.mean((t == 2) & (p == 0))), 4),
        "over_classification_rate": round(float(np.mean(p > t)), 4),
        "confusion_matrix": confusion_matrix(t, p, labels=[0, 1, 2]).tolist(),
    }


def evaluate(y_true: list[str], proba: np.ndarray) -> dict:
    return {
        "argmax": score_predictions(y_true, [LABELS[i] for i in proba.argmax(axis=1)]),
        "cost_sensitive": score_predictions(y_true, [LABELS[i] for i in min_expected_cost(proba)]),
    }


def _fit(cand: Candidate, X, y, dim: int, inner_folds: int = 3):
    search = GridSearchCV(cand.make(dim), cand.grid, cv=StratifiedKFold(inner_folds, shuffle=True,
                                                                         random_state=RANDOM_STATE),
                          scoring="f1_macro", n_jobs=-1)
    search.fit(X, y)
    return search


# ----------------------------------------------------------------- main entry point
def train_and_save(train_path: Path, test_paths: dict[str, Path], model_path: Path, metrics_path: Path,
                   embedding_keys: list[str] | None = None, fast: bool = False, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    embedding_keys = embedding_keys or (["minilm"] if fast else list(EMBEDDING_MODELS))

    train = load_labelled(train_path)
    tests = {name: load_labelled(p) for name, p in test_paths.items() if p.exists() and p != train_path}
    log(f"Training set: {train_path.name}, {len(train)} prompts "
        + " ".join(f"{l}={int((train.label == l).sum())}" for l in LABELS))
    for name, df in tests.items():
        log(f"Test set '{name}': {len(df)} prompts")

    all_texts = train.prompt.tolist() + [t for df in tests.values() for t in df.prompt]
    cache = FeatureCache(all_texts)
    X_text, y = train.prompt.tolist(), train.label.tolist()

    candidates = build_candidates(embedding_keys, fast)
    results = []
    for cand in candidates:
        start = time.perf_counter()
        X = cache.matrix(cand, X_text)
        dim = cache.dim(cand)
        entry = {"name": cand.name, "embedding_model": EMBEDDING_MODELS.get(cand.embedding_key),
                 "structural_features": cand.use_structural}
        if not fast:
            outer = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
            fold_scores = []
            for tr, te in outer.split(X, y):
                model = _fit(cand, X[tr], [y[i] for i in tr], dim)
                proba = _ordered_proba(model, X[te])
                fold_scores.append(evaluate([y[i] for i in te], proba))
            entry["cv"] = {
                rule: {m: {"mean": round(float(np.mean([f[rule][m] for f in fold_scores])), 4),
                           "std": round(float(np.std([f[rule][m] for f in fold_scores])), 4)}
                       for m in ("accuracy", "f1_macro", "under_classification_rate")}
                for rule in ("argmax", "cost_sensitive")
            }
        model = _fit(cand, X, y, dim)
        entry["best_params"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in model.best_params_.items()}
        entry["tests"] = {name: evaluate(df.label.tolist(), _ordered_proba(model, cache.matrix(cand, df.prompt.tolist())))
                          for name, df in tests.items()}
        entry["seconds"] = round(time.perf_counter() - start, 1)
        results.append(entry)

        cv = entry.get("cv", {}).get("cost_sensitive", {})
        line = f"  {cand.name:<26}"
        if cv:
            line += f" CV macro-F1 {cv['f1_macro']['mean']:.3f} ± {cv['f1_macro']['std']:.3f}"
        for name, res in entry["tests"].items():
            line += f" | {name} acc {res['cost_sensitive']['accuracy']:.3f}"
        log(line + f"  ({entry['seconds']}s)")

    if fast:
        best = results[0]
    else:
        best = max(results, key=lambda r: r["cv"]["cost_sensitive"]["f1_macro"]["mean"])
    best_cand = next(c for c in candidates if c.name == best["name"])
    log(f"Selected: {best['name']}  {best['best_params']}")

    # Deployed model: refit on the training set plus test set A (test set B stays unseen).
    final_df = pd.concat([train] + ([tests["handwritten"]] if "handwritten" in tests else []), ignore_index=True)
    final_df = final_df.drop_duplicates(subset="prompt")
    X_final = cache.matrix(best_cand, final_df.prompt.tolist())
    final_model = _fit(best_cand, X_final, final_df.label.tolist(), cache.dim(best_cand)).best_estimator_
    final_texts = set(final_df.prompt)
    deployed_tests = {  # only test sets the deployed model has not been trained on
        name: evaluate(df.label.tolist(), _ordered_proba(final_model, cache.matrix(best_cand, df.prompt.tolist())))
        for name, df in tests.items() if not set(df.prompt) & final_texts
    }
    for name, res in deployed_tests.items():
        log(f"Deployed model on unseen '{name}': accuracy {res['cost_sensitive']['accuracy']:.3f}")

    bundle = {
        "name": best["name"],
        "kind": best_cand.kind,
        "embedding_model": EMBEDDING_MODELS.get(best_cand.embedding_key),
        "use_structural": best_cand.use_structural,
        "estimator": final_model,
        "labels": LABELS,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    # Single-prompt latency, the way the API calls it (embedding included).
    from intelliroute.classifier.model import ComplexityClassifier
    clf = ComplexityClassifier(bundle)
    sample = final_df.prompt.tolist()[:50]
    clf.predict(sample[0])  # warm-up
    t0 = time.perf_counter()
    for p in sample:
        clf.predict(p)
    latency = (time.perf_counter() - t0) * 1000 / len(sample)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_set": {"file": train_path.name, "n": len(train),
                         "class_counts": {l: int((train.label == l).sum()) for l in LABELS}},
        "test_sets": {name: {"n": len(df)} for name, df in tests.items()},
        "final_model_trained_on": len(final_df),
        "selected_model": best["name"],
        "selected_params": best["best_params"],
        "decision_rule": {"type": "minimum expected cost", "labels": LABELS, "cost_matrix": COST_MATRIX.tolist()},
        "selected": best,
        "deployed_model_tests": deployed_tests,
        "comparison": results,
        "mean_inference_latency_ms": round(latency, 2),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"Mean single-prompt classification latency: {latency:.1f} ms")
    log(f"Saved model to {model_path} and metrics to {metrics_path}")
    return metrics
