"""Sentence embeddings from a pretrained transformer (sentence-transformers).

Each prompt becomes a 384-dimensional unit vector that captures its meaning, so prompts with
similar intent (such as "build a complete app for 10 lakh users" and "design a scalable
platform") land close together even when they share no words.
"""

from __future__ import annotations

import threading

import numpy as np

EMBEDDING_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}

_models: dict = {}
_lock = threading.Lock()


def _load(model_name: str):
    with _lock:
        if model_name not in _models:
            from sentence_transformers import SentenceTransformer  # heavy import, done lazily

            _models[model_name] = SentenceTransformer(model_name, device="cpu")
        return _models[model_name]


def configure_for_serving() -> None:
    """Use one PyTorch CPU thread per request.

    The web server handles requests on pooled worker threads. With PyTorch's default (one thread
    per core), every new worker thread pays to spin up a thread team: 50-300 ms on a 14-core
    laptop, versus about 20 ms for a single short prompt on one thread.
    """
    import torch

    torch.set_num_threads(1)


def embed(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    model = _load(model_name)
    vectors = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
    return np.asarray(vectors, dtype=np.float32)
