"""Train, compare and select the prompt-complexity classifier.

Usage (from the project root):
    .venv\\Scripts\\python scripts\\train_classifier.py          # full comparison (a few minutes)
    .venv\\Scripts\\python scripts\\train_classifier.py --fast   # single model, no cross-validation
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intelliroute.config import get_settings  # noqa: E402
from intelliroute.classifier.training import train_and_save  # noqa: E402


def training_paths(s):
    """Generated prompts train the model; the hand-written sets test it."""
    if s.generated_dataset_path.exists():
        return s.generated_dataset_path, {"handwritten": s.dataset_path, "challenge": s.challenge_dataset_path}
    print("data/generated_prompts.csv not found: training on the hand-written set instead.")
    return s.dataset_path, {"challenge": s.challenge_dataset_path}


if __name__ == "__main__":
    s = get_settings()
    train, tests = training_paths(s)
    train_and_save(train, tests, s.classifier_path, s.classifier_metrics_path, fast="--fast" in sys.argv)
