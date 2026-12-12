"""Cost-sensitive decision rule (Bayes minimum expected cost).

Routing errors are not equally bad. Sending a hard prompt to a weak model produces a poor answer
(under-classification); sending an easy prompt to a strong model only costs a little more money
(over-classification). So instead of taking the most probable class, IntelliRoute picks the class
with the lowest expected misrouting cost:

    predict  argmin_j  sum_i  P(i | prompt) * COST[i][j]

COST[true][predicted], in the order low, medium, high.
"""

from __future__ import annotations

import numpy as np

LABELS = ["low", "medium", "high"]

COST_MATRIX = np.array([
    #  predicted:  low  medium  high
    [0.0, 1.0, 2.0],   # true low:    over-classification only costs money
    [2.0, 0.0, 1.0],   # true medium
    [4.0, 2.0, 0.0],   # true high:   under-classification hurts answer quality most
])


def min_expected_cost(probabilities: np.ndarray, cost: np.ndarray = COST_MATRIX) -> np.ndarray:
    """probabilities: (n, 3) in LABELS order. Returns predicted class indices, shape (n,)."""
    expected = np.asarray(probabilities) @ cost  # (n, 3): expected cost of each prediction
    return expected.argmin(axis=1)


def level(label: str) -> int:
    return LABELS.index(label)
