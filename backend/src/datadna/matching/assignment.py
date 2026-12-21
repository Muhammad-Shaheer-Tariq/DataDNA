"""Maximum weight one-to-one equivalences for a table pair."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(scores, threshold):
    if not scores:
        return set()
    left, right = [sorted({p[i] for p in scores}) for i in (0, 1)]
    weights = np.array([[scores.get((a, b), 0) for b in right] for a in left])
    rows, cols = linear_sum_assignment(np.where(weights >= threshold, weights, 0), maximize=True)
    return {
        (left[i], right[j]) for i, j in zip(rows, cols, strict=True) if weights[i, j] >= threshold
    }
