"""Cost model and decision rules.

Every flagged transaction costs `c` (manual review or customer friction).
Every missed fraud costs its transaction amount (chargeback). A caught fraud
costs only the review. Flagging is worth it when the expected loss avoided,
p * amount, exceeds `c`.
"""
from __future__ import annotations

import numpy as np


def decide(p, amount, c: float) -> np.ndarray:
    return (np.asarray(p) * np.asarray(amount)) > c


def cost_vector(flag, y, amount, c: float) -> np.ndarray:
    flag = np.asarray(flag, dtype=bool)
    y = np.asarray(y)
    amount = np.asarray(amount, dtype=float)
    return c * flag + amount * ((y == 1) & ~flag)


def best_single_feature_rule(X, y, amount, c: float, features, n_grid: int = 200):
    """The 'incumbent': one feature, one threshold, tuned on cost.

    Stands in for a hand-written rule. Returns (feature, direction, threshold).
    direction is +1 (flag if x >= t) or -1 (flag if x <= t).
    """
    best = (np.inf, None)
    for f in features:
        col = X[f].to_numpy()
        for direction in (1, -1):
            for t in np.unique(np.quantile(col, np.linspace(0.001, 0.999, n_grid))):
                flag = col >= t if direction == 1 else col <= t
                cost = cost_vector(flag, y, amount, c).sum()
                if cost < best[0]:
                    best = (cost, (f, direction, float(t)))
    return best[1]


def apply_rule(X, rule) -> np.ndarray:
    f, direction, t = rule
    col = X[f].to_numpy()
    return col >= t if direction == 1 else col <= t
