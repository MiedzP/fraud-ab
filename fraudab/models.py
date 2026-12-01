"""Baseline logistic regression, gradient boosting and a Platt calibrator."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def positive_weight(y: np.ndarray, scheme: str) -> float:
    """Weight for the positive class under an imbalance scheme."""
    n_pos = max(int(np.sum(y)), 1)
    ratio = (len(y) - n_pos) / n_pos
    return {"none": 1.0, "sqrt": float(np.sqrt(ratio)), "balanced": float(ratio)}[scheme]


def sample_weights(y: np.ndarray, scheme: str) -> np.ndarray:
    w = np.ones(len(y))
    w[np.asarray(y) == 1] = positive_weight(y, scheme)
    return w


def fit_logreg(X, y):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000),
    )
    model.fit(X, y)
    return model


def fit_gb(X, y, scheme: str = "sqrt", seed: int = 0):
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=5,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(X, y, sample_weight=sample_weights(np.asarray(y), scheme))
    return model


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class PlattCalibrator:
    """Maps a model score to a probability using logistic regression on logit(score).

    Class weighting shifts scores away from true probabilities; this puts them
    back on the real base-rate scale so cost decisions are valid.
    """

    def fit(self, scores, y):
        self.lr_ = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(scores), y)
        return self

    def predict(self, scores):
        return self.lr_.predict_proba(_logit(scores))[:, 1]
