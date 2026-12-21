"""Fitted estimators with temperature calibration and validation cutoffs."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

TASKS = ("type_clf", "matcher", "join_scorer")


@dataclass
class Predictor:
    estimator: object
    temperature: float = 1.0
    threshold: float = 0.5

    def probabilities(self, x):
        p = self.estimator.predict_proba(x).clip(1e-9, 1) ** (1 / self.temperature)
        return p / p.sum(axis=1, keepdims=True)

    def calibrate(self, rows, binary):
        x = [r["x"] for r in rows]
        y = np.array([r["y"] for r in rows])
        target = y[:, None] == self.estimator.classes_
        losses = {}
        for t in (0.5, 0.75, 1.0, 1.5, 2.0):
            self.temperature = t
            losses[t] = np.square(self.probabilities(x) - target).sum()
        self.temperature = min(losses, key=losses.get)
        p = self.probabilities(x)
        if binary:
            self.threshold = float(
                max([0.5, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9], key=lambda t: f1_score(y, p[:, 1] >= t))
            )
        else:
            self.threshold = float(np.quantile(p.max(axis=1), 0.1))


def fit(rows, seed, tree=False):
    est = (
        RandomForestClassifier(n_estimators=80, class_weight="balanced", random_state=seed)
        if tree
        else LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    )
    pipe = make_pipeline(DictVectorizer(), est)
    return Predictor(pipe.fit([r["x"] for r in rows], [r["y"] for r in rows]))


def classify(model, cols):
    p = model.probabilities([c.features for c in cols])
    for c, s in zip(cols, p, strict=True):
        c.label = str(model.estimator.classes_[s.argmax()])
        c.confidence = float(s.max())
    return p
