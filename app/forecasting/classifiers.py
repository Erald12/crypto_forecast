"""
Up/down probability models, calibrators and scoring metrics, NumPy only.

Models (all expose fit(X, y) and predict_proba(X), y being 0/1):
  * LogisticRegressionModel     standardised features, L2 penalty, Newton steps
  * GradientBoostingClassifier  log-loss boosting on the same binned trees as the
                                regression model, with Newton leaf values
  * RandomForestClassifier      the regression forest fitted on 0/1 labels, so a
                                leaf holds the share of up bars

Calibrators (all expose fit(p, y) and transform(p)):
  * IdentityCalibrator          leaves the probabilities alone
  * PlattCalibrator             logistic curve on the logit of the raw probability
  * IsotonicCalibrator          monotone step fit (pool adjacent violators)

Metrics: log_loss, brier, auc, accuracy.

Raw tree-ensemble probabilities are usually over- or under-confident, which is
why the forecaster passes every model through a calibrator that is checked on
data the model did not train on.
"""

import numpy as np
import pandas as pd

from app.forecasting.gradient_boosting import (
    GradientBoostingModel,
    _best_split,
    _tree_predict,
)
from app.forecasting.random_forest import RandomForestModel

EPS = 1e-6


def sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class LogisticRegressionModel:
    """L2-regularised logistic regression fitted with Newton (IRLS) steps."""

    def __init__(self, random_state=42, l2=10.0, max_iter=30, tol=1e-7):
        self.random_state = random_state     # accepted for a common interface
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._mean = None
        self._scale = None
        self._w = None                       # last entry is the intercept

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D with one row per label")
        if len(y) < 50:
            raise ValueError("not enough rows to fit the logistic model")

        self._mean = X.mean(axis=0)
        scale = X.std(axis=0)
        self._scale = np.where(scale > 1e-12, scale, 1.0)
        Z = self._design(X)

        n, k = Z.shape
        penalty = np.full(k, self.l2)
        penalty[-1] = 0.0                    # the intercept is not penalised
        w = np.zeros(k)
        w[-1] = logit(np.clip(y.mean(), 0.01, 0.99))
        for _ in range(self.max_iter):
            p = sigmoid(Z @ w)
            grad = Z.T @ (p - y) + penalty * w
            hess = (Z * (p * (1.0 - p))[:, None]).T @ Z + np.diag(penalty + 1e-9)
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.max(np.abs(step))) < self.tol:
                break
        self._w = w
        return self

    def _design(self, X):
        Z = np.clip((X - self._mean) / self._scale, -5.0, 5.0)
        return np.hstack([Z, np.ones((len(Z), 1))])

    def predict_proba(self, X):
        if self._w is None:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return sigmoid(self._design(X) @ self._w)


class GradientBoostingClassifier(GradientBoostingModel):
    """
    Boosting on the log-odds. Each round grows a tree on the gradient (y - p) and
    sets every leaf to the Newton step sum(gradient) / sum(p * (1 - p)).
    """

    def __init__(self, random_state=42, n_estimators=80, learning_rate=0.05,
                 max_depth=3, min_samples_leaf=50, n_bins=32):
        super().__init__(random_state=random_state, n_estimators=n_estimators,
                         learning_rate=learning_rate, max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf, n_bins=n_bins)
        self._hess = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D with one row per label")
        if len(y) < 2 * self.min_samples_leaf:
            raise ValueError("not enough rows to fit the gradient boosting classifier")

        self._edges = _edges(X, self.n_bins)
        Xb = self._bin(X)
        n = len(y)
        all_idx = np.arange(n)

        base = float(np.clip(y.mean(), 0.01, 0.99))
        self._init = float(logit(base))
        raw = np.full(n, self._init)
        self._trees = []
        for _ in range(self.n_estimators):
            p = sigmoid(raw)
            gradient = y - p
            self._hess = p * (1.0 - p)
            tree = self._grow(Xb, gradient, all_idx, depth=0)
            self._trees.append(tree)
            raw += self.learning_rate * _tree_predict(tree, Xb, all_idx, n)
        self._hess = None
        return self

    def _grow(self, Xb, gradient, idx, depth):
        leaf = self._newton_value(gradient, idx)
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return {"value": leaf}
        split = _best_split(Xb[idx], gradient[idx], self.min_samples_leaf, self.n_bins)
        if split is None:
            return {"value": leaf}
        feat, threshold = split
        go_left = Xb[idx, feat] <= threshold
        return {
            "feat": feat,
            "bin": threshold,
            "left": self._grow(Xb, gradient, idx[go_left], depth + 1),
            "right": self._grow(Xb, gradient, idx[~go_left], depth + 1),
        }

    def _newton_value(self, gradient, idx):
        if len(idx) == 0:
            return 0.0
        value = gradient[idx].sum() / (self._hess[idx].sum() + 1e-9)
        return float(np.clip(value, -2.0, 2.0))

    def predict_proba(self, X):
        return sigmoid(GradientBoostingModel.predict(self, X))

    def predict(self, X):
        return self.predict_proba(X)


class RandomForestClassifier(RandomForestModel):
    """Random forest on 0/1 labels. The average of the leaves is the up probability."""

    def __init__(self, random_state=42, **overrides):
        params = {"n_estimators": 40, "max_depth": 5, "min_samples_leaf": 50}
        params.update(overrides)
        super().__init__(random_state=random_state, **params)

    def predict_proba(self, X):
        return np.clip(RandomForestModel.predict(self, X), 0.001, 0.999)

    def predict(self, X):
        return self.predict_proba(X)


def _edges(X, n_bins):
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.quantile(X, qs, axis=0)


CLASSIFIER_BUILDERS = {
    "logistic": LogisticRegressionModel,
    "gradient_boosting": GradientBoostingClassifier,
    "random_forest": RandomForestClassifier,
}
CLASSIFIER_LABELS = {
    "logistic": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "random_forest": "Random forest",
}


# ---------------------------------------------------------------------------
# Calibrators
# ---------------------------------------------------------------------------

class IdentityCalibrator:
    name = "none"

    def fit(self, p, y):
        return self

    def transform(self, p):
        return np.asarray(p, dtype=float)


class PlattCalibrator:
    """p_cal = sigmoid(a * logit(p) + b), fitted by Newton steps."""

    name = "platt"

    def __init__(self):
        self.a = 1.0
        self.b = 0.0

    def fit(self, p, y):
        x = logit(np.asarray(p, dtype=float))
        y = np.asarray(y, dtype=float)
        a, b = 1.0, 0.0
        ridge = 1e-3
        for _ in range(30):
            q = sigmoid(a * x + b)
            w = q * (1.0 - q)
            g = np.array([np.sum((q - y) * x), np.sum(q - y)])
            h = np.array([[np.sum(w * x * x) + ridge, np.sum(w * x)],
                          [np.sum(w * x), np.sum(w) + ridge]])
            step = np.linalg.solve(h, g)
            a, b = a - step[0], b - step[1]
            if float(np.max(np.abs(step))) < 1e-8:
                break
        self.a, self.b = float(a), float(b)
        return self

    def transform(self, p):
        return sigmoid(self.a * logit(np.asarray(p, dtype=float)) + self.b)


class IsotonicCalibrator:
    """Monotone calibration by pooling adjacent violators, linearly interpolated."""

    name = "isotonic"

    def __init__(self, min_block=30):
        self.min_block = int(min_block)
        self._x = None
        self._y = None

    def fit(self, p, y):
        p = np.asarray(p, dtype=float)
        y = np.asarray(y, dtype=float)
        order = np.argsort(p, kind="mergesort")
        px, py = p[order], y[order]

        # Blocks of [sum of y, count, sum of p]. Merge neighbours until the block
        # means rise, and until every block holds min_block points (less noise).
        blocks = [[py[i], 1.0, px[i]] for i in range(len(py))]
        merged = []
        for block in blocks:
            merged.append(block)
            while len(merged) > 1 and (
                merged[-2][0] / merged[-2][1] >= merged[-1][0] / merged[-1][1]
                or merged[-1][1] < self.min_block
            ):
                top = merged.pop()
                merged[-1][0] += top[0]
                merged[-1][1] += top[1]
                merged[-1][2] += top[2]
        if len(merged) > 1 and merged[-1][1] < self.min_block:
            top = merged.pop()
            merged[-1][0] += top[0]
            merged[-1][1] += top[1]
            merged[-1][2] += top[2]
            # Merging can break monotonicity again; pool until it holds.
            while len(merged) > 1 and merged[-2][0] / merged[-2][1] >= merged[-1][0] / merged[-1][1]:
                top = merged.pop()
                merged[-1][0] += top[0]
                merged[-1][1] += top[1]
                merged[-1][2] += top[2]

        self._x = np.array([b[2] / b[1] for b in merged])
        self._y = np.array([b[0] / b[1] for b in merged])
        return self

    def transform(self, p):
        if self._x is None:
            raise RuntimeError("calibrator is not fitted")
        p = np.asarray(p, dtype=float)
        if len(self._x) == 1:
            return np.full(p.shape, self._y[0])
        return np.interp(p, self._x, self._y)


CALIBRATORS = {
    "none": IdentityCalibrator,
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
}


def crossfit_calibrate(p, y, fold_ids, kind):
    """
    Calibrated probabilities for every row, where the rows of one fold are
    calibrated by a calibrator fitted on the other folds only.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    fold_ids = np.asarray(fold_ids)
    out = np.empty_like(p)
    for fold in np.unique(fold_ids):
        test = fold_ids == fold
        train = ~test
        if kind == "none" or train.sum() < 50:
            out[test] = p[test]
        else:
            out[test] = CALIBRATORS[kind]().fit(p[train], y[train]).transform(p[test])
    return np.clip(out, 0.02, 0.98)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def log_loss(p, y):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier(p, y):
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def accuracy(p, y):
    return float(np.mean((np.asarray(p) >= 0.5) == (np.asarray(y) >= 0.5)))


def auc(p, y):
    """Probability that a random up bar is scored above a random down bar (ties count half)."""
    y = np.asarray(y) >= 0.5
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(np.asarray(p, dtype=float)).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def reliability_table(p, y, edges=(0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 1.0)):
    """Predicted-probability bins against the share of bars that really closed up."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & ((p < hi) if hi < 1.0 else (p <= hi))
        if mask.any():
            rows.append({"lo": float(lo), "hi": float(hi), "n": int(mask.sum()),
                         "mean_pred": float(p[mask].mean()),
                         "actual": float(y[mask].mean())})
    return rows
