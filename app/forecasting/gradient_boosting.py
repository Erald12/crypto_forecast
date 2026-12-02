"""
Gradient boosting regressor implemented with NumPy only.

scikit-learn cannot be built for Android with python-for-android, so this module
provides the same fit/predict interface using NumPy.

Method:
  * Each feature is binned into quantile buckets (n_bins per feature).
  * Trees are grown level by level on the binned features. Each split is chosen
    by the best squared-error reduction, computed with np.bincount over all
    features at once.
  * Boosting: each tree fits the current residuals, and its output is added to
    the prediction with a shrinkage factor (learning_rate).

Determinism: no random sampling is used, so results are reproducible. The
random_state argument is accepted for compatibility.
"""

import numpy as np


class GradientBoostingModel:
    def __init__(self, random_state=42, n_estimators=150, learning_rate=0.05,
                 max_depth=3, min_samples_leaf=20, n_bins=32):
        self.random_state = random_state
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.n_bins = int(n_bins)
        self._edges = None
        self._init = 0.0
        self._trees = []

    # -- public --------------------------------------------------------------

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D with one row per target value")
        if len(y) < 2 * self.min_samples_leaf:
            raise ValueError("not enough rows to fit the gradient boosting model")

        self._edges = _quantile_edges(X, self.n_bins)
        Xb = self._bin(X)

        self._init = float(y.mean())
        pred = np.full(len(y), self._init)
        all_idx = np.arange(len(y))

        self._trees = []
        for _ in range(self.n_estimators):
            residual = y - pred
            tree = self._grow(Xb, residual, all_idx, depth=0)
            self._trees.append(tree)
            pred += self.learning_rate * _tree_predict(tree, Xb, all_idx, len(y))
        return self

    def predict(self, X):
        if self._edges is None:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Xb = self._bin(X)
        n = len(X)
        idx = np.arange(n)
        out = np.full(n, self._init)
        for tree in self._trees:
            out += self.learning_rate * _tree_predict(tree, Xb, idx, n)
        return out

    # -- internals -----------------------------------------------------------

    def _bin(self, X):
        Xb = np.empty(X.shape, dtype=np.int64)
        for f in range(X.shape[1]):
            Xb[:, f] = np.searchsorted(self._edges[:, f], X[:, f], side="right")
        return Xb

    def _grow(self, Xb, residual, idx, depth):
        value = float(residual[idx].mean()) if len(idx) else 0.0
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return {"value": value}

        split = _best_split(Xb[idx], residual[idx], self.min_samples_leaf, self.n_bins)
        if split is None:
            return {"value": value}

        feat, threshold = split
        go_left = Xb[idx, feat] <= threshold
        return {
            "feat": feat,
            "bin": threshold,
            "left": self._grow(Xb, residual, idx[go_left], depth + 1),
            "right": self._grow(Xb, residual, idx[~go_left], depth + 1),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _quantile_edges(X, n_bins):
    """Per-feature bin edges, shape (n_bins - 1, n_features)."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.quantile(X, qs, axis=0)


def _best_split(Xs, residual, min_leaf, n_bins):
    """
    Find the (feature, bin threshold) pair with the largest squared-error
    reduction. Samples with bin <= threshold go left. Returns None if no
    split improves the fit.
    """
    n, n_features = Xs.shape
    offsets = (np.arange(n_features) * n_bins)[None, :]
    flat = (Xs + offsets).ravel()                 # row-major: sample, then feature
    weights = np.repeat(residual, n_features)     # matches the flat ordering

    size = n_features * n_bins
    sums = np.bincount(flat, weights=weights, minlength=size).reshape(n_features, n_bins)
    counts = np.bincount(flat, minlength=size).reshape(n_features, n_bins).astype(float)

    total = residual.sum()
    left_sum = np.cumsum(sums, axis=1)[:, :-1]
    left_cnt = np.cumsum(counts, axis=1)[:, :-1]
    right_sum = total - left_sum
    right_cnt = n - left_cnt

    valid = (left_cnt >= min_leaf) & (right_cnt >= min_leaf)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = left_sum ** 2 / left_cnt + right_sum ** 2 / right_cnt - total ** 2 / n
    gain = np.where(valid, gain, -np.inf)

    best = np.unravel_index(np.argmax(gain), gain.shape)
    if not np.isfinite(gain[best]) or gain[best] <= 1e-12:
        return None
    return int(best[0]), int(best[1])


def _tree_predict(tree, Xb, idx, n):
    out = np.zeros(n)
    _fill(tree, Xb, idx, out)
    return out


def _fill(node, Xb, idx, out):
    if "value" in node:
        out[idx] = node["value"]
        return
    go_left = Xb[idx, node["feat"]] <= node["bin"]
    _fill(node["left"], Xb, idx[go_left], out)
    _fill(node["right"], Xb, idx[~go_left], out)