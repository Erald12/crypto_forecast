"""
Shared tree code for the NumPy ensemble models (Random Forest, Extra Trees).

Features are binned into quantile buckets. For each split, np.bincount gives
per-bin sums and counts for every candidate feature, and cumulative sums
score each threshold by squared-error reduction.

Options:
  * bootstrap:        each tree is trained on a random sample of rows with replacement.
  * feature_fraction: each split considers only a random subset of features.
  * random_split:     each candidate feature gets one random threshold, and the
                      best of those is used (Extra Trees).

Predictions are the average of the trees.
"""

import numpy as np


def quantile_edges(X, n_bins):
    """Per-feature bin edges, shape (n_bins - 1, n_features)."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.quantile(X, qs, axis=0)


def bin_matrix(X, edges):
    Xb = np.empty(X.shape, dtype=np.int64)
    for f in range(X.shape[1]):
        Xb[:, f] = np.searchsorted(edges[:, f], X[:, f], side="right")
    return Xb


def best_split(Xb, target, min_leaf, n_bins, n_features_try, random_split, rng):
    """
    Choose (feature, bin threshold) for one node. Samples with bin <= threshold
    go left. Returns None if no split improves the fit.
    """
    n, total_features = Xb.shape
    if n_features_try < total_features:
        cols = rng.choice(total_features, size=n_features_try, replace=False)
    else:
        cols = np.arange(total_features)

    Xs = Xb[:, cols]
    k = len(cols)
    offsets = (np.arange(k) * n_bins)[None, :]
    flat = (Xs + offsets).ravel()
    weights = np.repeat(target, k)
    size = k * n_bins
    sums = np.bincount(flat, weights=weights, minlength=size).reshape(k, n_bins)
    counts = np.bincount(flat, minlength=size).reshape(k, n_bins).astype(float)

    total = target.sum()
    left_sum = np.cumsum(sums, axis=1)[:, :-1]
    left_cnt = np.cumsum(counts, axis=1)[:, :-1]
    right_sum = total - left_sum
    right_cnt = n - left_cnt
    valid = (left_cnt >= min_leaf) & (right_cnt >= min_leaf)

    with np.errstate(divide="ignore", invalid="ignore"):
        gain = left_sum ** 2 / left_cnt + right_sum ** 2 / right_cnt - total ** 2 / n
    gain = np.where(valid, gain, -np.inf)

    rows = np.arange(k)
    if random_split:
        # One random valid threshold per feature.
        scores = np.where(valid, rng.random(gain.shape), -np.inf)
        thr = np.argmax(scores, axis=1)
    else:
        thr = np.argmax(gain, axis=1)

    best = gain[rows, thr]
    j = int(np.argmax(best))
    if not np.isfinite(best[j]) or best[j] <= 1e-12:
        return None
    return int(cols[j]), int(thr[j])


def grow_tree(Xb, target, idx, depth, params, rng):
    value = float(target[idx].mean()) if len(idx) else 0.0
    if depth >= params["max_depth"] or len(idx) < 2 * params["min_leaf"]:
        return {"value": value}

    split = best_split(
        Xb[idx], target[idx], params["min_leaf"], params["n_bins"],
        params["n_features_try"], params["random_split"], rng,
    )
    if split is None:
        return {"value": value}

    feat, thr = split
    go_left = Xb[idx, feat] <= thr
    return {
        "feat": feat,
        "bin": thr,
        "left": grow_tree(Xb, target, idx[go_left], depth + 1, params, rng),
        "right": grow_tree(Xb, target, idx[~go_left], depth + 1, params, rng),
    }


def tree_predict(tree, Xb, idx, n):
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


class TreeEnsemble:
    """Average of many regression trees. Subclasses set the defaults."""

    def __init__(self, random_state=42, n_estimators=40, max_depth=6,
                 min_samples_leaf=30, n_bins=32, bootstrap=True,
                 feature_fraction=1.0 / 3.0, random_split=False):
        self.random_state = random_state
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.n_bins = int(n_bins)
        self.bootstrap = bool(bootstrap)
        self.feature_fraction = float(feature_fraction)
        self.random_split = bool(random_split)
        self._edges = None
        self._trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D with one row per target value")
        if len(y) < 2 * self.min_samples_leaf:
            raise ValueError("not enough rows to fit the tree ensemble")

        rng = np.random.default_rng(self.random_state)
        self._edges = quantile_edges(X, self.n_bins)
        Xb = bin_matrix(X, self._edges)
        n, n_features = Xb.shape

        params = {
            "max_depth": self.max_depth,
            "min_leaf": self.min_samples_leaf,
            "n_bins": self.n_bins,
            "n_features_try": max(1, int(round(n_features * self.feature_fraction))),
            "random_split": self.random_split,
        }
        all_idx = np.arange(n)
        self._trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n) if self.bootstrap else all_idx
            self._trees.append(grow_tree(Xb, y, idx, 0, params, rng))
        return self

    def predict(self, X):
        if self._edges is None:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Xb = bin_matrix(X, self._edges)
        n = len(X)
        idx = np.arange(n)
        total = np.zeros(n)
        for tree in self._trees:
            total += tree_predict(tree, Xb, idx, n)
        return total / max(len(self._trees), 1)