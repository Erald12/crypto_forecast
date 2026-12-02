"""
Extra Trees regressor, implemented with NumPy only.

Each tree uses all rows (no bootstrap). At each split, every candidate feature
gets one random threshold, and the best of those is kept. This makes the trees
more random and less prone to overfitting noisy price data. The forecast is the
average of the trees.
"""

from app.forecasting.trees import TreeEnsemble

DEFAULTS = {
    "n_estimators": 60,
    "max_depth": 6,
    "min_samples_leaf": 30,
    "bootstrap": False,
    "feature_fraction": 1.0,
    "random_split": True,
}


class ExtraTreesModel(TreeEnsemble):
    def __init__(self, random_state=42, **overrides):
        params = dict(DEFAULTS)
        params.update(overrides)
        super().__init__(random_state=random_state, **params)