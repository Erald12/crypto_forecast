"""
Random Forest regressor, implemented with NumPy only.

Each tree is trained on a bootstrap sample of the rows, and each split considers
a random third of the features. The forecast is the average of the trees.
"""

from app.forecasting.trees import TreeEnsemble

DEFAULTS = {
    "n_estimators": 40,
    "max_depth": 6,
    "min_samples_leaf": 30,
    "bootstrap": True,
    "feature_fraction": 1.0 / 3.0,
    "random_split": False,
}


class RandomForestModel(TreeEnsemble):
    def __init__(self, random_state=42, **overrides):
        params = dict(DEFAULTS)
        params.update(overrides)
        super().__init__(random_state=random_state, **params)