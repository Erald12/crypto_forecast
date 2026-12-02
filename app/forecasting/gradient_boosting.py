"""
Gradient boosting regressor wrapper.

Uses scikit-learn's HistGradientBoostingRegressor: histogram-based, multi-core
free, and pure compiled code that avoids heavy C++ dependencies. Early stopping
is disabled because its internal validation split is random, which would leak
future information into a time-series model.
"""

DEFAULT_PARAMS = {
    "max_iter": 200,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


class GradientBoostingModel:
    def __init__(self, random_state=42, **overrides):
        # Imported here so a missing or unbuilt scikit-learn fails per asset,
        # not at app startup.
        from sklearn.ensemble import HistGradientBoostingRegressor

        params = dict(DEFAULT_PARAMS)
        params.update(overrides)
        params["random_state"] = random_state
        self._model = HistGradientBoostingRegressor(**params)

    def fit(self, X, y):
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)