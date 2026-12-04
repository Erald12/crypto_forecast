"""
Tests for the up/down probability code. Run:  python -m unittest discover -s tests
"""

import unittest

import numpy as np
import pandas as pd

from app.data.cleaner import clean_ohlcv
from app.forecasting import direction as direction_module
from app.forecasting.classifiers import (
    GradientBoostingClassifier,
    IsotonicCalibrator,
    LogisticRegressionModel,
    PlattCalibrator,
    RandomForestClassifier,
    auc,
    brier,
    crossfit_calibrate,
    log_loss,
    reliability_table,
    sigmoid,
)
from app.forecasting.direction import HORIZONS, DirectionForecaster
from app.forecasting.features import FEATURE_COLUMNS, build_features
from app.ui import odds
from tests.test_features import make_frame


def ar_frame(n=4400, seed=1, phi=0.2):
    """Returns with momentum (phi > 0), so the next bar's direction is partly predictable."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.006, n)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    close = 50000 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, n))
    volume = rng.uniform(500, 1500, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume},
                        index=pd.date_range("2024-01-01", periods=n, freq="4h"))


def toy_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (sigmoid(1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3]) > rng.random(n)).astype(float)
    return X, y


class ClassifierTests(unittest.TestCase):
    def test_models_learn_a_signal_and_return_probabilities(self):
        X, y = toy_data()
        Xtr, ytr, Xte, yte = X[:1000], y[:1000], X[1000:], y[1000:]
        for model in (LogisticRegressionModel(), GradientBoostingClassifier(),
                      RandomForestClassifier()):
            p = model.fit(Xtr, ytr).predict_proba(Xte)
            self.assertEqual(p.shape, (500,))
            self.assertTrue(((p > 0) & (p < 1)).all(), type(model).__name__)
            self.assertGreater(auc(p, yte), 0.70, type(model).__name__)

    def test_single_row_prediction(self):
        X, y = toy_data()
        model = LogisticRegressionModel().fit(X, y)
        self.assertEqual(model.predict_proba(X[0]).shape, (1,))

    def test_metrics(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc(np.array([0.1, 0.2, 0.8, 0.9]), y), 1.0)
        self.assertEqual(auc(np.array([0.5, 0.5, 0.5, 0.5]), y), 0.5)
        self.assertAlmostEqual(log_loss(np.full(4, 0.5), y), np.log(2), places=6)
        self.assertAlmostEqual(brier(np.full(4, 0.5), y), 0.25)

    def test_platt_fixes_overconfidence(self):
        rng = np.random.default_rng(1)
        true_p = rng.uniform(0.3, 0.7, 4000)
        y = (rng.random(4000) < true_p).astype(float)
        overconfident = sigmoid(3.0 * np.log(true_p / (1 - true_p)))
        fixed = PlattCalibrator().fit(overconfident, y).transform(overconfident)
        self.assertLess(log_loss(fixed, y), log_loss(overconfident, y))

    def test_isotonic_is_monotone(self):
        rng = np.random.default_rng(2)
        p = rng.uniform(0, 1, 2000)
        y = (rng.random(2000) < p).astype(float)
        cal = IsotonicCalibrator().fit(p, y)
        out = cal.transform(np.linspace(0, 1, 200))
        self.assertTrue((np.diff(out) >= -1e-12).all())

    def test_crossfit_never_fits_a_fold_on_itself(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0.3, 0.7, 600)
        y = (rng.random(600) < 0.5).astype(float)
        folds = np.repeat([0, 1, 2], 200)
        out = crossfit_calibrate(p, y, folds, "platt")
        self.assertEqual(out.shape, p.shape)
        self.assertTrue(((out >= 0.02) & (out <= 0.98)).all())

    def test_reliability_table_counts_every_bar(self):
        p = np.array([0.1, 0.42, 0.48, 0.52, 0.58, 0.9])
        y = np.array([0, 0, 1, 0, 1, 1])
        self.assertEqual(sum(r["n"] for r in reliability_table(p, y)), 6)


class DirectionTests(unittest.TestCase):
    def test_labels_use_only_the_future_close_and_dead_zone_is_training_only(self):
        df = clean_ohlcv(make_frame(n=600, seed=4))
        d = DirectionForecaster(deadzone_k=0.3)
        X, y, train_ok = d._dataset(df, build_features(df), h=6)
        self.assertEqual(X.shape[1], len(FEATURE_COLUMNS))
        self.assertEqual(len(X), len(y))
        # y marks up/down for every row; the dead zone only removes rows from training.
        self.assertTrue(set(np.unique(y)) <= {0.0, 1.0})
        self.assertLess(train_ok.sum(), len(train_ok))
        self.assertGreater(train_ok.sum(), 0.5 * len(train_ok))
        # The last h bars have no label, so they are not in the dataset.
        self.assertEqual(len(X), len(df) - 6 - 24)

    def test_walk_forward_embargo_keeps_labels_out_of_test_windows(self):
        seen = []

        class Recorder:
            def __init__(self, random_state=42):
                pass

            def fit(self, X, y):
                seen.append(len(X))
                self.p = float(np.mean(y))
                return self

            def predict_proba(self, X):
                return np.full(len(X), self.p)

        original = dict(direction_module.CLASSIFIER_BUILDERS)
        direction_module.CLASSIFIER_BUILDERS["recorder"] = Recorder
        try:
            d = DirectionForecaster(model_names=["recorder"])
            df = clean_ohlcv(make_frame(n=1500, seed=5))
            X, y, train_ok = d._dataset(df, build_features(df), h=42)
            edges = d._fold_edges(len(X))
            oof = d._walk_forward("recorder", X, y, train_ok, edges, 42)
        finally:
            direction_module.CLASSIFIER_BUILDERS.clear()
            direction_module.CLASSIFIER_BUILDERS.update(original)

        self.assertEqual(len(seen), len(edges) - 1)
        for rows, lo in zip(seen, edges[:-1]):
            self.assertLessEqual(rows, lo - 42)       # nothing from the last 42 bars before the window
        self.assertEqual(len(oof["raw"]), edges[-1] - edges[0])

    def test_random_walk_gets_no_clear_edge(self):
        for seed in (11, 12):
            df = clean_ohlcv(make_frame(n=3000, seed=seed, flow=False))
            out = DirectionForecaster(model_names=["logistic"]).analyze(df)
            for h in HORIZONS:
                r = out["horizons"][h]
                self.assertFalse(r["edge_clear"], (seed, h))
                self.assertLess(abs(r["p_up"] - 0.5), 0.15)
                # Accuracy noise grows as overlapping labels leave fewer independent bars.
                noise = 4.0 * np.sqrt(0.25 / r["n_eff"])
                self.assertLess(abs(r["accuracy"] - 0.5), max(noise, 0.05))

    def test_real_signal_is_found_at_one_bar(self):
        out = DirectionForecaster(model_names=["logistic"]).analyze(clean_ohlcv(ar_frame()))
        r = out["horizons"][1]
        self.assertTrue(r["edge_clear"])
        self.assertGreater(r["auc"], 0.54)
        self.assertGreater(r["ll_skill"], 0)
        self.assertIn("held in", r["verdict"])

    def test_result_fields(self):
        out = DirectionForecaster(model_names=["logistic"]).analyze(
            clean_ohlcv(make_frame(n=2000, seed=6)))
        self.assertEqual(set(out["horizons"]), set(HORIZONS))
        r = out["horizons"][6]
        for key in ("p_up", "p_up_raw", "model", "calibration", "accuracy", "baseline_accuracy",
                    "log_loss", "baseline_log_loss", "brier", "auc", "fold_accuracy",
                    "fold_auc", "reliability", "verdict", "edge_clear", "n_eff"):
            self.assertIn(key, r)
        self.assertTrue(0.02 <= r["p_up"] <= 0.98)
        self.assertEqual(len(r["fold_accuracy"]), r["n_folds"])
        self.assertIn(6, out["vol_ranges"])
        self.assertLess(out["vol_ranges"][6]["lower"], out["vol_ranges"][6]["upper"])

    def test_short_history_reports_errors_instead_of_raising(self):
        out = DirectionForecaster(model_names=["logistic"]).analyze(
            clean_ohlcv(make_frame(n=400, seed=7)))
        for h in HORIZONS:
            self.assertIn("error", out["horizons"][h])
        self.assertIsNone(odds.horizon_result(out, 1))

    def test_forecaster_attaches_direction(self):
        from app.forecasting.forecaster import Forecaster
        df = make_frame(n=1500, seed=8)
        df.attrs["data_source"] = "test"
        fc = Forecaster(model_names=["extra_trees"]).forecast(df, "TESTUSDT")
        self.assertEqual(len(fc), 42)
        self.assertIn(1, fc.attrs["direction"]["horizons"])
        off = Forecaster(model_names=["extra_trees"], direction=False).forecast(df, "TESTUSDT")
        self.assertIsNone(off.attrs["direction"])


class OddsTextTests(unittest.TestCase):
    def test_formatting(self):
        up = {"p_up": 0.544, "edge_clear": False}
        down = {"p_up": 0.43, "edge_clear": True}
        self.assertEqual(odds.fmt_odds(up), "Up 54%")
        self.assertEqual(odds.fmt_odds(down), "Down 57%")
        self.assertEqual(odds.fmt_odds_pair(up), "Up 54% / Down 46%")
        self.assertEqual(odds.fmt_odds(None), "--")
        self.assertEqual(odds.odds_direction(up), 0)       # not clear: no colour
        self.assertEqual(odds.odds_direction(down), -1)
        self.assertEqual(odds.odds_direction(None), 0)

    def test_check_lines_and_range_text(self):
        out = DirectionForecaster(model_names=["logistic"]).analyze(
            clean_ohlcv(make_frame(n=2000, seed=9)))
        lines = odds.check_lines(out["horizons"][1])
        self.assertTrue(any(line.startswith("Accuracy") for line in lines))
        self.assertTrue(any("Log loss" in line for line in lines))
        self.assertIn("next 7 days", odds.range_text(out))
        self.assertEqual(odds.range_text(None), "")


if __name__ == "__main__":
    unittest.main()
