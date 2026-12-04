"""
Tests for app/forecasting/features.py. Run:  python -m unittest discover -s tests
"""

import unittest

import numpy as np
import pandas as pd

from app.forecasting.features import FEATURE_COLUMNS, LAG_BARS, build_features


def make_frame(n=400, seed=3, flow=True):
    rng = np.random.default_rng(seed)
    close = 50000 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, n))
    volume = rng.uniform(500, 1500, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume},
                      index=pd.date_range("2026-01-01", periods=n, freq="4h"))
    if flow:
        df["quote_volume"] = volume * close
        df["trades"] = rng.integers(8000, 20000, n).astype(float)
        df["taker_buy_base"] = volume * rng.uniform(0.3, 0.7, n)
        df["taker_buy_quote"] = df["taker_buy_base"] * close
    return df


class FeatureTests(unittest.TestCase):
    def test_columns_and_no_gaps_after_warmup(self):
        f = build_features(make_frame())
        self.assertEqual(list(f.columns), FEATURE_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 12)
        self.assertTrue(np.isfinite(f.iloc[LAG_BARS:].to_numpy()).all())

    def test_only_up_flag_and_close_are_built_in(self):
        for name in FEATURE_COLUMNS:
            self.assertTrue(name.startswith(("up", "close")), name)
            self.assertFalse(name.startswith(("sma", "ema", "rsi", "mom", "atr")), name)

    def test_up_flag_is_close_minus_open_above_zero(self):
        df = make_frame()
        df.loc[df.index[50], "close"] = df.loc[df.index[50], "open"]       # flat bar
        f = build_features(df)
        expected = ((df["close"] - df["open"]) > 0).astype(float)
        self.assertTrue(set(f["up"].unique()) <= {0.0, 1.0})
        self.assertTrue(np.array_equal(f["up"].to_numpy(), expected.to_numpy()))
        self.assertEqual(f["up"].iloc[50], 0.0)                              # equal is not up

    def test_close_and_lags_are_the_raw_prices(self):
        df = make_frame()
        f = build_features(df)
        self.assertTrue(np.array_equal(f["close"].to_numpy(), df["close"].to_numpy()))
        for lag in range(1, LAG_BARS + 1):
            pd.testing.assert_series_equal(f[f"close_lag_{lag}"], df["close"].shift(lag),
                                           check_names=False)
            pd.testing.assert_series_equal(f[f"up_lag_{lag}"], f["up"].shift(lag),
                                           check_names=False)

    def test_no_look_ahead(self):
        df = make_frame()
        full = build_features(df)
        for t in (100, 250, 399):
            part = build_features(df.iloc[: t + 1])
            pd.testing.assert_series_equal(full.iloc[t], part.iloc[t], check_names=False)

    def test_needs_only_open_and_close(self):
        df = make_frame(flow=False)[["open", "close"]]
        f = build_features(df)
        self.assertTrue(np.isfinite(f.iloc[LAG_BARS:].to_numpy()).all())


class ForecastIntegrationTests(unittest.TestCase):
    def test_forecast_runs_with_order_flow(self):
        from app.forecasting.forecaster import Forecaster
        df = make_frame(n=700)
        df.attrs["data_source"] = "test"
        out = Forecaster(model_names=["extra_trees"]).forecast(df, "TESTUSDT")
        self.assertEqual(len(out), 42)
        self.assertTrue(np.isfinite(out["predicted_close"].to_numpy()).all())

    def test_forecast_runs_without_order_flow(self):
        from app.forecasting.forecaster import Forecaster
        df = make_frame(n=700, flow=False)
        df.attrs["data_source"] = "test"
        out = Forecaster(model_names=["extra_trees"]).forecast(df, "TESTUSDT")
        self.assertEqual(len(out), 42)


if __name__ == "__main__":
    unittest.main()
