"""
Tests for app/forecasting/features.py. Run:  python -m unittest discover -s tests
"""

import unittest

import numpy as np
import pandas as pd

from app.forecasting.features import FEATURE_COLUMNS, build_features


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
        self.assertTrue(np.isfinite(f.iloc[40:].to_numpy()).all())

    def test_no_lagging_indicators(self):
        for name in FEATURE_COLUMNS:
            self.assertFalse(name.startswith(("sma", "ema", "rsi", "mom", "atr")), name)

    def test_no_look_ahead(self):
        df = make_frame()
        full = build_features(df)
        for t in (100, 250, 399):
            part = build_features(df.iloc[: t + 1])
            pd.testing.assert_series_equal(full.iloc[t], part.iloc[t], check_names=False)

    def test_taker_ratio_is_the_buy_share(self):
        df = make_frame()
        f = build_features(df)
        expected = (df["taker_buy_base"] / df["volume"]).clip(0, 1)
        self.assertTrue(np.allclose(f["taker_ratio"], expected))

    def test_candle_shape(self):
        df = make_frame()
        f = build_features(df)
        self.assertTrue(f["close_loc"].between(-0.5, 0.5).all())
        self.assertTrue(f["upper_wick"].between(0, 1).all())
        self.assertTrue(f["lower_wick"].between(0, 1).all())

    def test_missing_flow_columns_are_neutral(self):
        f = build_features(make_frame(flow=False)).iloc[40:]
        self.assertTrue(np.isfinite(f.to_numpy()).all())
        self.assertTrue((f["taker_ratio"] == 0.5).all())
        self.assertTrue((f["flow_net_6"] == 0.0).all())
        self.assertTrue((f["trades_z_24"] == 0.0).all())
        self.assertTrue((f["vwap_gap"] == 0.0).all())

    def test_nan_flow_on_recent_bars_is_neutral(self):
        df = make_frame()
        df.loc[df.index[-5:], ["quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]] = np.nan
        f = build_features(df)
        last = f.iloc[-1]
        self.assertTrue(np.isfinite(last.to_numpy()).all())
        self.assertEqual(last["taker_ratio"], 0.5)

    def test_flat_volume_does_not_break_z_scores(self):
        df = make_frame()
        df.loc[df.index[-30:], "volume"] = 1000.0
        df.loc[df.index[-30:], "trades"] = 9000.0
        last = build_features(df).iloc[-1]
        self.assertTrue(np.isfinite(last.to_numpy()).all())
        self.assertEqual(last["volume_z_24"], 0.0)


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
