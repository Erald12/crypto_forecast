"""
Tests for the Claude feature assistant: the feature catalog, the settings file, the
API client (HTTP is mocked, no real call is made) and the forecaster with extras.
Run:  python -m unittest discover -s tests
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import requests

from app.ai import claude_client
from app.ai.settings import ClaudeSettings
from app.forecasting import feature_catalog as catalog
from app.forecasting.features import FEATURE_COLUMNS, build_features, feature_columns
from app.forecasting.forecaster import Forecaster


def make_frame(n=500, seed=5):
    rng = np.random.default_rng(seed)
    close = 50000 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, n))
    volume = rng.uniform(500, 1500, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume},
                      index=pd.date_range("2026-01-01", periods=n, freq="4h"))
    df["quote_volume"] = volume * close
    df["trades"] = rng.integers(8000, 20000, n).astype(float)
    df["taker_buy_base"] = volume * rng.uniform(0.3, 0.7, n)
    df["taker_buy_quote"] = df["taker_buy_base"] * close
    return df


ALL_KINDS = [{"kind": k, "window": max(catalog.CATALOG[k][1], 12), "why": "x"}
             for k in catalog.CATALOG]


class CatalogTests(unittest.TestCase):
    def test_rejects_unknown_kind_bad_window_and_junk(self):
        raw = [
            {"kind": "os.system", "window": 5},
            {"kind": "ret_sum", "window": 1},            # below the minimum
            {"kind": "ret_sum", "window": 500},          # above the maximum
            {"kind": "ret_sum", "window": "abc"},
            "ret_sum", None, 7,
            {"kind": "ret_sum", "window": 12, "why": "ok"},
            {"kind": "ret_sum", "window": 12, "why": "duplicate"},
        ]
        specs = catalog.normalize_specs(raw)
        self.assertEqual([s["name"] for s in specs], ["ai_ret_sum_12"])

    def test_limit_and_none(self):
        raw = [{"kind": "ret_sum", "window": w} for w in range(2, 40)]
        self.assertEqual(len(catalog.normalize_specs(raw)), catalog.MAX_EXTRA)
        self.assertEqual(catalog.normalize_specs(None), [])

    def test_default_features_unchanged(self):
        df = make_frame()
        self.assertEqual(list(build_features(df).columns), FEATURE_COLUMNS)

    def test_extra_columns_follow_builtin_and_are_finite_after_warmup(self):
        specs = catalog.normalize_specs(ALL_KINDS, limit=len(ALL_KINDS))
        f = build_features(make_frame(), specs)
        self.assertEqual(list(f.columns), feature_columns(specs))
        self.assertEqual(list(f.columns[:len(FEATURE_COLUMNS)]), FEATURE_COLUMNS)
        self.assertTrue(np.isfinite(f.iloc[130:].to_numpy()).all())

    def test_no_look_ahead(self):
        df = make_frame()
        specs = catalog.normalize_specs(ALL_KINDS, limit=len(ALL_KINDS))
        full = build_features(df, specs)
        for t in (200, 300, 420):
            part = build_features(df.iloc[: t + 1], specs)
            np.testing.assert_allclose(part.iloc[-1].to_numpy(dtype=float),
                                       full.iloc[t].to_numpy(dtype=float), rtol=1e-9, atol=1e-12)

    def test_works_on_the_short_rollout_window(self):
        specs = catalog.normalize_specs(ALL_KINDS, limit=len(ALL_KINDS))
        window = make_frame(500).iloc[-240:]
        last = build_features(window, specs).iloc[-1]
        self.assertTrue(np.isfinite(last.to_numpy(dtype=float)).all())

    def test_missing_order_flow_is_neutral(self):
        df = make_frame()[["open", "high", "low", "close", "volume"]]
        specs = catalog.normalize_specs([{"kind": "taker_flow_mean", "window": 6}])
        f = build_features(df, specs)
        self.assertTrue((f["ai_taker_flow_mean_6"].iloc[20:] == 0.0).all())


class SettingsTests(unittest.TestCase):
    def test_round_trip_and_masking(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            self.assertFalse(s.has_key)
            self.assertIsNone(s.active_specs())
            s.set_key("sk-ant-api03-abcdefghijklmnop1234")
            s.set_specs([{"kind": "ret_sum", "window": 12, "why": "momentum"}])
            s.set_enabled(True)
            again = ClaudeSettings(folder)
            self.assertTrue(again.enabled)
            self.assertEqual(again.active_specs()[0]["name"], "ai_ret_sum_12")
            self.assertNotIn("abcdefghijklmnop", again.masked_key())
            self.assertTrue(again.masked_key().endswith("1234"))

    def test_removing_key_switches_off(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            s.set_key("sk-ant-x" * 4)
            s.set_specs([{"kind": "ret_sum", "window": 12}])
            s.set_enabled(True)
            s.remove_key()
            self.assertFalse(s.enabled)
            self.assertIsNone(s.active_specs())
            with open(os.path.join(folder, "claude.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["api_key"], "")

    def test_enable_needs_a_key_and_bad_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            s.set_enabled(True)
            self.assertFalse(s.enabled)
            with open(os.path.join(folder, "claude.json"), "w") as fh:
                fh.write("not json")
            self.assertFalse(ClaudeSettings(folder).has_key)


def fake_response(status=200, body=None):
    resp = mock.Mock()
    resp.status_code = status
    resp.json.return_value = body if body is not None else {}
    return resp


def reply_text(text):
    return fake_response(200, {"content": [{"type": "text", "text": text}]})


class ClientTests(unittest.TestCase):
    def test_parses_fenced_json_and_filters_invalid(self):
        text = ('Here you go:\n```json\n{"features": [{"kind": "ret_sum", "window": 12, '
                '"why": "momentum"}, {"kind": "evil", "window": 3}]}\n```')
        with mock.patch.object(requests, "post", return_value=reply_text(text)) as post:
            specs = claude_client.suggest_features("sk-ant-test", {"asset": "BTCUSDT"})
        self.assertEqual([s["name"] for s in specs], ["ai_ret_sum_12"])
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.anthropic.com/v1/messages")
        self.assertEqual(kwargs["headers"]["x-api-key"], "sk-ant-test")
        self.assertIn("anthropic-version", kwargs["headers"])
        self.assertNotIn("sk-ant-test", json.dumps(kwargs["json"]))

    def test_readable_errors(self):
        cases = [(401, "rejected the API key"), (429, "Too many requests"),
                 (500, "temporarily unavailable"), (404, "model not found")]
        for status, expected in cases:
            with mock.patch.object(requests, "post", return_value=fake_response(status, {})):
                with self.assertRaises(claude_client.ClaudeError) as ctx:
                    claude_client.suggest_features("k", {})
            self.assertIn(expected, str(ctx.exception))

    def test_network_failure_and_unusable_reply(self):
        with mock.patch.object(requests, "post", side_effect=requests.ConnectionError("x")):
            with self.assertRaises(claude_client.ClaudeError):
                claude_client.suggest_features("k", {})
        for bad in ("no json here", '{"features": []}', '{"features": "oops"}'):
            with mock.patch.object(requests, "post", return_value=reply_text(bad)):
                with self.assertRaises(claude_client.ClaudeError):
                    claude_client.suggest_features("k", {})

    def test_context_has_no_prices(self):
        ctx = claude_client.build_context("BTCUSDT")
        self.assertEqual(ctx["current_features"], FEATURE_COLUMNS)
        self.assertNotIn("close", json.dumps(ctx).replace("close_loc", ""))


class ForecasterWithExtrasTests(unittest.TestCase):
    def _history(self):
        df = make_frame(600)
        df.attrs["data_source"] = "test"
        return df

    def test_report_and_rollout_with_extras(self):
        fc = Forecaster(direction=False, model_names=["random_forest"])
        out = fc.forecast(self._history(), "TESTUSDT",
                          extra_specs=[{"kind": "ret_sum", "window": 12},
                                       {"kind": "range_pos", "window": 24}])
        report = out.attrs["ai_features"]
        self.assertEqual(len(report["specs"]), 2)
        self.assertIn(report["kept"], (True, False))
        self.assertEqual(len(out), 42)
        self.assertTrue(np.isfinite(out["predicted_close"]).all())

    def test_no_extras_means_no_report(self):
        fc = Forecaster(direction=False, model_names=["random_forest"])
        out = fc.forecast(self._history(), "TESTUSDT")
        self.assertIsNone(out.attrs["ai_features"])

    def test_extras_dropped_when_they_do_not_help(self):
        fc = Forecaster(direction=False, model_names=["random_forest"])
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", 10.0):
            out = fc.forecast(self._history(), "TESTUSDT",
                              extra_specs=[{"kind": "ret_sum", "window": 12}])
        self.assertFalse(out.attrs["ai_features"]["kept"])

    def test_direction_runs_with_kept_extras(self):
        fc = Forecaster(direction=True, model_names=["random_forest"])
        df = make_frame(1400)
        df.attrs["data_source"] = "test"
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", -10.0):   # force keep
            out = fc.forecast(df, "TESTUSDT", extra_specs=[{"kind": "ret_sum", "window": 12}])
        self.assertTrue(out.attrs["ai_features"]["kept"])
        self.assertIsNotNone(out.attrs["direction"])


if __name__ == "__main__":
    unittest.main()
