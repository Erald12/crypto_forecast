"""
Tests for the Claude feature advisor: the feature catalog, the settings file, the
API client (HTTP is mocked, no real call is made) and the forecaster's training loop
with a scripted advisor.
Run:  python -m unittest discover -s tests
"""

import datetime
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import requests

from app import config
from app.ai import claude_client
from app.ai.settings import ClaudeSettings
from app.forecasting import feature_catalog as catalog
from app.forecasting.features import FEATURE_COLUMNS, build_features, feature_columns
from app.forecasting.forecaster import Forecaster
from app.forecasting.feature_catalog import MAX_WARMUP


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
    DAY = datetime.date(2026, 12, 1)

    def test_round_trip_and_masking(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            self.assertFalse(s.has_key)
            self.assertFalse(s.active)
            s.set_key("sk-ant-api03-abcdefghijklmnop1234")
            s.set_enabled(True)
            s.save_search("BTCUSDT", [{"kind": "ret_sum", "window": 12, "why": "momentum"}],
                          today=self.DAY)
            again = ClaudeSettings(folder)
            self.assertTrue(again.active)
            self.assertEqual(again.specs_for("BTCUSDT")[0]["name"], "ai_ret_sum_12")
            self.assertEqual(again.specs_for("ETHUSDT"), [])
            self.assertNotIn("abcdefghijklmnop", again.masked_key())
            self.assertTrue(again.masked_key().endswith("1234"))

    def test_search_is_repeated_only_after_the_set_number_of_days(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            self.assertTrue(s.needs_search("BTCUSDT", today=self.DAY))
            s.save_search("BTCUSDT", [], today=self.DAY)
            self.assertFalse(s.needs_search("BTCUSDT", today=self.DAY))
            later = self.DAY + datetime.timedelta(days=config.CLAUDE_RESEARCH_DAYS)
            self.assertTrue(s.needs_search("BTCUSDT", today=later))
            self.assertTrue(s.needs_search("ETHUSDT", today=self.DAY))

    def test_forget_features_clears_every_coin(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            s.save_search("BTCUSDT", [{"kind": "ret_sum", "window": 12}], today=self.DAY)
            s.forget_features()
            self.assertEqual(s.specs_for("BTCUSDT"), [])
            self.assertTrue(ClaudeSettings(folder).needs_search("BTCUSDT", today=self.DAY))

    def test_removing_key_switches_off(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            s.set_key("sk-ant-x" * 4)
            s.set_enabled(True)
            s.remove_key()
            self.assertFalse(s.enabled)
            self.assertFalse(s.active)
            with open(os.path.join(folder, "claude.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["api_key"], "")

    def test_enable_needs_a_key_and_bad_or_old_files_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            s = ClaudeSettings(folder)
            s.set_enabled(True)
            self.assertFalse(s.enabled)
            with open(os.path.join(folder, "claude.json"), "w") as fh:
                fh.write("not json")
            self.assertFalse(ClaudeSettings(folder).has_key)
            with open(os.path.join(folder, "claude.json"), "w") as fh:     # earlier file format
                json.dump({"api_key": "sk-ant-old", "enabled": True,
                           "specs": [{"kind": "ret_sum", "window": 12}]}, fh)
            old = ClaudeSettings(folder)
            self.assertTrue(old.active)
            self.assertEqual(old.specs_for("BTCUSDT"), [])


def fake_response(status=200, body=None):
    resp = mock.Mock()
    resp.status_code = status
    resp.json.return_value = body if body is not None else {}
    return resp


def reply_text(text):
    return fake_response(200, {"content": [{"type": "text", "text": text}]})


class ClientTests(unittest.TestCase):
    def test_parses_fenced_json_and_filters_invalid(self):
        text = ('Here you go:\n```json\n{"add": [{"kind": "ret_sum", "window": 12, '
                '"why": "momentum"}, {"kind": "evil", "window": 3}], "stop": false, '
                '"reason": "try returns"}\n```')
        with mock.patch.object(requests, "post", return_value=reply_text(text)) as post:
            reply = claude_client.propose_features("sk-ant-test", {"asset": "BTCUSDT"})
        self.assertEqual([s["name"] for s in reply["add"]], ["ai_ret_sum_12"])
        self.assertFalse(reply["stop"])
        self.assertEqual(reply["reason"], "try returns")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.anthropic.com/v1/messages")
        self.assertEqual(kwargs["headers"]["x-api-key"], "sk-ant-test")
        self.assertIn("anthropic-version", kwargs["headers"])
        self.assertNotIn("sk-ant-test", json.dumps(kwargs["json"]))

    def test_stop_with_nothing_to_add_is_a_valid_reply(self):
        with mock.patch.object(requests, "post",
                               return_value=reply_text('{"add": [], "stop": true, "reason": "enough"}')):
            reply = claude_client.propose_features("k", {})
        self.assertEqual(reply["add"], [])
        self.assertTrue(reply["stop"])

    def test_nothing_usable_counts_as_stop(self):
        text = '{"add": [{"kind": "evil", "window": 3}], "stop": false}'
        with mock.patch.object(requests, "post", return_value=reply_text(text)):
            self.assertTrue(claude_client.propose_features("k", {})["stop"])

    def test_readable_errors(self):
        cases = [(401, "rejected the API key"), (429, "Too many requests"),
                 (500, "temporarily unavailable"), (404, "model not found")]
        for status, expected in cases:
            with mock.patch.object(requests, "post", return_value=fake_response(status, {})):
                with self.assertRaises(claude_client.ClaudeError) as ctx:
                    claude_client.propose_features("k", {})
            self.assertIn(expected, str(ctx.exception))

    def test_network_failure_and_unreadable_reply(self):
        with mock.patch.object(requests, "post", side_effect=requests.ConnectionError("x")):
            with self.assertRaises(claude_client.ClaudeError):
                claude_client.propose_features("k", {})
        for bad in ("no json here", '{"add": "oops"'):
            with mock.patch.object(requests, "post", return_value=reply_text(bad)):
                with self.assertRaises(claude_client.ClaudeError):
                    claude_client.propose_features("k", {})

    def test_advisor_object_calls_the_client(self):
        with mock.patch.object(requests, "post",
                               return_value=reply_text('{"add": [], "stop": true}')) as post:
            reply = claude_client.ClaudeAdvisor("sk-ant-test")({"asset": "BTCUSDT"})
        self.assertTrue(reply["stop"])
        self.assertEqual(post.call_args[1]["headers"]["x-api-key"], "sk-ant-test")

    def test_context_holds_names_and_scores_only(self):
        rounds = [{"round": 0, "features": [], "added": [], "best_skill": 0.01,
                   "skill_by_model": {"random_forest": 0.01}, "outcome": "baseline"}]
        ctx = claude_client.build_context("BTCUSDT", rounds, 2, [{"name": "ai_ret_sum_12"}])
        self.assertEqual(ctx["built_in_features"], FEATURE_COLUMNS)
        self.assertEqual(ctx["current_extra_features"], ["ai_ret_sum_12"])
        self.assertEqual(ctx["rounds_left"], 2)
        self.assertEqual(set(ctx), {"asset", "bar_size", "built_in_features",
                                    "current_extra_features", "max_extra_features",
                                    "rounds_so_far", "rounds_left"})


class ScriptedAdvisor:
    """Stands in for Claude: returns the next scripted reply, or the last one again."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.contexts = []

    def __call__(self, context):
        self.contexts.append(context)
        return self.replies[min(len(self.contexts), len(self.replies)) - 1]


def add(*pairs, stop=False):
    return {"add": [{"kind": k, "window": w, "why": "x"} for k, w in pairs], "stop": stop,
            "reason": "scripted"}


class ForecasterWithAdvisorTests(unittest.TestCase):
    def _history(self, n=800):
        df = make_frame(n)
        df.attrs["data_source"] = "test"
        return df

    def _forecaster(self, **kwargs):
        return Forecaster(direction=False, model_names=["random_forest"], **kwargs)

    def test_all_feature_sets_share_the_same_rows(self):
        fc = self._forecaster()
        df = self._history()
        specs = catalog.normalize_specs(ALL_KINDS, limit=len(ALL_KINDS))
        X0, y0 = fc._training_matrix(df, None, MAX_WARMUP)
        X1, y1 = fc._training_matrix(df, specs, MAX_WARMUP)
        self.assertEqual(len(X0), len(X1))
        np.testing.assert_array_equal(y0, y1)
        self.assertTrue(np.isfinite(X1).all())

    def test_accepted_features_are_used_and_claude_sees_earlier_rounds(self):
        advisor = ScriptedAdvisor(add(("ret_sum", 12), ("range_pos", 24)),
                                  add(("ret_vol", 24)), add(stop=True))
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", -10.0):      # accept everything
            out = self._forecaster().forecast(self._history(), "TESTUSDT", advisor=advisor)
        report = out.attrs["ai_features"]
        self.assertTrue(report["kept"])
        self.assertTrue(report["searched"])
        self.assertEqual([s["name"] for s in report["specs"]],
                         ["ai_ret_sum_12", "ai_range_pos_24", "ai_ret_vol_24"])
        self.assertEqual(len(advisor.contexts), 3)
        self.assertEqual(advisor.contexts[0]["rounds_so_far"][0]["outcome"], "baseline")
        self.assertEqual(len(advisor.contexts[1]["rounds_so_far"]), 2)
        self.assertEqual(advisor.contexts[1]["current_extra_features"],
                         ["ai_ret_sum_12", "ai_range_pos_24"])
        self.assertEqual(len(out), 42)
        self.assertTrue(np.isfinite(out["predicted_close"]).all())

    def test_rejected_features_are_rolled_back_and_not_proposed_again(self):
        advisor = ScriptedAdvisor(add(("ret_sum", 12)))        # asks for the same feature every time
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", 10.0):       # reject everything
            out = self._forecaster().forecast(self._history(), "TESTUSDT", advisor=advisor)
        report = out.attrs["ai_features"]
        self.assertFalse(report["kept"])
        self.assertEqual(report["specs"], [])
        self.assertEqual([r["outcome"] for r in report["rounds"]], ["baseline", "rejected"])
        self.assertEqual(len(advisor.contexts), 2)            # the repeat found nothing new, so it ended

    def test_claude_can_stop_straight_away(self):
        advisor = ScriptedAdvisor(add(stop=True))
        out = self._forecaster().forecast(self._history(), "TESTUSDT", advisor=advisor)
        report = out.attrs["ai_features"]
        self.assertEqual(len(advisor.contexts), 1)
        self.assertEqual(report["specs"], [])
        self.assertTrue(report["searched"])
        self.assertEqual(report["stop_reason"], "scripted")

    def test_rounds_are_capped(self):
        counter = iter(range(2, 60))
        def endless(_context):
            return add(("ret_sum", next(counter)))
        calls = []
        def advisor(context):
            calls.append(context)
            return endless(context)
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", 10.0):
            self._forecaster(max_rounds=2).forecast(self._history(), "TESTUSDT", advisor=advisor)
        self.assertEqual(len(calls), 2)

    def test_feature_limit_is_respected(self):
        windows = [("ret_sum", w) for w in range(2, 12)]
        advisor = ScriptedAdvisor(add(*windows))
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", -10.0):
            out = self._forecaster().forecast(self._history(), "TESTUSDT", advisor=advisor)
        self.assertEqual(len(out.attrs["ai_features"]["specs"]), catalog.MAX_EXTRA)

    def test_a_failing_advisor_does_not_block_the_forecast(self):
        def broken(_context):
            raise RuntimeError("no internet")
        out = self._forecaster().forecast(self._history(), "TESTUSDT", advisor=broken)
        report = out.attrs["ai_features"]
        self.assertEqual(report["error"], "no internet")
        self.assertFalse(report["searched"])                   # so it is tried again next time
        self.assertEqual(len(out), 42)

    def test_saved_features_are_checked_without_calling_claude(self):
        out = self._forecaster().forecast(self._history(), "TESTUSDT",
                                          extra_specs=[{"kind": "ret_sum", "window": 12}])
        report = out.attrs["ai_features"]
        self.assertEqual(len(report["specs"]), 1)
        self.assertFalse(report["searched"])
        self.assertIn(report["kept"], (True, False))
        self.assertEqual(report["rounds"], [])

    def test_saved_features_are_the_starting_point_for_a_new_search(self):
        advisor = ScriptedAdvisor(add(stop=True))
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", -10.0):
            out = self._forecaster().forecast(self._history(), "TESTUSDT", advisor=advisor,
                                              extra_specs=[{"kind": "ret_sum", "window": 12}])
        self.assertEqual([r["outcome"] for r in out.attrs["ai_features"]["rounds"]],
                         ["baseline", "accepted (saved)"])
        self.assertEqual(advisor.contexts[0]["current_extra_features"], ["ai_ret_sum_12"])

    def test_no_advisor_and_no_features_means_no_report(self):
        out = self._forecaster().forecast(self._history(), "TESTUSDT")
        self.assertIsNone(out.attrs["ai_features"])

    def test_short_history_skips_the_search(self):
        advisor = ScriptedAdvisor(add(("ret_sum", 12)))
        out = self._forecaster().forecast(self._history(250), "TESTUSDT", advisor=advisor)
        self.assertEqual(advisor.contexts, [])
        self.assertIn("Not enough history", out.attrs["ai_features"]["note"])
        self.assertEqual(len(out), 42)

    def test_direction_runs_with_kept_features(self):
        advisor = ScriptedAdvisor(add(("ret_sum", 12)), add(stop=True))
        fc = Forecaster(direction=True, model_names=["random_forest"])
        with mock.patch("app.forecasting.forecaster.AI_MIN_GAIN", -10.0):      # force keep
            out = fc.forecast(self._history(1400), "TESTUSDT", advisor=advisor)
        self.assertTrue(out.attrs["ai_features"]["kept"])
        self.assertIsNotNone(out.attrs["direction"])


if __name__ == "__main__":
    unittest.main()
