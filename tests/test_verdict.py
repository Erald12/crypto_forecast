"""
Tests for the one-line verdict and the dashboard summary. No Kivy needed.
Run:  python -m unittest discover -s tests
"""

import unittest

from app.ui import odds


def result(p_up, clear):
    return {"p_up": p_up, "edge_clear": clear}


def direction(h1=None, h6=None, h42=None):
    horizons = {1: h1, 6: h6, 42: h42}
    return {"horizons": {h: r for h, r in horizons.items() if r is not None}}


class VerdictTests(unittest.TestCase):
    def test_clear_up_on_seven_days(self):
        v = odds.verdict(direction(h42=result(0.58, True)))
        self.assertEqual(v["tone"], 1)
        self.assertTrue(v["clear"])
        self.assertEqual(v["horizon"], 42)
        self.assertEqual(v["headline"], "Leaning up this week")
        self.assertAlmostEqual(v["p_up"], 0.58)

    def test_clear_down(self):
        v = odds.verdict(direction(h42=result(0.41, True)))
        self.assertEqual(v["tone"], -1)
        self.assertEqual(v["headline"], "Leaning down this week")

    def test_longest_clear_horizon_wins(self):
        v = odds.verdict(direction(h1=result(0.60, True), h6=result(0.40, True),
                                   h42=result(0.52, False)))
        self.assertEqual(v["horizon"], 6)
        self.assertEqual(v["tone"], -1)
        self.assertIn("next day", v["headline"])

    def test_no_clear_edge_is_too_close_to_call(self):
        v = odds.verdict(direction(h1=result(0.52, False), h6=result(0.49, False),
                                   h42=result(0.55, False)))
        self.assertEqual(v["tone"], 0)
        self.assertFalse(v["clear"])
        self.assertEqual(v["horizon"], 42)
        self.assertEqual(v["headline"], "Too close to call this week")

    def test_a_big_percentage_without_a_clear_edge_is_not_a_call(self):
        v = odds.verdict(direction(h42=result(0.70, False)))
        self.assertEqual(v["tone"], 0)

    def test_failed_horizon_is_skipped(self):
        d = {"horizons": {42: {"error": "not enough data"}, 6: result(0.57, True)}}
        v = odds.verdict(d)
        self.assertEqual(v["horizon"], 6)
        self.assertEqual(v["tone"], 1)

    def test_missing_odds(self):
        for d in (None, {}, {"horizons": {}}):
            v = odds.verdict(d)
            self.assertEqual(v["tone"], 0)
            self.assertIsNone(v["p_up"])
            self.assertIsNone(v["horizon"])


class SummaryTests(unittest.TestCase):
    def test_counts_each_kind(self):
        up = odds.verdict(direction(h42=result(0.6, True)))
        down = odds.verdict(direction(h42=result(0.4, True)))
        flat = odds.verdict(direction(h42=result(0.5, False)))
        self.assertEqual(odds.summary_text([up, up, flat]), "2 leaning up \u00b7 1 too close to call")
        self.assertEqual(odds.summary_text([down]), "1 leaning down")
        self.assertEqual(odds.summary_text([up, down, flat]),
                         "1 leaning up \u00b7 1 leaning down \u00b7 1 too close to call")

    def test_empty_and_missing_odds_give_no_text(self):
        self.assertEqual(odds.summary_text([]), "")
        self.assertEqual(odds.summary_text([odds.verdict(None)]), "")


if __name__ == "__main__":
    unittest.main()
