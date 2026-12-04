"""
Tests for app/data/fetcher.py using fake Binance responses (no network).

Run from the project folder:  python -m unittest discover -s tests
"""

import io
import os
import tempfile
import time
import unittest
import zipfile
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import requests

from app.data import fetcher

BAR = fetcher.BAR_MS


def ms(y, m, d, h=0):
    return int(datetime(y, m, d, h, tzinfo=timezone.utc).timestamp() * 1000)


NOW = datetime(2026, 12, 4, 5, 30, tzinfo=timezone.utc)   # the 04:00 bar is still forming
NOW_MS = int(NOW.timestamp() * 1000)
FIRST_BAR = ms(2026, 1, 1)
STAMPS = list(range(FIRST_BAR, NOW_MS, BAR))               # includes the forming bar
_rng = np.random.default_rng(7)
_CLOSE = 90000 * np.exp(np.cumsum(_rng.normal(0, 0.006, len(STAMPS))))
TRUTH = {ts: (c * 0.999, c * 1.002, c * 0.997, c, 100.0 + i)
         for i, (ts, c) in enumerate(zip(STAMPS, _CLOSE))}
LAST_CLOSED = max(ts for ts in STAMPS if ts + BAR <= NOW_MS)
# quote volume, trade count, taker buy base volume, taker buy quote volume
FLOW = {ts: (TRUTH[ts][3] * TRUTH[ts][4], 500.0 + i, 0.4 * TRUTH[ts][4], 0.4 * TRUTH[ts][3] * TRUTH[ts][4])
        for i, ts in enumerate(STAMPS)}


class Resp:
    def __init__(self, code=200, content=b"", js=None):
        self.status_code, self.content, self._js = code, content, js

    def json(self):
        return self._js


def month_zip(year, month):
    lines = []
    if month == 3:
        lines.append("open_time,open,high,low,close,volume")           # a file with a header row
    for ts in STAMPS:
        d = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
        if (d.year, d.month) == (year, month):
            o, h, lo, c, v = TRUTH[ts]
            q, n, tb, tbq = FLOW[ts]
            stamp = ts * 1000 if year == 2026 and month < 6 else ts   # microseconds, then milliseconds
            lines.append(f"{stamp},{o},{h},{lo},{c},{v},0,{q},{n},{tb},{tbq},0")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.csv", "\n".join(lines))
    return buf.getvalue()


class FakeSession:
    def __init__(self, unpublished=(), api_down=False, bad_symbol=False):
        self.zip_calls, self.api_calls = [], []
        self.unpublished, self.api_down, self.bad_symbol = set(unpublished), api_down, bad_symbol

    def get(self, url, params=None, timeout=None, **kw):
        if "data.binance.vision/data" in url:
            self.zip_calls.append(url)
            ym = url.rsplit("-4h-", 1)[1][:7]
            year, month = map(int, ym.split("-"))
            if (year, month) < (2026, 1) or ym in self.unpublished:
                return Resp(404)
            return Resp(200, month_zip(year, month))
        if self.api_down:
            raise requests.ConnectionError("offline")
        self.api_calls.append(params)
        if self.bad_symbol:
            return Resp(400, js={"code": -1121, "msg": "Invalid symbol."})
        page = [[ts, *map(str, TRUTH[ts][:4]), str(TRUTH[ts][4]), ts + BAR - 1, *map(str, FLOW[ts])]
                for ts in STAMPS if params["startTime"] <= ts <= params["endTime"]][:params["limit"]]
        return Resp(200, js=page)


class ParsingTests(unittest.TestCase):
    def test_symbols(self):
        self.assertEqual(fetcher.parse_symbols("btcusdt, ETH-USDT  solusdt;BTCUSDT"),
                         ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
        self.assertEqual(fetcher.parse_symbols("BTC/USDT"), ["BTCUSDT"])
        for bad in ("", "  ", "BTC", "$$$$$$", "A" * 30):
            with self.assertRaises(fetcher.InputError):
                fetcher.parse_symbols(bad)
        with self.assertRaises(fetcher.InputError):
            fetcher.parse_symbols("AAAAA BBBBB CCCCC", limit=2)

    def test_dates(self):
        self.assertEqual(fetcher.parse_date("2025-02"), date(2025, 2, 1))
        self.assertEqual(fetcher.parse_date("2024-02", end=True), date(2024, 2, 29))
        self.assertEqual(fetcher.parse_date("2025-12", end=True), date(2025, 12, 31))
        self.assertEqual(fetcher.parse_date("2025/3/9"), date(2025, 3, 9))
        self.assertIsNone(fetcher.parse_date("  "))
        for bad in ("2025", "2025-13", "2025-00", "2025-02-30", "march 2025", "25-01"):
            with self.assertRaises(fetcher.InputError):
                fetcher.parse_date(bad)

    def test_range(self):
        today = date(2026, 12, 4)
        self.assertEqual(fetcher.default_start(today), date(2024, 12, 1))
        self.assertEqual(fetcher.parse_range("", "", today), (date(2024, 12, 1), today))
        self.assertEqual(fetcher.parse_range("2020-01", "2099-01", today), (date(2020, 1, 1), today))
        self.assertEqual(fetcher.parse_range("1900-01", "2018-01", today)[0], fetcher.FIRST_MONTH)
        with self.assertRaises(fetcher.InputError):
            fetcher.parse_range("2025-06", "2025-01", today)


class LoadHistoryTests(unittest.TestCase):
    def setUp(self):
        self._old = fetcher.CACHE_DIR
        self._old_backoff = fetcher.BACKOFF_SECONDS
        fetcher.BACKOFF_SECONDS = (0, 0, 0)          # no waiting between retries in tests
        self._old_use_tv, self._old_tv_history = fetcher.USE_TRADINGVIEW, fetcher._tv_history
        fetcher.USE_TRADINGVIEW = False              # API path by default; no real TradingView calls
        self._tmp = tempfile.TemporaryDirectory()
        fetcher.set_cache_dir(self._tmp.name)

    def tearDown(self):
        fetcher.set_cache_dir(self._old)
        fetcher.BACKOFF_SECONDS = self._old_backoff
        fetcher.USE_TRADINGVIEW, fetcher._tv_history = self._old_use_tv, self._old_tv_history
        self._tmp.cleanup()

    def load(self, session, **kw):
        kw.setdefault("start", "2026-01")
        return fetcher.load_history("btcusdt", session=session, now=NOW, **kw)

    def assert_complete(self, df, first=FIRST_BAR, last=LAST_CLOSED):
        expected = [ts for ts in STAMPS if first <= ts <= last]
        got = [int(t.replace(tzinfo=timezone.utc).timestamp() * 1000) for t in df.index]
        self.assertEqual(got, expected)
        self.assertTrue(np.allclose(df["close"].to_numpy(), [TRUTH[ts][3] for ts in expected]))
        self.assertEqual(list(df.columns), ["open", "high", "low", "close", "volume",
                                            "quote_volume", "trades", "taker_buy_base",
                                            "taker_buy_quote"])
        self.assertTrue(np.allclose(df["taker_buy_base"].to_numpy(), [FLOW[ts][2] for ts in expected]))
        self.assertTrue(np.allclose(df["trades"].to_numpy(), [FLOW[ts][1] for ts in expected]))

    def test_monthly_plus_api_tail(self):
        s = FakeSession()
        df = self.load(s)
        self.assert_complete(df)                    # both timestamp units, header row, no forming bar
        self.assertEqual(df.attrs["data_source"], "binance-vision+api")
        self.assertEqual(len(s.api_calls), 1)
        self.assertEqual(s.api_calls[0]["startTime"], ms(2026, 12, 1))   # November came from the zips

    def test_unpublished_month_is_filled_by_api(self):
        s = FakeSession(unpublished={"2026-11"})
        df = self.load(s)
        self.assert_complete(df)
        self.assertEqual(s.api_calls[0]["startTime"], ms(2026, 11, 1))

    def test_default_start_skips_months_before_listing(self):
        s = FakeSession()
        df = self.load(s, start=None)               # 2024-12 .. 2025-12 do not exist
        self.assert_complete(df)

    def test_date_range_filters_exactly(self):
        s = FakeSession()
        df = self.load(s, start="2026-03-10", end="2026-05-20")
        self.assert_complete(df, first=ms(2026, 3, 10), last=ms(2026, 5, 20, 20))
        self.assertEqual(s.api_calls, [])           # the range is fully covered by monthly files
        self.assertEqual(df.attrs["data_source"], "binance-vision")

    def test_month_only_end_includes_whole_month(self):
        df = self.load(FakeSession(), start="2026-02", end="2026-04")
        self.assert_complete(df, first=ms(2026, 2, 1), last=ms(2026, 4, 30, 20))

    def test_cache_avoids_repeat_requests(self):
        self.load(FakeSession())
        s2 = FakeSession()
        df = self.load(s2)
        self.assert_complete(df)
        self.assertEqual(len(s2.zip_calls), 0)      # months cached, plus 2025 "missing" markers
        self.assertEqual(len(s2.api_calls), 0)      # tail still fresh

    def test_old_six_column_cache_is_downloaded_again(self):
        old_month = os.path.join(self._tmp.name, "BTCUSDT_4h_2026-02.csv")
        with open(old_month, "w", encoding="utf-8") as fh:
            fh.write(f"{ms(2026, 2, 1)},1,2,0.5,1.5,10\n")      # cache from before order flow
        s = FakeSession()
        df = self.load(s)
        self.assert_complete(df)                    # replaced by the full 10-field rows
        self.assertTrue(any("2026-02" in url for url in s.zip_calls))

    def test_stale_tail_used_when_offline(self):
        self.load(FakeSession())
        old = time.time() - 3 * 3600
        for name in os.listdir(self._tmp.name):
            if "tail" in name:
                os.utime(os.path.join(self._tmp.name, name), (old, old))
        df = self.load(FakeSession(api_down=True))
        self.assert_complete(df)
        self.assertEqual(df.attrs["data_source"], "stale-cache")

    def test_offline_without_cache_raises(self):
        with self.assertRaises(fetcher.DataUnavailableError):
            self.load(FakeSession(api_down=True))

    def test_unknown_ticker(self):
        with self.assertRaises(fetcher.InputError):
            self.load(FakeSession(bad_symbol=True), start="2026-12")

    def test_too_little_data(self):
        with self.assertRaises(fetcher.DataUnavailableError):
            self.load(FakeSession(), start="2026-12")

    def test_future_end_is_clamped(self):
        df = self.load(FakeSession(), end="2030-01")
        self.assert_complete(df)


class TradingViewTailTests(unittest.TestCase):
    """Candles after the monthly files come from tvdatafeed, the API is the fallback."""

    def setUp(self):
        self._old = fetcher.CACHE_DIR
        self._old_use_tv, self._old_tv_history = fetcher.USE_TRADINGVIEW, fetcher._tv_history
        self._tmp = tempfile.TemporaryDirectory()
        fetcher.set_cache_dir(self._tmp.name)
        fetcher.USE_TRADINGVIEW = True
        self.tv_calls = []

    def tearDown(self):
        fetcher.set_cache_dir(self._old)
        fetcher.USE_TRADINGVIEW, fetcher._tv_history = self._old_use_tv, self._old_tv_history
        self._tmp.cleanup()

    def fake_tv(self, hour_offset=0, close_scale=1.0, drop=()):
        """Like tvdatafeed: naive datetimes in local time, newest bar still forming."""
        def history(symbol, n_bars):
            self.tv_calls.append((symbol, n_bars))
            stamps = [ts for ts in STAMPS if ts not in drop][-n_bars:]
            data = {"symbol": ["BINANCE:" + symbol] * len(stamps),
                    "open": [TRUTH[t][0] for t in stamps], "high": [TRUTH[t][1] for t in stamps],
                    "low": [TRUTH[t][2] for t in stamps],
                    "close": [TRUTH[t][3] * close_scale for t in stamps],
                    "volume": [TRUTH[t][4] for t in stamps]}
            index = [datetime.fromtimestamp(t / 1000 + hour_offset * 3600) for t in stamps]
            return pd.DataFrame(data, index=pd.DatetimeIndex(index, name="datetime"))
        fetcher._tv_history = history

    def load(self, session, **kw):
        kw.setdefault("start", "2026-01")
        return fetcher.load_history("btcusdt", session=session, now=NOW, **kw)

    def assert_complete(self, df):
        expected = [ts for ts in STAMPS if FIRST_BAR <= ts <= LAST_CLOSED]
        got = [int(t.replace(tzinfo=timezone.utc).timestamp() * 1000) for t in df.index]
        self.assertEqual(got, expected)
        self.assertTrue(np.allclose(df["close"].to_numpy(), [TRUTH[ts][3] for ts in expected]))

    def test_tail_comes_from_tradingview(self):
        self.fake_tv()
        s = FakeSession()
        df = self.load(s)
        self.assert_complete(df)                     # no gap, no duplicate, forming bar dropped
        self.assertEqual(df.attrs["data_source"], "binance-vision+tradingview")
        self.assertEqual(s.api_calls, [])
        self.assertLessEqual(self.tv_calls[0][1], fetcher.TV_MAX_BARS)

    def test_tradingview_tail_has_neutral_order_flow(self):
        self.fake_tv()
        df = self.load(FakeSession())
        tail = df[df.index >= datetime(2026, 12, 1)]
        self.assertTrue(tail["taker_buy_base"].isna().all())     # TradingView has no order flow
        self.assertTrue(df[df.index < datetime(2026, 12, 1)]["taker_buy_base"].notna().all())

    def test_whole_hour_offset_is_corrected(self):
        self.fake_tv(hour_offset=3)
        df = self.load(FakeSession())
        self.assert_complete(df)
        self.assertEqual(df.attrs["data_source"], "binance-vision+tradingview")

    def test_not_installed_falls_back_to_api(self):
        def missing(symbol, n_bars):
            raise ImportError("No module named 'tvDatafeed'")
        fetcher._tv_history = missing
        s = FakeSession()
        df = self.load(s)
        self.assert_complete(df)
        self.assertEqual(df.attrs["data_source"], "binance-vision+api")
        self.assertEqual(len(s.api_calls), 1)

    def test_empty_answer_falls_back_to_api(self):
        fetcher._tv_history = lambda symbol, n_bars: None
        df = self.load(FakeSession())
        self.assertEqual(df.attrs["data_source"], "binance-vision+api")

    def test_prices_that_do_not_match_fall_back_to_api(self):
        self.fake_tv(close_scale=1.01)               # not the same candles as the monthly files
        s = FakeSession()
        df = self.load(s)
        self.assert_complete(df)                     # the API candles are used instead
        self.assertEqual(df.attrs["data_source"], "binance-vision+api")

    def test_gap_in_tradingview_falls_back_to_api(self):
        self.fake_tv(drop={ms(2026, 12, 2)})
        df = self.load(FakeSession())
        self.assert_complete(df)
        self.assertEqual(df.attrs["data_source"], "binance-vision+api")

    def test_no_monthly_anchor_skips_tradingview(self):
        self.fake_tv()
        # A range inside the current month has no monthly candles to line up with,
        # so the candles come from the API (and there are too few of them to use).
        with self.assertRaises(fetcher.DataUnavailableError):
            self.load(FakeSession(), start="2026-12")
        self.assertEqual(self.tv_calls, [])

    def test_cached_tail_keeps_its_source(self):
        self.fake_tv()
        self.load(FakeSession())
        self.tv_calls.clear()
        df = self.load(FakeSession())
        self.assert_complete(df)
        self.assertEqual(self.tv_calls, [])          # served from the fresh cache
        self.assertEqual(df.attrs["data_source"], "binance-vision+tradingview")


if __name__ == "__main__":
    unittest.main()
