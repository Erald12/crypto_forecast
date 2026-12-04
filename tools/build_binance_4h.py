#!/usr/bin/env python3
"""
Build a clean 4h OHLCV dataset for a Binance spot pair.

Step 1  Download the monthly kline zips from data.binance.vision, from --start
        up to and including --last-monthly (default 2026-10). Only the open
        time and OHLCV are kept.
Step 2  Top up everything after the last monthly candle (November 2026 to
        now) from TradingView with tvdatafeed: BINANCE:<COIN>USDT, 4h.
        tvdatafeed returns naive timestamps that may be in the local time of
        the machine, so they are lined up with the monthly candles (matching
        closing prices over the overlap) and converted to UTC. The candle that
        is still forming is dropped, so the last row is a finished 4h bar.
        If tvdatafeed is missing or fails, the script falls back to Binance's
        public API (--source api forces that).
Step 3  Merge, sort, remove duplicates, report gaps, and write one CSV.

Output columns: datetime (UTC), open, high, low, close, volume.
The file loads directly with pandas:  pd.read_csv(path, index_col=0, parse_dates=True)

Setup (once):
    pip install requests pandas
    pip install --upgrade --no-cache-dir git+https://github.com/rongardF/tvdatafeed.git

Usage:
    python build_binance_4h.py                    # BTC, 2017-08 .. 2026-10 + TradingView top-up
    python build_binance_4h.py --coin ETH
    python build_binance_4h.py --source api       # top up from the Binance API instead
    python build_binance_4h.py --no-api           # monthly files only

Optional TradingView login (the anonymous mode works but can be limited):
    set TV_USERNAME and TV_PASSWORD in the environment.
"""

import argparse
import csv
import io
import sys
import time
import zipfile
from datetime import datetime, timezone

import requests

VISION_URL = ("https://data.binance.vision/data/spot/monthly/klines/"
              "{sym}/4h/{sym}-4h-{ym}.zip")
# data-api.binance.vision serves public market data and is not geo-blocked the
# way api.binance.com is for some countries. The second host is a fallback.
API_HOSTS = ("https://data-api.binance.vision", "https://api.binance.com")
BAR_MS = 4 * 3600 * 1000
PAGE_LIMIT = 1000
RETRIES = 3
TIMEOUT = 30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_ym(text):
    year, month = text.split("-")
    return int(year), int(month)


def month_range(start, end):
    """Yield (year, month) from start to end inclusive."""
    y, m = start
    while (y, m) <= end:
        yield y, m
        m += 1
        if m > 12:
            y, m = y + 1, 1


def to_ms(raw):
    """
    Binance spot files switched from milliseconds to microseconds in 2025, so
    the unit is decided by the number of digits.
    """
    raw = raw.strip()
    n = int(raw)
    if len(raw) >= 16:        # microseconds
        return n // 1000
    if len(raw) == 13:        # milliseconds
        return n
    return n * 1000           # seconds


def parse_rows(text_stream):
    """Return [(open_time_ms, open, high, low, close, volume)] from one CSV."""
    rows = []
    for row in csv.reader(text_stream):
        if len(row) < 6:
            continue
        try:
            ts = to_ms(row[0])
        except ValueError:
            continue          # header line
        rows.append((ts, float(row[1]), float(row[2]), float(row[3]),
                     float(row[4]), float(row[5])))
    return rows


def _get(session, url, **kwargs):
    """GET with retries on network errors and 5xx/429. Returns the response."""
    last = None
    for attempt in range(RETRIES):
        try:
            resp = session.get(url, timeout=TIMEOUT, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            return resp
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last


# ---------------------------------------------------------------------------
# Step 1: monthly zips
# ---------------------------------------------------------------------------

def download_month(session, symbol, year, month):
    """Return the rows of one month, or None if Binance has no such file."""
    ym = f"{year}-{month:02d}"
    resp = _get(session, VISION_URL.format(sym=symbol, ym=ym))
    if resp.status_code == 404:
        return None
    if resp.status_code != 200:
        raise RuntimeError(f"{symbol} {ym}: HTTP {resp.status_code}")
    rows = []
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                with zf.open(name) as fh:
                    rows += parse_rows(io.TextIOWrapper(fh, encoding="utf-8"))
    return rows


# ---------------------------------------------------------------------------
# Step 2: API top-up
# ---------------------------------------------------------------------------

def fetch_recent(session, symbol, start_ms, now_ms):
    """Closed 4h candles with open time >= start_ms."""
    last_error = None
    for host in API_HOSTS:
        rows, cursor = [], start_ms
        try:
            while True:
                resp = _get(session, f"{host}/api/v3/klines", params={
                    "symbol": symbol, "interval": "4h",
                    "startTime": cursor, "limit": PAGE_LIMIT})
                if resp.status_code != 200:
                    raise RuntimeError(f"{host}: HTTP {resp.status_code}")
                page = resp.json()
                for k in page:
                    open_ms, close_ms = int(k[0]), int(k[6])
                    if close_ms >= now_ms:      # still forming
                        continue
                    rows.append((open_ms, float(k[1]), float(k[2]),
                                 float(k[3]), float(k[4]), float(k[5])))
                if len(page) < PAGE_LIMIT:
                    return rows
                cursor = int(page[-1][0]) + BAR_MS
        except Exception as exc:                # try the next host
            last_error = exc
            print(f"  ! {exc}")
    raise RuntimeError(f"Could not fetch recent candles: {last_error}")


def fetch_tradingview(symbol, anchor_rows, start_ms, now_ms):
    """
    Closed 4h candles with open time >= start_ms, from BINANCE:<symbol> on
    TradingView through tvdatafeed.

    anchor_rows are candles already known (the monthly files). The request
    reaches back over them, and the whole-hour shift that makes the
    tvdatafeed timestamps match them on closing price is applied.
    """
    import os
    from tvDatafeed import Interval, TvDatafeed      # imported here so --source api needs no tvdatafeed

    first_wanted = start_ms - 60 * BAR_MS             # 60 bars of overlap for the alignment
    n_bars = min(5000, int((now_ms - first_wanted) // BAR_MS) + 4)
    user, pwd = os.environ.get("TV_USERNAME"), os.environ.get("TV_PASSWORD")
    tv = TvDatafeed(user, pwd) if user and pwd else TvDatafeed()
    df = tv.get_hist(symbol=symbol, exchange="BINANCE",
                     interval=Interval.in_4_hour, n_bars=n_bars)
    if df is None or len(df) == 0:
        raise RuntimeError("tvdatafeed returned no data")

    raw = []
    for stamp, r in df.iterrows():
        # The naive timestamp is read as UTC here and corrected below.
        naive_ms = int(stamp.to_pydatetime().replace(tzinfo=timezone.utc).timestamp() * 1000)
        raw.append((naive_ms, float(r["open"]), float(r["high"]), float(r["low"]),
                    float(r["close"]), float(r["volume"])))

    known_close = {r[0]: r[4] for r in anchor_rows}
    shift_ms = 0
    if known_close:
        best_hours, best_hits = 0, 0
        for hours in range(-14, 15):
            hits = 0
            for ts, _o, _h, _l, close, _v in raw:
                ref = known_close.get(ts + hours * 3600 * 1000)
                if ref and abs(close - ref) / ref < 1e-6:
                    hits += 1
            if hits > best_hits:
                best_hours, best_hits = hours, hits
        if best_hits < 10:
            raise RuntimeError(
                f"could not line TradingView up with the monthly data ({best_hits} matching candles)")
        shift_ms = best_hours * 3600 * 1000
        print(f"  TradingView timestamps shifted by {best_hours:+d}h to UTC "
              f"({best_hits} overlapping candles matched)")
    else:
        print("  ! no monthly data to align against; assuming TradingView timestamps are UTC")

    rows = []
    for ts, o, h, l, c, v in raw:
        ts += shift_ms
        if ts < start_ms or ts + BAR_MS > now_ms:     # before the gap, or still forming
            continue
        rows.append((ts, o, h, l, c, v))
    return rows


# ---------------------------------------------------------------------------
# Step 3: merge and write
# ---------------------------------------------------------------------------

def merge(*row_lists):
    """Combine row lists. On a duplicate open time, the earlier list wins."""
    by_ts = {}
    for rows in row_lists:
        for r in rows:
            by_ts.setdefault(r[0], r)
    return [by_ts[ts] for ts in sorted(by_ts)]


def count_gaps(rows):
    if len(rows) < 2:
        return 0
    expected = (rows[-1][0] - rows[0][0]) // BAR_MS + 1
    return expected - len(rows)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["datetime", "open", "high", "low", "close", "volume"])
        for ts, o, h, l, c, v in rows:
            stamp = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
            writer.writerow([stamp.strftime("%Y-%m-%d %H:%M:%S"), o, h, l, c, v])


def main(argv=None, session=None, now_ms=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coin", default="BTC", help="base asset, e.g. BTC (pair is <COIN>USDT)")
    ap.add_argument("--start", default="2017-08",
                    help="first month to request (BTCUSDT starts 2017-08)")
    ap.add_argument("--last-monthly", default="2026-10",
                    help="last month taken from the monthly zips")
    ap.add_argument("--out", default=None, help="output CSV path")
    ap.add_argument("--source", choices=("tradingview", "api"), default="tradingview",
                    help="where the candles after --last-monthly come from")
    ap.add_argument("--no-api", action="store_true",
                    help="skip the top-up entirely (monthly files only)")
    args = ap.parse_args(argv)

    symbol = f"{args.coin.strip().upper()}USDT"
    out_path = args.out or f"{symbol}_4h.csv"
    session = session or requests.Session()
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)

    monthly = []
    for year, month in month_range(parse_ym(args.start), parse_ym(args.last_monthly)):
        rows = download_month(session, symbol, year, month)
        if rows is None:
            print(f"{year}-{month:02d}: not available, skipped")
            continue
        monthly += rows
        print(f"{year}-{month:02d}: {len(rows)} rows")

    recent = []
    if not args.no_api:
        if monthly:
            start_ms = max(r[0] for r in monthly) + BAR_MS
        else:
            y, m = parse_ym(args.last_monthly)
            start_ms = int(datetime(y, m, 1, tzinfo=timezone.utc).timestamp() * 1000)
        source = args.source
        if source == "tradingview":
            try:
                recent = fetch_tradingview(symbol, monthly, start_ms, now_ms)
            except Exception as exc:
                print(f"  ! TradingView top-up failed ({type(exc).__name__}: {exc}); "
                      "falling back to the Binance API")
                source = "api"
        if source == "api":
            recent = fetch_recent(session, symbol, start_ms, now_ms)
        print(f"Top-up ({source}): {len(recent)} closed candles")

    rows = merge(monthly, recent)
    if not rows:
        print("No data collected.")
        return 1
    write_csv(out_path, rows)

    first = datetime.fromtimestamp(rows[0][0] / 1000, tz=timezone.utc)
    last = datetime.fromtimestamp(rows[-1][0] / 1000, tz=timezone.utc)
    print(f"\n{out_path}: {len(rows):,} rows, {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} UTC")
    gaps = count_gaps(rows)
    print(f"Missing 4h bars inside that range: {gaps}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
