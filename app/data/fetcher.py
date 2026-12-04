"""
Market data loader: Binance spot 4h klines.

Source (same layout as https://data.binance.vision/data/spot/monthly/klines/):
  1. Monthly zips  <SYMBOL>-4h-<YYYY-MM>.zip for every complete month in the
     requested range. Completed months never change, so each one is cached on
     disk for good.
  2. Everything after the last monthly candle (the current month, and a month
     Binance has not published yet) is read from TradingView's BINANCE:<SYMBOL>
     4h chart with tvdatafeed. TradingView timestamps are lined up with the
     monthly candles first (matching closing prices over the overlap), so the
     two series join with no gap and no shift. If tvdatafeed is not installed,
     fails, or does not line up, the same candles come from Binance's public
     market-data API instead. The recent part is cached for a few minutes, and
     the last cached copy is reused if the network is down.

The open time, OHLCV and the order-flow columns (quote volume, trade count,
taker buy base and quote volume) are kept. Candles that have not closed yet are
dropped, so the newest row is always a finished 4h bar.

TradingView carries OHLCV only, so candles taken from it have NaN order flow
(the features treat that as neutral). Order flow matters most on the newest
bars, so the tail comes from the Binance API unless USE_TRADINGVIEW is True.

Public API:
  load_history(symbol, start=None, end=None)   -> clean OHLCV DataFrame
  parse_symbols(text, limit=None)              -> ["BTCUSDT", ...]
  parse_range(start, end)                      -> (date, date)
  default_start()                              -> date
  set_cache_dir(path)

`df.attrs["data_source"]` is "binance-vision", "binance-vision+tradingview",
"binance-vision+api" or "stale-cache".
"""

import csv
import io
import logging
import os
import re
import time
import zipfile
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from app.data.cleaner import clean_ohlcv

logger = logging.getLogger(__name__)

BAR_MS = 4 * 3600 * 1000
DAY_MS = 24 * 3600 * 1000
ROW_FIELDS = 10                      # ts, open, high, low, close, volume + 4 order-flow fields
NAN = float("nan")
MIN_BARS = 200                       # 4h bars needed before a series is usable
DEFAULT_HISTORY_MONTHS = 24
FIRST_MONTH = date(2017, 7, 1)       # Binance spot has no earlier data

VISION_URL = ("https://data.binance.vision/data/spot/monthly/klines/"
              "{sym}/4h/{sym}-4h-{ym}.zip")
# data-api.binance.vision serves public market data and is not blocked in the
# regions where api.binance.com is. The second host is a fallback.
API_HOSTS = ("https://data-api.binance.vision", "https://api.binance.com")
PAGE_LIMIT = 1000

# TradingView (tvdatafeed) can supply the candles after the monthly files, but it
# has no order-flow data, so those bars would carry neutral flow features. Leave
# this False to take the recent candles, with order flow, from the Binance API.
USE_TRADINGVIEW = False
TV_OVERLAP_BARS = 60                 # bars read back over the monthly data to align timestamps
TV_MAX_BARS = 5000                   # most bars TradingView returns in one request
TV_MIN_MATCHES = 10                  # overlapping candles that must agree on close price

TAIL_TTL_SECONDS = 30 * 60           # reuse the recent-candle cache this long
NEGATIVE_CACHE_AFTER_DAYS = 62       # a missing month this old will stay missing
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (1, 3, 6)
REQUEST_TIMEOUT_SECONDS = 20

CACHE_DIR = os.environ.get(
    "CRYPTO_FORECAST_CACHE",
    os.path.join(os.path.expanduser("~"), "market_cache"),
)


class InputError(ValueError):
    """The ticker or date text is not usable. The message is meant for the user."""


class DataUnavailableError(RuntimeError):
    """No usable 4h series could be built for the request."""


def set_cache_dir(path):
    """Choose where downloaded data is kept (main.py passes the app's private folder)."""
    global CACHE_DIR
    CACHE_DIR = path


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def normalize_symbol(text):
    """' btc-usdt ' -> 'BTCUSDT'. Raises InputError if it cannot be a Binance symbol."""
    symbol = re.sub(r"[^A-Za-z0-9]", "", str(text or "")).upper()
    if not re.fullmatch(r"[A-Z0-9]{5,20}", symbol):
        raise InputError(f"'{text}' is not a valid ticker. Example: BTCUSDT")
    return symbol


def parse_symbols(text, limit=None):
    """Split 'BTCUSDT, ethusdt SOLUSDT' into unique normalised symbols."""
    parts = [p for p in re.split(r"[,\s;]+", str(text or "")) if p]
    if not parts:
        raise InputError("Enter at least one ticker, e.g. BTCUSDT")
    symbols = []
    for part in parts:
        symbol = normalize_symbol(part)
        if symbol not in symbols:
            symbols.append(symbol)
    if limit is not None and len(symbols) > limit:
        raise InputError(f"Enter at most {limit} tickers")
    return symbols


def parse_date(text, end=False):
    """
    'YYYY-MM' or 'YYYY-MM-DD' -> date. Blank -> None. A bare month means its
    first day for a start and its last day for an end.
    """
    value = str(text or "").strip()
    if not value:
        return None
    match = re.fullmatch(r"(\d{4})[-/.](\d{1,2})(?:[-/.](\d{1,2}))?", value)
    if not match:
        raise InputError(f"'{value}' is not a date. Use YYYY-MM or YYYY-MM-DD")
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        raise InputError(f"'{value}' has no such month")
    try:
        if match.group(3):
            return date(year, month, int(match.group(3)))
        if not end:
            return date(year, month, 1)
        following = date(year + (month == 12), month % 12 + 1, 1)
        return following - timedelta(days=1)
    except ValueError:
        raise InputError(f"'{value}' is not a real date") from None


def default_start(today=None):
    """First day of the month DEFAULT_HISTORY_MONTHS months back."""
    today = today or _utc_now().date()
    index = today.year * 12 + (today.month - 1) - DEFAULT_HISTORY_MONTHS
    return date(index // 12, index % 12 + 1, 1)


def parse_range(start=None, end=None, today=None):
    """Validate the date fields. Returns (start_date, end_date), both inclusive."""
    today = today or _utc_now().date()
    first = parse_date(start)
    last = parse_date(end, end=True)
    first = first or default_start(today)
    last = last or today
    first = max(first, FIRST_MONTH)
    last = min(last, today)
    if first > last:
        raise InputError("'From' must be on or before 'To', and not in the future")
    return first, last


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_history(symbol, start=None, end=None, use_cache=True, session=None, now=None):
    """
    Return a clean 4h OHLCV DataFrame (UTC-naive DatetimeIndex) for `symbol`
    between `start` and `end` (inclusive, 'YYYY-MM' or 'YYYY-MM-DD'). A blank
    `start` means the last DEFAULT_HISTORY_MONTHS months; a blank `end` means
    up to the latest closed bar.
    """
    symbol = normalize_symbol(symbol)
    now = now or _utc_now()
    today = now.date()
    first_day, last_day = parse_range(start, end, today)
    session = session or requests.Session()

    start_ms = _day_ms(first_day)
    end_ms = _day_ms(last_day) + DAY_MS          # exclusive
    now_ms = int(now.timestamp() * 1000)

    # 1) Monthly files for every complete month in the range.
    monthly = []
    for year, month in _months(first_day, last_day):
        if (year, month) >= (today.year, today.month):
            break                                # no monthly file for the current month
        rows = _month_rows(session, symbol, year, month, today, use_cache)
        if rows:
            monthly += rows

    # 2) Anything after the last monthly candle comes from the API.
    gap_start = (max(r[0] for r in monthly) + BAR_MS) if monthly else start_ms
    source = "binance-vision"
    tail = []
    if gap_start + BAR_MS <= min(end_ms, now_ms):
        tail, tail_source = _tail_rows(session, symbol, gap_start, end_ms, now_ms,
                                       use_cache, anchor_rows=monthly)
        if tail_source == "stale-cache":
            source = "stale-cache"
        else:
            source = f"binance-vision+{tail_source}" if monthly else tail_source

    rows = [r for r in _merge(monthly, tail) if start_ms <= r[0] < end_ms]
    if len(rows) < MIN_BARS:
        raise DataUnavailableError(
            f"{symbol}: only {len(rows)} 4h bars between {first_day} and {last_day} "
            f"(need {MIN_BARS}). Choose an earlier 'From' date, or check the ticker."
        )

    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume",
                                     "quote_volume", "trades", "taker_buy_base",
                                     "taker_buy_quote"])
    df.index = pd.to_datetime(df.pop("ts"), unit="ms")
    df = clean_ohlcv(df)
    df.attrs = {"symbol": symbol, "data_source": source,
                "range_start": first_day.isoformat(), "range_end": last_day.isoformat()}
    return df


# ---------------------------------------------------------------------------
# Monthly zips
# ---------------------------------------------------------------------------

def _month_rows(session, symbol, year, month, today, use_cache):
    """Rows of one complete month, or None when Binance has no file for it."""
    ym = f"{year}-{month:02d}"
    data_path = _cache_path(symbol, ym, "csv")
    none_path = _cache_path(symbol, ym, "none")

    if use_cache:
        rows = _read_rows(data_path)
        if rows:
            return rows
        if os.path.exists(none_path):
            return None

    resp = _get(session, VISION_URL.format(sym=symbol, ym=ym))
    if resp.status_code == 404:
        if (today - date(year, month, 1)).days > NEGATIVE_CACHE_AFTER_DAYS:
            _touch(none_path)                    # long before listing; do not ask again
        return None
    if resp.status_code != 200:
        raise DataUnavailableError(f"{symbol} {ym}: Binance answered HTTP {resp.status_code}")

    try:
        rows = []
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".csv"):
                    with zf.open(name) as fh:
                        rows += _parse_rows(io.TextIOWrapper(fh, encoding="utf-8"))
    except zipfile.BadZipFile:
        raise DataUnavailableError(f"{symbol} {ym}: the downloaded file is corrupted") from None

    if rows:
        _write_rows(data_path, rows)
    return rows


def _to_ms(raw):
    """Binance moved spot files from milliseconds to microseconds in 2025."""
    raw = raw.strip()
    number = int(raw)
    if len(raw) >= 16:
        return number // 1000
    if len(raw) == 13:
        return number
    return number * 1000


def _flow_fields(row):
    """Quote volume, trade count, taker buy base and quote volume (kline columns 7 to 10)."""
    out = []
    for i in range(7, 11):
        try:
            out.append(float(row[i]))
        except (IndexError, ValueError):
            out.append(NAN)
    return tuple(out)


def _parse_rows(stream):
    rows = []
    for row in csv.reader(stream):
        if len(row) < 6:
            continue
        try:
            ts = _to_ms(row[0])
        except ValueError:
            continue                             # header line
        rows.append((ts, float(row[1]), float(row[2]), float(row[3]),
                     float(row[4]), float(row[5])) + _flow_fields(row))
    return rows


# ---------------------------------------------------------------------------
# Recent candles: TradingView (tvdatafeed), with the Binance API as fallback
# ---------------------------------------------------------------------------

def _tail_rows(session, symbol, from_ms, until_ms, now_ms, use_cache, anchor_rows=None):
    """
    Returns (rows, source) with source "tradingview", "api" or "stale-cache".
    `anchor_rows` are the monthly candles, used to line TradingView up.
    Falls back to the last cached copy if offline.
    """
    path = _cache_path(symbol, "tail", "csv")
    cached = _read_rows(path) if use_cache else None
    covers = bool(cached) and cached[0][0] <= from_ms

    if covers and time.time() - os.path.getmtime(path) < TAIL_TTL_SECONDS:
        return [r for r in cached if r[0] >= from_ms], _read_tail_source(symbol)

    try:
        rows, source = _fetch_tail(session, symbol, anchor_rows, from_ms, until_ms, now_ms)
    except InputError:
        raise
    except Exception as exc:
        if covers:
            logger.warning("Using stale recent candles for %s (%s)", symbol, exc)
            return [r for r in cached if r[0] >= from_ms], "stale-cache"
        raise DataUnavailableError(
            f"{symbol}: could not fetch recent candles ({exc}). "
            "Check the network connection and try again."
        ) from exc

    if rows and until_ms >= now_ms:              # only cache a request that reaches 'now'
        _write_rows(path, rows)
        _write_tail_source(symbol, source)
    return rows, source


def _fetch_tail(session, symbol, anchor_rows, from_ms, until_ms, now_ms):
    """TradingView first; any problem there drops back to the Binance API."""
    if USE_TRADINGVIEW:
        try:
            rows = _fetch_tradingview(symbol, anchor_rows, from_ms, until_ms, now_ms)
            return rows, "tradingview"
        except Exception as exc:
            logger.info("TradingView candles for %s unavailable (%s: %s); using the Binance API",
                        symbol, type(exc).__name__, exc)
    rows = _fetch_klines(session, symbol, from_ms, min(until_ms, now_ms), now_ms)
    return rows, "api"


def _tv_history(symbol, n_bars):
    """The last `n_bars` 4h candles of BINANCE:<symbol> from TradingView (a DataFrame)."""
    from tvDatafeed import Interval, TvDatafeed    # imported here: the app runs without it
    tv = TvDatafeed()                              # anonymous, no login
    return tv.get_hist(symbol=symbol, exchange="BINANCE",
                       interval=Interval.in_4_hour, n_bars=n_bars)


def _fetch_tradingview(symbol, anchor_rows, from_ms, until_ms, now_ms):
    """
    Closed 4h candles with from_ms <= open time < until_ms, in UTC milliseconds,
    joined seamlessly onto the monthly data. Raises if TradingView returns
    nothing, does not line up with the monthly candles, or leaves a gap.
    """
    if not anchor_rows:
        raise RuntimeError("no monthly candles to line TradingView up with")

    first_wanted = from_ms - TV_OVERLAP_BARS * BAR_MS
    n_bars = min(TV_MAX_BARS, int((now_ms - first_wanted) // BAR_MS) + 4)
    df = _tv_history(symbol, n_bars)
    if df is None or len(df) == 0:
        raise RuntimeError("tvdatafeed returned no data")

    # tvdatafeed gives naive datetimes in the local time of this device. Reading
    # them back as local time restores UTC (daylight saving included); the
    # overlap check below then removes any whole-hour offset that is left.
    raw = []
    for stamp, r in df.iterrows():
        raw.append((int(stamp.to_pydatetime().timestamp() * 1000),
                    float(r["open"]), float(r["high"]), float(r["low"]),
                    float(r["close"]), float(r["volume"])))
    shift_ms = _tv_shift_ms(raw, anchor_rows)

    rows = []
    for ts, o, h, lo, c, v in raw:
        ts += shift_ms
        if from_ms <= ts < until_ms and ts + BAR_MS <= now_ms:   # in range, and already closed
            rows.append((ts, o, h, lo, c, v, NAN, NAN, NAN, NAN))   # TradingView has no order flow
    rows.sort()

    if not rows or rows[0][0] != from_ms:
        raise RuntimeError("TradingView data does not start where the monthly data ends")
    expected = (rows[-1][0] - rows[0][0]) // BAR_MS + 1
    if expected != len(rows):
        raise RuntimeError(f"TradingView data has {expected - len(rows)} missing bar(s)")
    return rows


def _tv_shift_ms(raw, anchor_rows):
    """
    Whole-hour offset (in ms) that makes TradingView candles match the monthly
    candles on closing price. Raises when too few candles match.
    """
    known_close = {r[0]: r[4] for r in anchor_rows}
    best_hours, best_hits = 0, 0
    for hours in range(-14, 15):
        offset = hours * 3600 * 1000
        hits = 0
        for ts, _o, _h, _l, close, _v in raw:
            ref = known_close.get(ts + offset)
            if ref and abs(close - ref) / ref < 1e-6:
                hits += 1
        if hits > best_hits:
            best_hours, best_hits = hours, hits
    if best_hits < TV_MIN_MATCHES:
        raise RuntimeError(
            f"TradingView does not line up with the monthly data ({best_hits} matching candles)")
    return best_hours * 3600 * 1000


def _fetch_klines(session, symbol, from_ms, until_ms, now_ms):
    """Closed 4h candles with from_ms <= open time < until_ms."""
    last_error = None
    for host in API_HOSTS:
        rows, cursor = [], from_ms
        try:
            while cursor < until_ms:
                resp = _get(session, f"{host}/api/v3/klines", params={
                    "symbol": symbol, "interval": "4h", "startTime": cursor,
                    "endTime": until_ms - 1, "limit": PAGE_LIMIT})
                if resp.status_code == 400:
                    raise InputError(f"{symbol} was not found on Binance spot")
                if resp.status_code != 200:
                    raise RuntimeError(f"{host} answered HTTP {resp.status_code}")
                page = resp.json()
                for k in page:
                    open_ms, close_ms = int(k[0]), int(k[6])
                    if close_ms < now_ms:        # skip the candle that is still forming
                        rows.append((open_ms, float(k[1]), float(k[2]),
                                     float(k[3]), float(k[4]), float(k[5])) + _flow_fields(k))
                if len(page) < PAGE_LIMIT:
                    return rows
                cursor = int(page[-1][0]) + BAR_MS
            return rows
        except InputError:
            raise
        except Exception as exc:
            last_error = exc
            logger.info("Klines from %s failed: %s", host, exc)
    raise RuntimeError(last_error)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _merge(*row_lists):
    """Combine row lists by open time. On a duplicate, the earlier list wins."""
    by_ts = {}
    for rows in row_lists:
        for r in rows:
            by_ts.setdefault(r[0], r)
    return [by_ts[ts] for ts in sorted(by_ts)]


def _months(first_day, last_day):
    year, month = first_day.year, first_day.month
    while (year, month) <= (last_day.year, last_day.month):
        yield year, month
        month += 1
        if month > 12:
            year, month = year + 1, 1


def _utc_now():
    return datetime.now(timezone.utc)


def _day_ms(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)


def _get(session, url, **kwargs):
    """GET with retries on network errors, HTTP 429 and 5xx. Returns the response."""
    last = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            return resp
        except requests.RequestException as exc:
            last = exc
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)])
    raise last


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

def _cache_path(symbol, tag, ext):
    return os.path.join(CACHE_DIR, f"{symbol}_4h_{tag}.{ext}")


def _read_tail_source(symbol):
    """Which source wrote the cached recent candles ("tradingview" or "api")."""
    try:
        with open(_cache_path(symbol, "tail", "src"), "r", encoding="utf-8") as fh:
            value = fh.read().strip()
        return value if value in ("tradingview", "api") else "api"
    except OSError:
        return "api"


def _write_tail_source(symbol, source):
    path = _cache_path(symbol, "tail", "src")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(source)
    except OSError as exc:
        logger.warning("Could not write cache marker %s: %s", path, exc)


def _touch(path):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8"):
            pass
    except OSError as exc:
        logger.warning("Could not write cache marker %s: %s", path, exc)


def _write_rows(path, rows):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows(rows)
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("Could not write cache %s: %s", path, exc)


def _read_rows(path):
    try:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8", newline="") as fh:
            rows = [(int(r[0]),) + tuple(float(x) for x in r[1:ROW_FIELDS])
                    for r in csv.reader(fh) if len(r) >= ROW_FIELDS]   # 6-column caches are skipped
        return rows or None
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable cache %s: %s", path, exc)
        return None
