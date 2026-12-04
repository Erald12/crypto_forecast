"""
Market data loader: Binance spot 4h klines.

Source (same layout as https://data.binance.vision/data/spot/monthly/klines/):
  1. Monthly zips  <SYMBOL>-4h-<YYYY-MM>.zip for every complete month in the
     requested range. Completed months never change, so each one is cached on
     disk for good.
  2. Everything after the last monthly candle (the current month, and a month
     Binance has not published yet) comes from Binance's public market-data
     API, which serves the same BINANCE:<SYMBOL> 4h candles TradingView draws.
     That recent part is cached for a few minutes, and the last cached copy
     is reused if the network is down.

Only the open time and OHLCV are kept. Candles that have not closed yet are
dropped, so the newest row is always a finished 4h bar.

Public API:
  load_history(symbol, start=None, end=None)   -> clean OHLCV DataFrame
  parse_symbols(text, limit=None)              -> ["BTCUSDT", ...]
  parse_range(start, end)                      -> (date, date)
  default_start()                              -> date
  set_cache_dir(path)

`df.attrs["data_source"]` is "binance-vision", "binance-vision+api" or
"stale-cache".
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
MIN_BARS = 200                       # 4h bars needed before a series is usable
DEFAULT_HISTORY_MONTHS = 24
FIRST_MONTH = date(2017, 7, 1)       # Binance spot has no earlier data

VISION_URL = ("https://data.binance.vision/data/spot/monthly/klines/"
              "{sym}/4h/{sym}-4h-{ym}.zip")
# data-api.binance.vision serves public market data and is not blocked in the
# regions where api.binance.com is. The second host is a fallback.
API_HOSTS = ("https://data-api.binance.vision", "https://api.binance.com")
PAGE_LIMIT = 1000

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
        tail, stale = _tail_rows(session, symbol, gap_start, end_ms, now_ms, use_cache)
        source = "stale-cache" if stale else "binance-vision+api"

    rows = [r for r in _merge(monthly, tail) if start_ms <= r[0] < end_ms]
    if len(rows) < MIN_BARS:
        raise DataUnavailableError(
            f"{symbol}: only {len(rows)} 4h bars between {first_day} and {last_day} "
            f"(need {MIN_BARS}). Choose an earlier 'From' date, or check the ticker."
        )

    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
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
                     float(row[4]), float(row[5])))
    return rows


# ---------------------------------------------------------------------------
# Recent candles from the public API
# ---------------------------------------------------------------------------

def _tail_rows(session, symbol, from_ms, until_ms, now_ms, use_cache):
    """Returns (rows, is_stale). Falls back to the last cached copy if offline."""
    path = _cache_path(symbol, "tail", "csv")
    cached = _read_rows(path) if use_cache else None
    covers = bool(cached) and cached[0][0] <= from_ms

    if covers and time.time() - os.path.getmtime(path) < TAIL_TTL_SECONDS:
        return [r for r in cached if r[0] >= from_ms], False

    try:
        rows = _fetch_klines(session, symbol, from_ms, min(until_ms, now_ms), now_ms)
    except InputError:
        raise
    except Exception as exc:
        if covers:
            logger.warning("Using stale recent candles for %s (%s)", symbol, exc)
            return [r for r in cached if r[0] >= from_ms], True
        raise DataUnavailableError(
            f"{symbol}: could not fetch recent candles ({exc}). "
            "Check the network connection and try again."
        ) from exc

    if rows and until_ms >= now_ms:              # only cache a request that reaches 'now'
        _write_rows(path, rows)
    return rows, False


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
                                     float(k[3]), float(k[4]), float(k[5])))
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
            rows = [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
                    for r in csv.reader(fh) if len(r) >= 6]
        return rows or None
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable cache %s: %s", path, exc)
        return None
