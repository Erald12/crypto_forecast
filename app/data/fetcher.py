"""
Market data loader for BTC-USD, ETH-USD and BNB-USD.

Reads Yahoo Finance's public chart endpoint directly with `requests`.
This replaces `yfinance`, which depends on lxml and does not build for Android.

Resolution order for load_history(symbol):
  1. Fresh disk cache (younger than CACHE_TTL_SECONDS)
  2. Yahoo interval="4h" (Yahoo does not officially offer 4h; usually rejected)
  3. Yahoo interval="1h", resampled to 4h OHLCV
  4. Stale disk cache (offline or rate-limited)
  5. DataUnavailableError with a readable summary

Transient failures (HTTP 429, 5xx, timeouts, connection resets) are retried with
backoff. Permanent errors (rejected interval, unknown symbol) are not retried.
"""

import logging
import os
import time

import pandas as pd
import requests

from app.data.cleaner import clean_ohlcv
from app.data.resampler import TARGET_RULE, resample_ohlcv

logger = logging.getLogger(__name__)

TARGET_INTERVAL = "4h"
FALLBACK_INTERVAL = "1h"
DEFAULT_PERIOD = "730d"          # Yahoo allows at most 730 days of intraday history
MIN_BARS = 200                   # 4h bars required before a series is usable
CACHE_TTL_SECONDS = 3 * 3600     # refresh at most every 3 hours
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (2, 5, 10)
REQUEST_TIMEOUT_SECONDS = 20

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 15) CryptoForecast/1.0",
    "Accept": "application/json",
}

CACHE_DIR = os.environ.get(
    "CRYPTO_FORECAST_CACHE",
    os.path.join(os.path.expanduser("~"), "market_cache"),
)

_TRANSIENT_MARKERS = (
    "429", "rate limit", "too many requests", "timed out", "timeout",
    "connection", "temporarily", "reset by peer", "name resolution",
    "failed to resolve", "server error",
)


class DataUnavailableError(RuntimeError):
    """Raised when no usable 4h series can be obtained for a symbol."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_history(symbol, interval=TARGET_INTERVAL, period=DEFAULT_PERIOD, use_cache=True):
    """
    Return a clean 4h OHLCV DataFrame (UTC-naive DatetimeIndex) for `symbol`.

    `df.attrs["data_source"]` records where the data came from: "cache",
    "yahoo-4h", "yahoo-1h-resampled", or "stale-cache".

    The `interval` argument is accepted for compatibility with main.py. The
    fetch order is fixed: 4h first, then 1h resampled.

    Raises DataUnavailableError if no source yields at least MIN_BARS bars.
    """
    cache_file = _cache_path(symbol)

    if use_cache:
        fresh = _read_cache(cache_file, max_age=CACHE_TTL_SECONDS)
        if fresh is not None:
            return _finalize(fresh, symbol, "cache")

    errors = []

    # 1) Native 4h. Yahoo usually rejects this interval, which is expected.
    try:
        df = clean_ohlcv(_download_with_retry(symbol, TARGET_INTERVAL, period))
        if len(df) >= MIN_BARS:
            return _store(cache_file, _finalize(df, symbol, "yahoo-4h"))
        errors.append(f"4h returned {len(df)} bars")
    except Exception as exc:
        logger.info("4h fetch failed for %s: %s", symbol, _short(exc))
        errors.append(f"4h: {_short(exc)}")

    # 2) 1h fallback, resampled to 4h.
    try:
        hourly = clean_ohlcv(_download_with_retry(symbol, FALLBACK_INTERVAL, period))
        df = resample_ohlcv(hourly, TARGET_RULE)
        if len(df) >= MIN_BARS:
            return _store(cache_file, _finalize(df, symbol, "yahoo-1h-resampled"))
        errors.append(f"1h resampled to 4h gave {len(df)} bars")
    except Exception as exc:
        logger.info("1h fetch failed for %s: %s", symbol, _short(exc))
        errors.append(f"1h: {_short(exc)}")

    # 3) Offline or rate-limited: fall back to the last good cache, however old.
    stale = _read_cache(cache_file, max_age=None)
    if stale is not None and len(stale) >= MIN_BARS:
        logger.warning("Using stale cache for %s (%s)", symbol, "; ".join(errors))
        return _finalize(stale, symbol, "stale-cache")

    raise DataUnavailableError(
        f"{symbol}: no usable 4h data ({'; '.join(errors)}). "
        "Check the network connection and try again later."
    )


# ---------------------------------------------------------------------------
# Yahoo chart endpoint
# ---------------------------------------------------------------------------

def _download_with_retry(symbol, interval, period):
    """Fetch one interval, retrying transient errors with backoff."""
    last_exc = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            return _fetch_chart(symbol, interval, period)
        except Exception as exc:
            last_exc = exc
            if not _is_transient(exc) or attempt == MAX_ATTEMPTS - 1:
                raise
            delay = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]
            logger.warning("Transient error for %s (%s), retrying in %ss",
                           symbol, _short(exc), delay)
            time.sleep(delay)
    raise last_exc  # pragma: no cover - loop always returns or raises


def _fetch_chart(symbol, interval, period):
    """Call Yahoo's chart endpoint and return an OHLCV DataFrame (may be empty)."""
    params = {
        "interval": interval,
        "range": _yahoo_range(period),
        "includePrePost": "false",
        "events": "div,splits",
    }
    response = requests.get(
        CHART_URL.format(symbol=symbol),
        params=params,
        headers=REQUEST_HEADERS,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    if response.status_code == 429:
        raise RuntimeError("429 Too Many Requests from Yahoo")
    response.raise_for_status()

    chart = response.json().get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        raise ValueError(f"Yahoo error {err.get('code')}: {err.get('description')}")

    results = chart.get("result") or []
    if not results:
        return pd.DataFrame()

    result = results[0]
    stamps = result.get("timestamp") or []
    quotes = (result.get("indicators") or {}).get("quote") or []
    if not stamps or not quotes:
        return pd.DataFrame()

    quote = quotes[0]
    n = len(stamps)
    return pd.DataFrame(
        {
            "open": quote.get("open") or [None] * n,
            "high": quote.get("high") or [None] * n,
            "low": quote.get("low") or [None] * n,
            "close": quote.get("close") or [None] * n,
            "volume": quote.get("volume") or [0] * n,
        },
        index=pd.to_datetime(stamps, unit="s", utc=True),
    )


def _yahoo_range(period):
    """
    Map day counts such as "730d" onto the ranges Yahoo accepts
    (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, ...). Other strings pass through.
    """
    text = str(period).strip().lower()
    if text.endswith("d") and text[:-1].isdigit():
        days = int(text[:-1])
        if days <= 1:
            return "1d"
        if days <= 5:
            return "5d"
        if days <= 31:
            return "1mo"
        if days <= 93:
            return "3mo"
        if days <= 186:
            return "6mo"
        if days <= 366:
            return "1y"
        return "2y"
    return text


def _is_transient(exc):
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "connection")):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_MARKERS)


def _short(exc):
    text = str(exc).replace("\n", " ")
    return f"{type(exc).__name__}: {text[:120]}"


# ---------------------------------------------------------------------------
# Disk cache (CSV keeps dependencies light)
# ---------------------------------------------------------------------------

def _cache_path(symbol):
    safe = symbol.replace("/", "_").replace("-", "_")
    return os.path.join(CACHE_DIR, f"{safe}_{TARGET_INTERVAL}.csv")


def _store(path, df):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        df.to_csv(tmp)
        os.replace(tmp, path)
    except Exception as exc:
        logger.warning("Could not write cache %s: %s", path, _short(exc))
    return df


def _read_cache(path, max_age):
    try:
        if not os.path.exists(path):
            return None
        if max_age is not None and time.time() - os.path.getmtime(path) > max_age:
            return None
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df = clean_ohlcv(df)
        return df if len(df) else None
    except Exception as exc:
        logger.warning("Ignoring unreadable cache %s: %s", path, _short(exc))
        return None


def _finalize(df, symbol, source):
    out = df.copy()
    out.attrs = {"symbol": symbol, "data_source": source}
    return out