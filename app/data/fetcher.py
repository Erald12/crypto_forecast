"""
Market data loader for BTC-USD, ETH-USD and BNB-USD.

Resolution order for load_history(symbol):
  1. Fresh disk cache (younger than CACHE_TTL_SECONDS)
  2. yfinance interval="4h"             (Yahoo does not officially offer 4h; often empty)
  3. yfinance interval="1h" -> resampled to 4h OHLCV
  4. Stale disk cache (offline or rate-limited)
  5. DataUnavailableError with a readable summary

Transient failures (rate limits, timeouts, connection resets) are retried with
backoff. Permanent errors (bad interval, unknown ticker) are not retried.
"""

import logging
import os
import time

import pandas as pd

from app.data.cleaner import clean_ohlcv
from app.data.resampler import TARGET_RULE, resample_ohlcv

logger = logging.getLogger(__name__)

TARGET_INTERVAL = "4h"
FALLBACK_INTERVAL = "1h"
DEFAULT_PERIOD = "730d"          # Yahoo's maximum history for intraday intervals
MIN_BARS = 200                   # 4h bars required before a series is usable
CACHE_TTL_SECONDS = 3 * 3600     # one-third of a 4h bar; refresh at most every 3h
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (2, 5, 10)

CACHE_DIR = os.environ.get(
    "CRYPTO_FORECAST_CACHE",
    os.path.join(os.path.expanduser("~"), "market_cache"),
)

_TRANSIENT_MARKERS = (
    "429", "rate limit", "too many requests", "timed out", "timeout",
    "connection", "temporarily", "reset by peer", "name resolution",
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
    "yfinance-4h", "yfinance-1h-resampled", or "stale-cache".

    Raises DataUnavailableError if no source yields at least MIN_BARS bars.
    """
    cache_file = _cache_path(symbol)

    if use_cache:
        fresh = _read_cache(cache_file, max_age=CACHE_TTL_SECONDS)
        if fresh is not None:
            return _finalize(fresh, symbol, "cache")

    errors = []

    # 1) Native 4h. Yahoo often returns nothing here, which is expected.
    try:
        df = clean_ohlcv(_download_with_retry(symbol, TARGET_INTERVAL, period))
        if len(df) >= MIN_BARS:
            return _store(cache_file, _finalize(df, symbol, "yfinance-4h"))
        errors.append(f"4h returned {len(df)} bars")
    except Exception as exc:
        logger.info("4h fetch failed for %s: %s", symbol, _short(exc))
        errors.append(f"4h: {_short(exc)}")

    # 2) 1h fallback, resampled to 4h.
    try:
        hourly = clean_ohlcv(_download_with_retry(symbol, FALLBACK_INTERVAL, period))
        df = resample_ohlcv(hourly, TARGET_RULE)
        if len(df) >= MIN_BARS:
            return _store(cache_file, _finalize(df, symbol, "yfinance-1h-resampled"))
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
# yfinance access
# ---------------------------------------------------------------------------

def _download_with_retry(symbol, interval, period):
    """Download via yfinance, retrying transient errors with backoff."""
    import yfinance as yf  # imported lazily so the app can start without it

    last_exc = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            raw = yf.download(
                symbol,
                interval=interval,
                period=period,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            return _normalize_yf_frame(raw)
        except Exception as exc:
            last_exc = exc
            if not _is_transient(exc) or attempt == MAX_ATTEMPTS - 1:
                raise
            delay = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]
            logger.warning("Transient error for %s (%s), retrying in %ss",
                           symbol, _short(exc), delay)
            time.sleep(delay)
    raise last_exc  # pragma: no cover - loop always returns or raises


def _normalize_yf_frame(raw):
    """Flatten yfinance's column layout (newer versions use MultiIndex columns)."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    return df


def _is_transient(exc):
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("ratelimit", "timeout", "connection")):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_MARKERS)


def _short(exc):
    text = str(exc).replace("\n", " ")
    return f"{type(exc).__name__}: {text[:120]}"


# ---------------------------------------------------------------------------
# Disk cache (CSV keeps dependencies light; no pyarrow on Android)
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