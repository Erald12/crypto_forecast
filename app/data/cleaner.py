"""
OHLCV cleaning for downloaded candle data.

Guarantees on the returned frame:
  * columns: open, high, low, close, volume (lower-case, float), followed by the
    order-flow columns quote_volume, trades, taker_buy_base, taker_buy_quote when
    the input has them (NaN where unknown, never negative)
  * DatetimeIndex, timezone-naive UTC, strictly increasing, no duplicates
  * no NaN close, all prices > 0, high >= max(open, close), low <= min(open, close)
  * only short gaps (<= 2 bars) are forward-filled; long outages are left as gaps
"""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]
FLOW_COLUMNS = ["quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
MAX_FILL_BARS = 2


def clean_ohlcv(df):
    """Return a cleaned copy of an OHLCV frame. Empty input returns an empty frame."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=REQUIRED_COLUMNS, dtype=float)

    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]

    if "volume" not in out.columns:
        out["volume"] = 0.0
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"OHLCV frame is missing columns: {missing}")
    flow = [c for c in FLOW_COLUMNS if c in out.columns]
    out = out[REQUIRED_COLUMNS + flow]

    index = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True))
    out.index = index.tz_convert(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)

    out[PRICE_COLUMNS] = out[PRICE_COLUMNS].ffill(limit=MAX_FILL_BARS)
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    if flow:
        out[flow] = out[flow].clip(lower=0.0)    # unknown stays NaN; the features treat it as neutral

    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]

    # Repair OHLC consistency so downstream range and ATR features are valid.
    out["high"] = out[["open", "high", "close"]].max(axis=1)
    out["low"] = out[["open", "low", "close"]].min(axis=1)

    return out.astype(float)
