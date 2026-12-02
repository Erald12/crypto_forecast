"""
Technical features for 4h OHLCV bars.

Every feature at bar t uses only information available at the close of bar t,
so the model never sees the future. Targets are built separately in the
forecaster.
"""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_4", "ret_lag_5", "ret_lag_6",
    "mom_6", "mom_12", "mom_24",
    "sma_gap_6", "sma_gap_24", "sma_gap_72",
    "vol_6", "vol_24",
    "atr_pct_14", "range_pct",
    "rsi_14", "volume_ratio_24",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


def build_features(df):
    """
    Build the feature matrix for a cleaned 4h OHLCV frame.

    Returns a frame aligned to df.index. Warm-up rows contain NaN; callers drop
    them. df.index must be a DatetimeIndex.
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    log_close = np.log(close)
    r1 = log_close.diff()  # one-bar log return

    out = pd.DataFrame(index=df.index)

    # Lagged one-bar returns (lag 1 is the return ending at bar t).
    for lag in range(1, 7):
        out[f"ret_lag_{lag}"] = r1.shift(lag - 1)

    # Momentum over 1, 2, and 4 days of 4h bars.
    for k in (6, 12, 24):
        out[f"mom_{k}"] = log_close - log_close.shift(k)

    # Distance from simple moving averages, in log terms.
    for k in (6, 24, 72):
        out[f"sma_gap_{k}"] = log_close - np.log(close.rolling(k).mean())

    # Realised volatility of one-bar returns.
    for k in (6, 24):
        out[f"vol_{k}"] = r1.rolling(k).std()

    # Range-based volatility.
    out["atr_pct_14"] = _atr(high, low, close, 14) / close
    out["range_pct"] = (high - low) / close

    # Oscillator, scaled to 0..1.
    out["rsi_14"] = _rsi(close, 14) / 100.0

    # Volume relative to its recent average.
    vol_mean = volume.rolling(24).mean()
    out["volume_ratio_24"] = volume / vol_mean.replace(0.0, np.nan)

    # Cyclical time-of-day and day-of-week (4h bars open at 0, 4, 8, ... UTC).
    hour = df.index.hour + df.index.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    dow = df.index.dayofweek
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    return out.replace([np.inf, -np.inf], np.nan)


def _atr(high, low, close, period):
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(period, min_periods=period).mean()


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # No losses in the window means RSI is saturated at 100.
    rsi = rsi.where(~((loss == 0.0) & (gain > 0.0)), 100.0)
    return rsi.fillna(50.0)