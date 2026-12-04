"""
Features for 4h bars, built from what the market is doing rather than from
smoothed price history.

Every feature at bar t uses only information available at the close of bar t,
so the model never sees the future. Targets are built separately in the
forecaster.

Groups:
  * raw recent returns (no smoothing)
  * order flow: who hit the market in the bar (taker buy share, net flow over
    6 bars), how many trades and how large, and where the close sits against
    the bar's own VWAP
  * candle shape: where the bar closed in its range and how long its wicks are
  * range-based volatility (Garman-Klass) and the volume shock
  * hour of day and day of week

The order-flow inputs are the extra Binance kline columns (quote_volume,
trades, taker_buy_base, taker_buy_quote). Where they are missing, the matching
features are neutral (taker share 0.5, z-scores 0), so the model still runs.
"""

import numpy as np
import pandas as pd

from app.forecasting.feature_catalog import compute_extra

FEATURE_COLUMNS = [
    "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_4", "ret_lag_5", "ret_lag_6",
    "taker_ratio", "taker_ratio_chg", "flow_net_6",
    "trades_z_24", "trade_size_ratio_24", "vwap_gap",
    "close_loc", "upper_wick", "lower_wick",
    "gk_vol_6", "gk_vol_24", "range_pct", "volume_z_24",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]

NEUTRAL_TAKER_SHARE = 0.5
_LN2 = np.log(2.0)


def feature_columns(extra_specs=None):
    """Built-in columns, then one column per extra (Claude-recommended) feature."""
    return FEATURE_COLUMNS + [spec["name"] for spec in (extra_specs or [])]


def build_features(df, extra_specs=None):
    """
    Build the feature matrix for a cleaned 4h OHLCV frame.

    Returns a frame aligned to df.index. Warm-up rows contain NaN; callers drop
    them. df.index must be a DatetimeIndex.

    extra_specs is an optional list from feature_catalog.normalize_specs(). Those
    columns come after the built-in ones, so X[:, :len(FEATURE_COLUMNS)] is always
    the built-in set. With no extras the result is exactly FEATURE_COLUMNS.
    """
    open_ = df["open"].astype(float)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    r1 = np.log(close).diff()  # one-bar log return
    out = pd.DataFrame(index=df.index)

    # Recent one-bar returns, unsmoothed (lag 1 is the return ending at bar t).
    for lag in range(1, 7):
        out[f"ret_lag_{lag}"] = r1.shift(lag - 1)

    # --- order flow ----------------------------------------------------------
    # Built from an array: pandas on the Android build cannot broadcast a scalar into a Series.
    nan = pd.Series(np.full(len(df), np.nan, dtype=float), index=df.index)
    taker_buy = _column(df, "taker_buy_base", nan)
    quote_volume = _column(df, "quote_volume", nan)
    trades = _column(df, "trades", nan)

    has_volume = volume > 0
    # Share of the bar's volume bought by takers: 1 = all market buys, 0 = all sells.
    taker_ratio = (taker_buy / volume.where(has_volume)).clip(0.0, 1.0)
    out["taker_ratio"] = taker_ratio.fillna(NEUTRAL_TAKER_SHARE)
    out["taker_ratio_chg"] = out["taker_ratio"].diff()

    # Net taker flow over 6 bars, as a share of volume (-1 all selling .. +1 all buying).
    buy = taker_buy.fillna(NEUTRAL_TAKER_SHARE * volume).clip(lower=0.0)
    net = (2.0 * buy - volume).rolling(6).sum()
    total = volume.rolling(6).sum()
    out["flow_net_6"] = (net / total).where(total > 0, 0.0).where(net.notna())

    # Trade count against its recent history, and average trade size against its own.
    out["trades_z_24"] = _zscore(np.log1p(trades), 24).fillna(0.0)
    size = volume / trades.where(trades > 0)
    size_ratio = size / size.rolling(24).mean()
    out["trade_size_ratio_24"] = size_ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)

    # Close against the bar's own volume-weighted average price.
    vwap = quote_volume / volume.where(has_volume)
    gap = np.log(close / vwap.where(vwap > 0))
    out["vwap_gap"] = gap.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # --- candle shape ----------------------------------------------------------
    span = (high - low).where(high > low)
    out["close_loc"] = ((close - low) / span - 0.5).fillna(0.0)          # -0.5 low .. +0.5 high
    out["upper_wick"] = ((high - np.maximum(open_, close)) / span).fillna(0.0)
    out["lower_wick"] = ((np.minimum(open_, close) - low) / span).fillna(0.0)

    # --- volatility and volume ---------------------------------------------------
    # Garman-Klass variance of each bar from its own open, high, low and close.
    gk = (0.5 * np.log(high / low) ** 2
          - (2.0 * _LN2 - 1.0) * np.log(close / open_) ** 2).clip(lower=0.0)
    for k in (6, 24):
        out[f"gk_vol_{k}"] = np.sqrt(gk.rolling(k).mean())
    out["range_pct"] = (high - low) / close
    out["volume_z_24"] = _zscore(np.log1p(volume), 24)

    # --- time ------------------------------------------------------------------------
    # Cyclical time-of-day and day-of-week (4h bars open at 0, 4, 8, ... UTC).
    hour = df.index.hour + df.index.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    dow = df.index.dayofweek
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    base = out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    if extra_specs:
        base = base.join(compute_extra(df, extra_specs))
    return base


def _column(df, name, default):
    return df[name].astype(float) if name in df.columns else default


def _zscore(series, window):
    """
    Rolling z-score. A flat window (zero spread) scores 0, which keeps the
    rollout working when predicted bars repeat the same volume.
    """
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    z = ((series - mean) / std).where(std > 1e-12, 0.0)
    return z.where(mean.notna())
