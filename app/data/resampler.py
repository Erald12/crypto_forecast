"""
Resample cleaned OHLCV bars to a coarser interval (used for 1h -> 4h fallback).

Bins are left-labelled and aligned to midnight UTC, so 4h bars open at
00:00, 04:00, 08:00, ... UTC. Bins with no source bars are dropped rather than
filled, so a gap never produces a fabricated price.
"""

import pandas as pd

TARGET_RULE = "4h"

_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}


def resample_ohlcv(df, rule=TARGET_RULE):
    """Aggregate an OHLCV frame to `rule`. Input must have a DatetimeIndex."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=list(_AGG), dtype=float)

    out = df.resample(rule, label="left", closed="left").agg(_AGG)
    out = out.dropna(subset=["open", "close"])
    out["volume"] = out["volume"].fillna(0.0)
    return out.astype(float)