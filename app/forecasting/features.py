"""
Features for 4h bars.

The built-in set is deliberately small:

  * up        1 if the bar closed above its open (close - open > 0), else 0
  * close     the bar's close price

each for the current bar and the previous LAG_BARS bars (up, up_lag_1 ... and
close, close_lag_1 ...). Everything else comes from Claude: during training it
looks at how the models score and decides which extra features from
feature_catalog.py to add (see forecaster.py and app/ai/claude_client.py).

Every feature at bar t uses only information available at the close of bar t,
so the model never sees the future. Targets are built separately in the
forecaster.

Note on raw close prices: tree models cannot extrapolate. When the price leaves
the range seen in training, the close columns stop being informative. That is
the main reason the Claude-added features (returns, volatility, range position
and so on) matter.
"""

import numpy as np
import pandas as pd

from app.forecasting.feature_catalog import compute_extra

LAG_BARS = 5                # previous bars used besides the current one (6 bars in total)

UP_COLUMNS = ["up"] + [f"up_lag_{k}" for k in range(1, LAG_BARS + 1)]
CLOSE_COLUMNS = ["close"] + [f"close_lag_{k}" for k in range(1, LAG_BARS + 1)]
FEATURE_COLUMNS = UP_COLUMNS + CLOSE_COLUMNS


def feature_columns(extra_specs=None):
    """Built-in columns, then one column per extra (Claude-chosen) feature."""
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

    # 1 when close - open is positive, otherwise 0. Kept as NaN where a price is missing.
    up = (close - open_ > 0).astype(float).where(open_.notna() & close.notna())

    out = pd.DataFrame(index=df.index)
    out["up"] = up
    out["close"] = close
    for lag in range(1, LAG_BARS + 1):
        out[f"up_lag_{lag}"] = up.shift(lag)
        out[f"close_lag_{lag}"] = close.shift(lag)

    base = out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    if extra_specs:
        base = base.join(compute_extra(df, extra_specs))
    return base
