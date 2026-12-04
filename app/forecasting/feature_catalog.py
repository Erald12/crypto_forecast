"""
Extra features that Claude may recommend.

Claude never writes code for this app. It picks entries from this fixed catalog
(a kind and a window length), and the app computes them with its own code. Any
suggestion that is not in the catalog, or has a window outside the allowed
range, is dropped by normalize_specs().

Like the built-in features, every extra feature at bar t uses only data up to
the close of bar t, so there is no look-ahead. Only rolling operations are used,
so the same code works on the short working window of the 7-day rollout.
"""

import numpy as np
import pandas as pd

MAX_EXTRA = 6               # most extra features in one feature set


def _returns(df):
    return np.log(df["close"].astype(float)).diff()


def _ret_sum(df, w):
    return _returns(df).rolling(w).sum()


def _ret_vol(df, w):
    return _returns(df).rolling(w).std()


def _vol_ratio(df, w):
    r = _returns(df)
    return r.rolling(w).std() / r.rolling(4 * w).std()


def _range_pos(df, w):
    close = df["close"].astype(float)
    low = df["low"].astype(float).rolling(w).min()
    high = df["high"].astype(float).rolling(w).max()
    return ((close - low) / (high - low).where(high > low)) - 0.5


def _drawdown(df, w):
    close = df["close"].astype(float)
    return np.log(close / close.rolling(w).max())


def _volume_ratio(df, w):
    volume = df["volume"].astype(float)
    return np.log(volume.where(volume > 0) / volume.rolling(w).mean().where(lambda s: s > 0))


def _taker_flow_mean(df, w):
    volume = df["volume"].astype(float)
    if "taker_buy_base" not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index)
    ratio = (df["taker_buy_base"].astype(float) / volume.where(volume > 0)).clip(0.0, 1.0)
    return ratio.fillna(0.5).rolling(w).mean() - 0.5


def _ret_skew(df, w):
    return _returns(df).rolling(w).skew()


def _ret_autocorr(df, w):
    r = _returns(df)
    return r.rolling(w).corr(r.shift(1))


def _up_share(df, w):
    r = _returns(df)
    return (r > 0).astype(float).where(r.notna()).rolling(w).mean() - 0.5


def _range_z(df, w):
    rng = (df["high"].astype(float) - df["low"].astype(float)) / df["close"].astype(float)
    mean = rng.rolling(w).mean()
    std = rng.rolling(w).std()
    return ((rng - mean) / std).where(std > 1e-12, 0.0).where(mean.notna())


# kind -> (function, min window, max window, plain-English description)
CATALOG = {
    "ret_sum": (_ret_sum, 2, 96,
                "Cumulative log return over the last N bars."),
    "ret_vol": (_ret_vol, 3, 96,
                "Standard deviation of one-bar returns over N bars."),
    "vol_ratio": (_vol_ratio, 3, 30,
                  "Return volatility over N bars divided by volatility over 4N bars."),
    "range_pos": (_range_pos, 3, 96,
                  "Where the close sits inside the highest high and lowest low of N bars."),
    "drawdown": (_drawdown, 3, 96,
                 "Log distance of the close below its highest close in N bars."),
    "volume_ratio": (_volume_ratio, 3, 96,
                     "Log of the bar's volume divided by its N-bar average volume."),
    "taker_flow_mean": (_taker_flow_mean, 2, 96,
                        "Average taker buy share over N bars, minus 0.5."),
    "ret_skew": (_ret_skew, 6, 96,
                 "Skewness of one-bar returns over N bars."),
    "ret_autocorr": (_ret_autocorr, 12, 96,
                     "Lag-1 autocorrelation of one-bar returns over N bars."),
    "up_share": (_up_share, 2, 96,
                 "Share of the last N bars that closed up, minus 0.5."),
    "range_z": (_range_z, 6, 96,
                "Z-score of the bar's high-low range against the last N bars."),
}


def spec_name(kind, window):
    return f"ai_{kind}_{window}"


def warmup(kind, window):
    """Bars at the start of the history that cannot have a value yet."""
    return 4 * window + 2 if kind == "vol_ratio" else window + 2


# Rows skipped at the start of the history, so every feature set trains on the same rows.
# Equal to the longest warm-up any catalog entry can have.
MAX_WARMUP = max(warmup(kind, hi) for kind, (_, _, hi, _) in CATALOG.items())


def normalize_specs(raw, limit=MAX_EXTRA):
    """
    Keep only valid, unique catalog entries from untrusted input (such as Claude's
    reply). Returns a list of {"name", "kind", "window", "why"}.
    """
    clean, seen = [], set()
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "")).strip()
        if kind not in CATALOG:
            continue
        try:
            window = int(item.get("window"))
        except (TypeError, ValueError):
            continue
        _, lo, hi, _ = CATALOG[kind]
        if not lo <= window <= hi:
            continue
        name = spec_name(kind, window)
        if name in seen:
            continue
        seen.add(name)
        why = " ".join(str(item.get("why", "")).split())[:160]
        clean.append({"name": name, "kind": kind, "window": window, "why": why})
        if len(clean) >= limit:
            break
    return clean


def compute_extra(df, specs):
    """
    Compute the catalog features for a cleaned OHLCV frame.

    Returns a frame aligned to df.index with one column per spec. Warm-up rows
    are NaN (callers drop them). After warm-up, undefined values become 0.0 so a
    flat window in the rollout cannot break the forecast.
    """
    out = pd.DataFrame(index=df.index)
    position = np.arange(len(df))
    for spec in specs:
        func = CATALOG[spec["kind"]][0]
        values = func(df, spec["window"]).replace([np.inf, -np.inf], np.nan)
        values = values.fillna(0.0).where(position >= warmup(spec["kind"], spec["window"]))
        out[spec["name"]] = values
    return out


def describe_catalog():
    """One line per kind, for the instructions sent to Claude."""
    return "\n".join(
        f"- {kind} (window {lo} to {hi}): {text}"
        for kind, (_, lo, hi, text) in CATALOG.items()
    )
