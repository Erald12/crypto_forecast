"""
7-day price forecaster for 4h bars.

Method:
  * Target is the next 4h bar's log return.
  * A gradient boosting model is trained on the features in features.py.
  * The forecast is produced recursively: each predicted bar is appended to a
    working window and the features are recomputed for the next step. 42 steps
    cover 168 hours (7 days).
  * A chronological holdout measures skill against a zero-change baseline. The
    holdout residual spread sets approximate 95% bands that widen with sqrt(k).

Output:
  forecast(...) returns a DataFrame with columns
      timestamp, predicted_close, lower, upper
  and stores summary data in .attrs:
      symbol, data_source, last_price, last_timestamp,
      expected_price_7d, pct_change_7d, recent_series (DataFrame: timestamp, close),
      holdout_mae, naive_mae, skill, residual_std, trained_rows, warnings

Known limitation: recursive multi-step forecasts of crypto prices have low
skill. The skill metric and warnings are included so the UI can say so.
"""

import logging

import numpy as np
import pandas as pd

from app.data.cleaner import clean_ohlcv
from app.forecasting.features import FEATURE_COLUMNS, build_features
from app.forecasting.gradient_boosting import GradientBoostingModel

logger = logging.getLogger(__name__)

HORIZON_STEPS = 42          # 7 days x 6 bars per day
BAR_HOURS = 4
RECENT_BARS = 42            # 7 days of history for charting
WINDOW_BARS = 240           # bars kept in the working window during rollout
MIN_ROWS = 200


class Forecaster:
    def __init__(self, horizon_steps=HORIZON_STEPS, holdout_fraction=0.15,
                 window=WINDOW_BARS, min_rows=MIN_ROWS, random_state=42):
        self.horizon = int(horizon_steps)
        self.holdout_fraction = float(holdout_fraction)
        self.window = int(window)
        self.min_rows = int(min_rows)
        self.random_state = random_state

    # -- public -------------------------------------------------------------

    def forecast(self, history, symbol="ASSET"):
        df = clean_ohlcv(history)
        if len(df) < self.min_rows:
            raise ValueError(f"{symbol}: need at least {self.min_rows} 4h bars, got {len(df)}")

        X, y = self._training_matrix(df)
        if len(X) < self.min_rows // 2:
            raise ValueError(f"{symbol}: only {len(X)} usable training rows after feature warm-up")

        metrics = self._evaluate_holdout(X, y)

        model = GradientBoostingModel(random_state=self.random_state).fit(X, y)
        timestamps, prices = self._recursive_forecast(df, model)

        return self._build_output(df, symbol, timestamps, prices, metrics, len(X),
                                  history.attrs.get("data_source", "unknown"))

    # -- training -----------------------------------------------------------

    def _training_matrix(self, df):
        features = build_features(df)
        target = np.log(df["close"].shift(-1) / df["close"]).rename("y")
        data = features.join(target).dropna()
        return data[FEATURE_COLUMNS].to_numpy(dtype=float), data["y"].to_numpy(dtype=float)

    def _evaluate_holdout(self, X, y):
        """Chronological holdout. Returns error metrics against a zero-change baseline."""
        split = int(len(X) * (1.0 - self.holdout_fraction))
        n_hold = len(X) - split
        if split < 50 or n_hold < 20:
            return {"holdout_mae": None, "naive_mae": None, "skill": None,
                    "residual_std": float(np.std(y))}

        model = GradientBoostingModel(random_state=self.random_state).fit(X[:split], y[:split])
        pred = model.predict(X[split:])
        actual = y[split:]

        mae = float(np.mean(np.abs(pred - actual)))
        naive = float(np.mean(np.abs(actual)))  # predicting zero return
        skill = float(1.0 - mae / naive) if naive > 0 else None
        return {
            "holdout_mae": mae,
            "naive_mae": naive,
            "skill": skill,
            "residual_std": float(np.std(actual - pred)),
        }

    # -- recursive rollout --------------------------------------------------

    def _recursive_forecast(self, df, model):
        window = df.iloc[-self.window:].copy()
        recent_range = float(
            ((window["high"] - window["low"]) / window["close"]).iloc[-RECENT_BARS:].mean()
        )
        half_range = recent_range / 2.0
        recent_volume = float(window["volume"].iloc[-24:].mean())

        last_ts = window.index[-1]
        step = pd.Timedelta(hours=BAR_HOURS)
        timestamps, prices = [], []

        for k in range(1, self.horizon + 1):
            feats = build_features(window).iloc[-1]
            x = feats[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)
            if not np.isfinite(x).all():
                raise ValueError("insufficient history to build features for rollout")

            predicted_return = float(model.predict(x)[0])
            prev_close = float(window["close"].iloc[-1])
            new_close = prev_close * np.exp(predicted_return)

            ts = last_ts + k * step
            upper_wick = max(prev_close, new_close) * (1.0 + half_range)
            lower_wick = min(prev_close, new_close) * (1.0 - half_range)
            bar = pd.DataFrame(
                {
                    "open": [prev_close],
                    "high": [upper_wick],
                    "low": [lower_wick],
                    "close": [new_close],
                    "volume": [recent_volume],
                },
                index=pd.DatetimeIndex([ts]),
            )
            window = pd.concat([window, bar]).iloc[-self.window:]

            timestamps.append(ts)
            prices.append(new_close)

        return timestamps, np.asarray(prices, dtype=float)

    # -- output -------------------------------------------------------------

    def _build_output(self, df, symbol, timestamps, prices, metrics, trained_rows, source):
        steps = np.arange(1, len(prices) + 1)
        sigma = metrics["residual_std"]
        band = 1.96 * sigma * np.sqrt(steps)
        lower = prices * np.exp(-band)
        upper = prices * np.exp(band)

        out = pd.DataFrame({
            "timestamp": timestamps,
            "predicted_close": prices,
            "lower": lower,
            "upper": upper,
        })

        last_price = float(df["close"].iloc[-1])
        expected_end = float(prices[-1])
        pct_change = (expected_end / last_price - 1.0) * 100.0

        recent = pd.DataFrame({
            "timestamp": df.index[-RECENT_BARS:],
            "close": df["close"].to_numpy()[-RECENT_BARS:],
        })

        warnings = []
        if metrics["skill"] is not None and metrics["skill"] <= 0:
            warnings.append("Model does not beat the zero-change baseline on holdout data.")
        if source == "stale-cache":
            warnings.append("Showing cached data because the network is unavailable.")

        out.attrs = {
            "symbol": symbol,
            "data_source": source,
            "last_price": last_price,
            "last_timestamp": df.index[-1],
            "expected_price_7d": expected_end,
            "pct_change_7d": pct_change,
            "recent_series": recent,
            "holdout_mae": metrics["holdout_mae"],
            "naive_mae": metrics["naive_mae"],
            "skill": metrics["skill"],
            "residual_std": metrics["residual_std"],
            "trained_rows": trained_rows,
            "warnings": warnings,
        }
        return out