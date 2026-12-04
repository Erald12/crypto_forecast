"""
7-day price forecaster for 4h bars.

Three models are compared on the same chronological holdout:
  * gradient boosting
  * random forest
  * extra trees

The model with the highest holdout skill is chosen and refitted on all data for
the forecast. Skill is measured against a zero-change baseline.

Method:
  * Target is the next 4h bar's log return.
  * The forecast is recursive: each predicted bar is appended to a working window,
    and features are recomputed for the next step. 42 steps = 168 hours (7 days).
    Predicted bars carry neutral order flow, so flow features only inform the
    first steps and fade to neutral after that.
  * Bands are approximate 95% ranges from the holdout residual spread, widening with sqrt(k).

Output:
  forecast(...) returns a DataFrame with columns timestamp, predicted_close, lower, upper.
  .attrs holds: symbol, data_source, last_price, last_timestamp, expected_price_7d,
  pct_change_7d, recent_series, holdout_mae, naive_mae, skill, residual_std,
  trained_rows, warnings, model, model_label, model_skills, direction.

  direction holds the up/down probabilities from app/forecasting/direction.py
  (probability the close is above the latest close after 4 hours, 1 day and
  7 days, with calibration and walk-forward scores), or None if they could not
  be computed. A failure there never blocks the price forecast.

Known limitation: recursive multi-day price forecasts have low skill. The skill
values and warnings are reported so the UI can show them.
"""

import logging

import numpy as np
import pandas as pd

from app.data.cleaner import clean_ohlcv
from app.forecasting.extra_trees import ExtraTreesModel
from app.forecasting.direction import DirectionForecaster
from app.forecasting.feature_catalog import normalize_specs
from app.forecasting.features import FEATURE_COLUMNS, build_features, feature_columns
from app.forecasting.gradient_boosting import GradientBoostingModel
from app.forecasting.random_forest import RandomForestModel

logger = logging.getLogger(__name__)

HORIZON_STEPS = 42          # 7 days x 6 bars per day
BAR_HOURS = 4
RECENT_BARS = 42            # 7 days of history for charting
WINDOW_BARS = 240           # bars kept in the working window during rollout
MIN_ROWS = 200
MIN_HOLDOUT_TRAIN = 100     # smallest training split for the holdout fit
MIN_HOLDOUT_TEST = 20
CHART_HISTORY_BARS = 180
AI_MIN_GAIN = 0.005         # holdout skill the Claude features must add to be kept


MODEL_BUILDERS = {
    "gradient_boosting": GradientBoostingModel,
    "random_forest": RandomForestModel,
    "extra_trees": ExtraTreesModel,
}
MODEL_LABELS = {
    "gradient_boosting": "Gradient boosting",
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
}
DEFAULT_MODEL = "gradient_boosting"


class Forecaster:
    def __init__(self, horizon_steps=HORIZON_STEPS, holdout_fraction=0.15,
                 window=WINDOW_BARS, min_rows=MIN_ROWS, random_state=42,
                 model_names=None, direction=True):
        self.horizon = int(horizon_steps)
        self.holdout_fraction = float(holdout_fraction)
        self.window = int(window)
        self.min_rows = int(min_rows)
        self.random_state = random_state
        self.model_names = list(model_names) if model_names else list(MODEL_BUILDERS)
        unknown = [name for name in self.model_names if name not in MODEL_BUILDERS]
        if unknown:
            raise ValueError(f"unknown model(s): {unknown}")
        self.direction_forecaster = DirectionForecaster(random_state=random_state) if direction else None

    # -- public -------------------------------------------------------------

    def forecast(self, history, symbol="ASSET", extra_specs=None):
        """
        extra_specs: optional Claude-recommended features (feature_catalog.normalize_specs).
        They are used only if they raise holdout skill by AI_MIN_GAIN; either way the
        outcome is reported in out.attrs["ai_features"].
        """
        df = clean_ohlcv(history)
        if len(df) < self.min_rows:
            raise ValueError(f"{symbol}: need at least {self.min_rows} 4h bars, got {len(df)}")

        specs = normalize_specs(extra_specs)
        active, ai_report = [], None
        X, y = self._training_matrix(df, specs)
        if len(X) < self.min_rows // 2:
            raise ValueError(f"{symbol}: only {len(X)} usable training rows after feature warm-up")

        if specs:
            # Both sets are scored on the same rows, so the comparison is fair.
            n_base = len(FEATURE_COLUMNS)
            base_scores = {name: self._evaluate_holdout(name, X[:, :n_base], y)
                           for name in self.model_names}
            base_choice = self._choose_model(base_scores)
            ext_scores = {name: self._evaluate_holdout(name, X, y) for name in self.model_names}
            ext_choice = self._choose_model(ext_scores)
            base_skill = base_scores[base_choice]["skill"]
            ext_skill = ext_scores[ext_choice]["skill"]
            kept = ext_skill is not None and (base_skill is None or ext_skill > base_skill + AI_MIN_GAIN)
            ai_report = {
                "specs": specs, "kept": bool(kept),
                "base_skill": base_skill, "with_skill": ext_skill,
            }
            if kept:
                scores, chosen, active = ext_scores, ext_choice, specs
            else:
                X = X[:, :n_base]
                scores, chosen = base_scores, base_choice
        else:
            scores = {name: self._evaluate_holdout(name, X, y) for name in self.model_names}
            chosen = self._choose_model(scores)

        model = MODEL_BUILDERS[chosen](random_state=self.random_state).fit(X, y)
        timestamps, prices = self._recursive_forecast(df, model, active)

        out = self._build_output(
            df, symbol, timestamps, prices, scores[chosen], len(X),
            history.attrs.get("data_source", "unknown"), chosen, scores,
        )
        out.attrs["ai_features"] = ai_report
        out.attrs["direction"] = self._direction(df, out.attrs["warnings"], active)
        return out

    def _direction(self, df, warnings, extra_specs=None):
        """Up/down probabilities. Returns None (and a warning) instead of failing the forecast."""
        if self.direction_forecaster is None:
            return None
        try:
            return self.direction_forecaster.analyze(df, extra_specs or None)
        except Exception as exc:
            logger.warning("direction odds unavailable: %s", exc)
            warnings.append(f"Up/down odds unavailable: {exc}")
            return None

    # -- training -----------------------------------------------------------

    def _training_matrix(self, df, extra_specs=None):
        features = build_features(df, extra_specs)
        target = np.log(df["close"].shift(-1) / df["close"]).rename("y")
        data = features.join(target).dropna()
        return data[feature_columns(extra_specs)].to_numpy(dtype=float), data["y"].to_numpy(dtype=float)

    def _evaluate_holdout(self, name, X, y):
        """Fit on the first part of the history and score on the last part."""
        split = int(len(X) * (1.0 - self.holdout_fraction))
        n_test = len(X) - split
        if split < MIN_HOLDOUT_TRAIN or n_test < MIN_HOLDOUT_TEST:
            return self._no_holdout(y)

        try:
            model = MODEL_BUILDERS[name](random_state=self.random_state).fit(X[:split], y[:split])
        except ValueError as exc:
            logger.warning("%s holdout fit skipped: %s", name, exc)
            return self._no_holdout(y)

        pred = model.predict(X[split:])
        actual = y[split:]
        mae = float(np.mean(np.abs(pred - actual)))
        naive = float(np.mean(np.abs(actual)))  # zero-change baseline
        skill = float(1.0 - mae / naive) if naive > 0 else None
        return {
            "holdout_mae": mae,
            "naive_mae": naive,
            "skill": skill,
            "residual_std": float(np.std(actual - pred)),
        }

    @staticmethod
    def _no_holdout(y):
        return {"holdout_mae": None, "naive_mae": None, "skill": None,
                "residual_std": float(np.std(y))}

    def _choose_model(self, scores):
        """Highest holdout skill wins. Falls back to the default model if no skill is known."""
        ranked = [(s["skill"], name) for name, s in scores.items() if s["skill"] is not None]
        if ranked:
            return max(ranked)[1]
        return DEFAULT_MODEL if DEFAULT_MODEL in scores else next(iter(scores))

    # -- recursive rollout --------------------------------------------------

    def _recursive_forecast(self, df, model, extra_specs=None):
        window = df.iloc[-self.window:].copy()
        recent_range = float(
            ((window["high"] - window["low"]) / window["close"]).iloc[-RECENT_BARS:].mean()
        )
        half_range = recent_range / 2.0
        recent_volume = float(window["volume"].iloc[-24:].mean())
        has_flow = all(c in window.columns for c in
                       ("quote_volume", "trades", "taker_buy_base", "taker_buy_quote"))
        recent_trades = float(window["trades"].iloc[-24:].mean()) if has_flow else np.nan

        last_ts = window.index[-1]
        step = pd.Timedelta(hours=BAR_HOURS)
        timestamps, prices = [], []

        for k in range(1, self.horizon + 1):
            feats = build_features(window, extra_specs).iloc[-1]
            x = feats[feature_columns(extra_specs)].to_numpy(dtype=float).reshape(1, -1)
            if not np.isfinite(x).all():
                raise ValueError("insufficient history to build features for rollout")

            predicted_return = float(model.predict(x)[0])
            prev_close = float(window["close"].iloc[-1])
            new_close = prev_close * np.exp(predicted_return)

            ts = last_ts + k * step
            upper_wick = max(prev_close, new_close) * (1.0 + half_range)
            lower_wick = min(prev_close, new_close) * (1.0 - half_range)
            fields = {
                "open": [prev_close],
                "high": [upper_wick],
                "low": [lower_wick],
                "close": [new_close],
                "volume": [recent_volume],
            }
            if has_flow:
                # Future order flow is unknown, so predicted bars carry neutral flow:
                # buyers and sellers equal, typical trade count.
                fields["quote_volume"] = [recent_volume * new_close]
                fields["trades"] = [recent_trades]
                fields["taker_buy_base"] = [0.5 * recent_volume]
                fields["taker_buy_quote"] = [0.5 * recent_volume * new_close]
            bar = pd.DataFrame(fields, index=pd.DatetimeIndex([ts]))
            window = pd.concat([window, bar]).iloc[-self.window:]

            timestamps.append(ts)
            prices.append(new_close)

        return timestamps, np.asarray(prices, dtype=float)

    # -- output -------------------------------------------------------------

    def _build_output(self, df, symbol, timestamps, prices, metrics, trained_rows,
                      source, chosen, scores):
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
            "timestamp": df.index[-CHART_HISTORY_BARS:],
            "close": df["close"].to_numpy()[-CHART_HISTORY_BARS:],
        })

        warnings = []
        if metrics["skill"] is not None and metrics["skill"] <= 0:
            warnings.append("Best model does not beat the zero-change baseline on holdout data.")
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
            "model": chosen,
            "model_label": MODEL_LABELS.get(chosen, chosen),
            "model_skills": {name: s["skill"] for name, s in scores.items()},
        }
        return out
