"""
7-day price forecaster for 4h bars.

Three models are compared on the same chronological holdout:
  * gradient boosting
  * random forest
  * extra trees

The model with the highest holdout skill is chosen and refitted on all data for
the forecast. Skill is measured against a zero-change baseline.

Features: the built-in set is only the up/down flag (close minus open above 0) and the
close price, for the current bar and 5 bars back. Claude adds more (see below).

Claude as feature advisor (optional, needs an `advisor` callable):
  * Round 0 trains every model on the built-in features and scores them on a
    validation block (the 15% before the final holdout).
  * Each round, Claude sees all the model scores and what was tried, and either
    adds extra features from feature_catalog.py or says stop. The models are
    trained again on the bigger set. A set is accepted only if the best model's
    skill rises by AI_MIN_GAIN; otherwise it is rolled back and Claude is told.
  * At most `max_rounds` rounds run, and the loop ends early when Claude stops.
  * The final holdout (the last 15%) was not used to choose anything. The
    Claude features are kept only if they also beat the built-in set there.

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

from app import config
from app.ai.claude_client import build_context
from app.data.cleaner import clean_ohlcv
from app.forecasting.extra_trees import ExtraTreesModel
from app.forecasting.direction import DirectionForecaster
from app.forecasting.feature_catalog import MAX_EXTRA, MAX_WARMUP, normalize_specs
from app.forecasting.features import build_features, feature_columns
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
AI_MIN_GAIN = 0.005         # skill a Claude feature set must add to be accepted or kept
MIN_SEARCH_ROWS = 300       # usable rows needed to test extra features (validation + holdout)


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
                 model_names=None, direction=True, max_rounds=None):
        self.horizon = int(horizon_steps)
        self.max_rounds = int(config.CLAUDE_MAX_ROUNDS if max_rounds is None else max_rounds)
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

    def forecast(self, history, symbol="ASSET", extra_specs=None, advisor=None):
        """
        extra_specs: feature_catalog specs saved from an earlier run (a warm start).
        advisor:     optional callable advisor(context) -> {"add": [...], "stop": bool,
                     "reason": str} (app.ai.claude_client.ClaudeAdvisor). While it is given,
                     Claude decides round by round which extra features to add.

        Extra features are used only if they also raise skill by AI_MIN_GAIN on a holdout
        that was not used to choose them. The outcome is reported in out.attrs["ai_features"]
        (None when neither extra_specs nor advisor was given).
        """
        df = clean_ohlcv(history)
        if len(df) < self.min_rows:
            raise ValueError(f"{symbol}: need at least {self.min_rows} 4h bars, got {len(df)}")

        start_specs = normalize_specs(extra_specs)
        searching = advisor is not None or bool(start_specs)
        note = None
        # With extra features in play every candidate set must train on the same rows,
        # so the longest possible warm-up is skipped for all of them.
        X_base, y = self._training_matrix(df, None, MAX_WARMUP if searching else 0)
        if searching and len(X_base) < MIN_SEARCH_ROWS:
            searching, note = False, "Not enough history to test extra features."
            X_base, y = self._training_matrix(df, None, 0)
        if len(X_base) < self.min_rows // 2:
            raise ValueError(f"{symbol}: only {len(X_base)} usable training rows after feature warm-up")

        active, ai_report, X = [], None, X_base
        if searching:
            active, ai_report, X, scores, chosen = self._choose_features(
                df, symbol, X_base, y, start_specs, advisor)
        else:
            scores = self._score_models(X_base, y, self._outer_split(len(y)), len(y))
            chosen = self._choose_model(scores)
            if note:
                ai_report = {"specs": [], "kept": False, "note": note, "rounds": [],
                             "searched": False, "error": None, "base_skill": None,
                             "with_skill": None, "stop_reason": None}

        model = MODEL_BUILDERS[chosen](random_state=self.random_state).fit(X, y)
        timestamps, prices = self._recursive_forecast(df, model, active)

        out = self._build_output(
            df, symbol, timestamps, prices, scores[chosen], len(X),
            history.attrs.get("data_source", "unknown"), chosen, scores,
        )
        out.attrs["ai_features"] = ai_report
        out.attrs["direction"] = self._direction(df, out.attrs["warnings"], active)
        return out

    # -- Claude feature search ----------------------------------------------

    def _choose_features(self, df, symbol, X_base, y, start_specs, advisor):
        """
        Let the advisor grow the feature set, then confirm on the final holdout.

        Returns (active_specs, report, X, scores, chosen_model) for the feature set to use.
        """
        n = len(y)
        outer_train = self._outer_split(n)
        inner_train = int(n * (1.0 - 2.0 * self.holdout_fraction))
        matrices = {(): X_base}

        def matrix(specs):
            key = tuple(sp["name"] for sp in specs)
            if key not in matrices:
                matrices[key] = self._training_matrix(df, specs, MAX_WARMUP)[0]
            return matrices[key]

        def inner_score(specs):
            sc = self._score_models(matrix(specs), y, inner_train, outer_train)
            return sc, self._best_skill(sc)

        rounds, current = [], list(start_specs)
        error = stop_reason = None
        searched = False

        if advisor is not None:
            base_sc, best = inner_score([])
            rounds.append(self._record(0, [], [], base_sc, best, "baseline"))
            current, rejected = [], set()

            def consider(candidate, added, tag):
                nonlocal best, current
                sc, skill = inner_score(candidate)
                ok = skill is not None and (best is None or skill > best + AI_MIN_GAIN)
                rounds.append(self._record(len(rounds), [sp["name"] for sp in candidate],
                                           added, sc, skill, tag if ok else "rejected"))
                if ok:
                    best, current = skill, list(candidate)
                else:
                    rejected.update(added)

            if best is None:
                stop_reason = "Not enough history to compare feature sets."
            else:
                if start_specs:
                    consider(start_specs, [sp["name"] for sp in start_specs], "accepted (saved)")
                for used in range(self.max_rounds):
                    if len(current) >= MAX_EXTRA:
                        stop_reason = "Feature limit reached."
                        break
                    context = build_context(symbol, rounds, self.max_rounds - used, current)
                    try:
                        reply = advisor(context)
                    except Exception as exc:        # a failed call must not block the forecast
                        logger.warning("feature advisor failed: %s", exc)
                        error = str(exc) or exc.__class__.__name__
                        break
                    stop_reason = reply.get("reason") or None
                    taken = {sp["name"] for sp in current} | rejected
                    fresh = [sp for sp in normalize_specs(reply.get("add")) if sp["name"] not in taken]
                    fresh = fresh[:MAX_EXTRA - len(current)]
                    if reply.get("stop") or not fresh:
                        break
                    consider(current + fresh, [sp["name"] for sp in fresh], "accepted")
                searched = error is None

        # Final check on the holdout that no choice above was based on.
        base_sc = self._score_models(X_base, y, outer_train, n)
        base_choice = self._choose_model(base_sc)
        base_skill = base_sc[base_choice]["skill"]
        report = {"specs": current, "kept": False, "rounds": rounds, "searched": searched,
                  "error": error, "stop_reason": stop_reason, "note": None,
                  "base_skill": base_skill, "with_skill": None}
        if not current:
            return [], report, X_base, base_sc, base_choice

        X_ext = matrix(current)
        ext_sc = self._score_models(X_ext, y, outer_train, n)
        ext_choice = self._choose_model(ext_sc)
        ext_skill = ext_sc[ext_choice]["skill"]
        report["with_skill"] = ext_skill
        if ext_skill is not None and (base_skill is None or ext_skill > base_skill + AI_MIN_GAIN):
            report["kept"] = True
            return current, report, X_ext, ext_sc, ext_choice
        return [], report, X_base, base_sc, base_choice

    @staticmethod
    def _record(number, features, added, scores, best_skill, outcome):
        """One line of the search log. It is also what Claude is shown (no prices)."""
        def r(value):
            return None if value is None else round(float(value), 4)
        return {"round": number, "features": list(features), "added": list(added),
                "skill_by_model": {name: r(sc["skill"]) for name, sc in scores.items()},
                "best_skill": r(best_skill), "outcome": outcome}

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

    def _training_matrix(self, df, extra_specs=None, skip=0):
        """Feature rows and next-bar log returns. skip drops that many warm-up rows first."""
        features = build_features(df, extra_specs).iloc[skip:]
        target = np.log(df["close"].shift(-1) / df["close"]).rename("y")
        data = features.join(target).dropna()
        return data[feature_columns(extra_specs)].to_numpy(dtype=float), data["y"].to_numpy(dtype=float)

    def _outer_split(self, n):
        """First row of the final holdout."""
        return int(n * (1.0 - self.holdout_fraction))

    def _score_models(self, X, y, train_end, test_end):
        return {name: self._evaluate_range(name, X, y, train_end, test_end)
                for name in self.model_names}

    def _best_skill(self, scores):
        return scores[self._choose_model(scores)]["skill"]

    def _evaluate_holdout(self, name, X, y):
        """Fit on the first part of the history and score on the last part."""
        return self._evaluate_range(name, X, y, self._outer_split(len(X)), len(X))

    def _evaluate_range(self, name, X, y, train_end, test_end):
        """Fit on rows [0, train_end) and score on rows [train_end, test_end)."""
        n_test = test_end - train_end
        if train_end < MIN_HOLDOUT_TRAIN or n_test < MIN_HOLDOUT_TEST:
            return self._no_holdout(y)

        try:
            model = MODEL_BUILDERS[name](random_state=self.random_state).fit(X[:train_end], y[:train_end])
        except ValueError as exc:
            logger.warning("%s holdout fit skipped: %s", name, exc)
            return self._no_holdout(y)

        pred = model.predict(X[train_end:test_end])
        actual = y[train_end:test_end]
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
