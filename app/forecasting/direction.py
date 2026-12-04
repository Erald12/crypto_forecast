"""
Up/down probabilities for 4h bars at three horizons.

Question answered for each horizon h (1, 6 and 42 bars = 4 hours, 1 day, 7 days):
"What is the chance the close h bars from now is above the latest close?"

Method:
  * One model per horizon, trained directly on that horizon's label. Chaining
    one-step probabilities over 42 steps is not done, because the errors compound.
  * Models: logistic regression, gradient boosting, random forest. Each is scored
    with walk-forward validation: the last part of the history is cut into
    consecutive test windows, and each window is predicted by a model trained only
    on bars before it. The last h bars before a window are left out of training
    (embargo), because their labels look into the window.
  * Tiny moves are noise. While training, bars whose move is smaller than
    deadzone_k times the recent one-bar volatility (scaled by sqrt(h)) are
    skipped. Scoring still uses every bar and the plain up/down label, so the
    reported probability means "close above the latest close".
  * Calibration: raw probabilities are mapped to calibrated ones (none, Platt or
    isotonic, whichever scores best). Every test window is calibrated by a
    calibrator fitted on the other windows, so no bar is calibrated on itself.
  * Metrics against a base-rate baseline: log loss, Brier score, AUC, accuracy,
    and a reliability table. The spread across windows is reported too.
  * An edge is called "clear" only when it beats the base rate on log loss, has an
    AUC well above 0.5 for the effective number of independent bars, and holds in
    most windows. Otherwise the app says the call is close to a coin flip.
  * The best model (by calibrated log loss) is refitted on all history and
    predicts the latest bar.

Output of DirectionForecaster.analyze(df):
  {"horizons": {h: result}, "vol_ranges": {h: {...}}, "deadzone_k": float}
  A horizon with too little history maps to {"horizon", "label", "error"}.
"""

import logging

import numpy as np

from app.forecasting.classifiers import (
    CALIBRATORS,
    CLASSIFIER_BUILDERS,
    CLASSIFIER_LABELS,
    accuracy,
    auc,
    brier,
    crossfit_calibrate,
    log_loss,
    reliability_table,
)
from app.forecasting.features import build_features

logger = logging.getLogger(__name__)

HORIZONS = (1, 6, 42)
HORIZON_LABELS = {1: "Next 4h", 6: "Next day", 42: "Next 7 days"}
HORIZON_NAMES = {1: "4 hours", 6: "1 day", 42: "7 days"}

DEADZONE_K = 0.3            # skip training bars that moved less than this many sigmas
VOL_WINDOW = 24             # bars used for the volatility that scales the dead zone
RANGE_WINDOW = 180          # bars used for the typical-move range
MIN_TRAIN_ROWS = 300        # smallest training set for any fold
MIN_FOLD_ROWS = 40          # smallest test window
MAX_FOLDS = 4
EVAL_FRACTION = 0.4         # share of rows used as walk-forward test windows
CALIBRATION_KINDS = ("none", "platt", "isotonic")
EDGE_Z = 2.0                # AUC must exceed 0.5 by this many standard errors
PROB_FLOOR, PROB_CEIL = 0.02, 0.98


class DirectionForecaster:
    def __init__(self, horizons=HORIZONS, model_names=None, deadzone_k=DEADZONE_K,
                 max_folds=MAX_FOLDS, eval_fraction=EVAL_FRACTION, random_state=42):
        self.horizons = tuple(int(h) for h in horizons)
        self.model_names = list(model_names) if model_names else list(CLASSIFIER_BUILDERS)
        unknown = [m for m in self.model_names if m not in CLASSIFIER_BUILDERS]
        if unknown:
            raise ValueError(f"unknown classifier(s): {unknown}")
        self.deadzone_k = float(deadzone_k)
        self.max_folds = int(max_folds)
        self.eval_fraction = float(eval_fraction)
        self.random_state = random_state

    # -- public ---------------------------------------------------------------

    def analyze(self, df, extra_specs=None):
        """
        Probabilities, validation metrics and typical-move ranges for a cleaned 4h frame.

        extra_specs adds the Claude-recommended feature columns (see feature_catalog).
        """
        features = build_features(df, extra_specs)
        latest = features.iloc[-1].to_numpy(dtype=float)
        if not np.isfinite(latest).all():
            raise ValueError("insufficient history to build features for the latest bar")

        horizons = {}
        for h in self.horizons:
            try:
                horizons[h] = self._analyze_horizon(df, features, latest, h)
            except ValueError as exc:
                logger.warning("direction horizon %s skipped: %s", h, exc)
                horizons[h] = {"horizon": h, "label": HORIZON_LABELS.get(h, f"{h} bars"),
                               "error": str(exc)}
        return {
            "horizons": horizons,
            "vol_ranges": self._vol_ranges(df),
            "deadzone_k": self.deadzone_k,
        }

    # -- data -----------------------------------------------------------------

    def _dataset(self, df, features, h):
        """Rows with features, the forward return over h bars and its dead-zone scale."""
        close = df["close"].astype(float)
        r1 = np.log(close).diff()
        cols = list(features.columns)
        data = features[cols].copy()
        data["fwd"] = np.log(close.shift(-h) / close)
        data["scale"] = r1.rolling(VOL_WINDOW).std() * np.sqrt(h)
        data = data.replace([np.inf, -np.inf], np.nan).dropna()

        X = data[cols].to_numpy(dtype=float)
        fwd = data["fwd"].to_numpy(dtype=float)
        y = (fwd > 0).astype(float)
        train_ok = np.abs(fwd) > self.deadzone_k * data["scale"].to_numpy(dtype=float)
        return X, y, train_ok

    # -- one horizon ----------------------------------------------------------

    def _analyze_horizon(self, df, features, latest, h):
        X, y, train_ok = self._dataset(df, features, h)
        n = len(X)
        folds = self._fold_edges(n)
        if folds is None:
            need = int(MIN_TRAIN_ROWS / (1.0 - self.eval_fraction)) + 2 * MIN_FOLD_ROWS
            raise ValueError(f"needs about {need} usable 4h bars, has {n}")

        scored = {}
        for name in self.model_names:
            oof = self._walk_forward(name, X, y, train_ok, folds, h)
            scored[name] = self._score(oof)
        best = min(scored, key=lambda name: scored[name]["log_loss"])
        result = scored[best]
        kind = result["calibration"]

        # Final model on all labelled history, calibrated like the winner's test windows.
        usable = np.where(train_ok)[0]
        if len(usable) < MIN_TRAIN_ROWS:
            raise ValueError("too few bars with a clear move to train on")
        model = CLASSIFIER_BUILDERS[best](random_state=self.random_state).fit(X[usable], y[usable])
        raw_latest = float(model.predict_proba(latest.reshape(1, -1))[0])
        calibrator = CALIBRATORS[kind]().fit(result["_raw"], result["_y"])
        p_up = float(np.clip(calibrator.transform(np.array([raw_latest]))[0],
                             PROB_FLOOR, PROB_CEIL))

        out = {k: v for k, v in result.items() if not k.startswith("_")}
        out.update({
            "horizon": h,
            "label": HORIZON_LABELS.get(h, f"{h} bars"),
            "p_up": p_up,
            "p_up_raw": raw_latest,
            "model": best,
            "model_label": CLASSIFIER_LABELS.get(best, best),
            "model_scores": {name: s["ll_skill"] for name, s in scored.items()},
            "trained_rows": int(len(usable)),
        })
        out["verdict"] = self._verdict(out)
        return out

    def _fold_edges(self, n):
        """Row boundaries of the walk-forward test windows, or None if there is too little data."""
        start = int(n * (1.0 - self.eval_fraction))
        if start < MIN_TRAIN_ROWS:
            return None
        k = min(self.max_folds, (n - start) // MIN_FOLD_ROWS)
        if k < 2:
            return None
        return np.linspace(start, n, k + 1).astype(int)

    def _walk_forward(self, name, X, y, train_ok, edges, h):
        """Out-of-sample raw probabilities from expanding-window fits with an h-bar embargo."""
        raw, labels, base, fold_ids = [], [], [], []
        for fold in range(len(edges) - 1):
            lo, hi = int(edges[fold]), int(edges[fold + 1])
            train_end = lo - h                       # labels of rows >= train_end reach into the window
            idx = np.where(train_ok[:train_end])[0]
            if len(idx) < MIN_TRAIN_ROWS:
                continue
            model = CLASSIFIER_BUILDERS[name](random_state=self.random_state).fit(X[idx], y[idx])
            raw.append(model.predict_proba(X[lo:hi]))
            labels.append(y[lo:hi])
            base.append(np.full(hi - lo, float(y[:train_end].mean())))
            fold_ids.append(np.full(hi - lo, fold))
        if len(raw) < 2:
            raise ValueError("not enough history for walk-forward validation")
        return {"raw": np.concatenate(raw), "y": np.concatenate(labels),
                "base": np.concatenate(base), "fold": np.concatenate(fold_ids), "h": h}

    # -- scoring --------------------------------------------------------------

    def _score(self, oof):
        raw, y, base, fold, h = oof["raw"], oof["y"], oof["base"], oof["fold"], oof["h"]

        best_kind, best_p, best_ll = None, None, np.inf
        for kind in CALIBRATION_KINDS:
            p = crossfit_calibrate(raw, y, fold, kind)
            ll = log_loss(p, y)
            if ll < best_ll - 1e-9:
                best_kind, best_p, best_ll = kind, p, ll
        p = best_p

        ll0 = log_loss(base, y)
        br, br0 = brier(p, y), brier(base, y)
        acc = accuracy(p, y)
        acc0 = accuracy(base, y)
        area = auc(p, y)

        fold_acc, fold_auc, fold_skill = [], [], []
        for f in np.unique(fold):
            m = fold == f
            fold_acc.append(accuracy(p[m], y[m]))
            fold_auc.append(auc(p[m], y[m]))
            l0 = log_loss(base[m], y[m])
            fold_skill.append(1.0 - log_loss(p[m], y[m]) / l0 if l0 > 0 else 0.0)

        n_eff = max(len(y) / float(h), 1.0)          # overlapping labels are not independent
        se_auc = float(np.sqrt(1.0 / (3.0 * n_eff)))
        ll_skill = 1.0 - best_ll / ll0 if ll0 > 0 else 0.0
        beating = int(sum(1 for s in fold_skill if s > 0))
        need = int(np.ceil(0.75 * len(fold_skill)))
        edge_clear = bool(ll_skill > 0 and area > 0.5 + EDGE_Z * se_auc and beating >= need)

        return {
            "calibration": best_kind,
            "n_eval": int(len(y)),
            "n_eff": float(n_eff),
            "n_folds": int(len(fold_skill)),
            "base_rate": float(y.mean()),
            "accuracy": acc, "baseline_accuracy": acc0,
            "log_loss": best_ll, "baseline_log_loss": ll0, "ll_skill": float(ll_skill),
            "brier": br, "baseline_brier": br0,
            "brier_skill": float(1.0 - br / br0) if br0 > 0 else 0.0,
            "auc": area, "auc_se": se_auc,
            "fold_accuracy": fold_acc, "fold_auc": fold_auc, "fold_ll_skill": fold_skill,
            "folds_beating_baseline": beating,
            "edge_clear": edge_clear,
            "reliability": reliability_table(p, y),
            "_raw": raw, "_y": y,
        }

    @staticmethod
    def _verdict(r):
        p = r["p_up"]
        if r["edge_clear"]:
            return (f"Edge over the base rate held in {r['folds_beating_baseline']} of "
                    f"{r['n_folds']} test windows.")
        if abs(p - 0.5) < 0.02:
            return "Close to 50/50. Not significantly better than a coin flip."
        return "Not significantly better than a coin flip on holdout data."

    # -- typical move -----------------------------------------------------------

    @staticmethod
    def _vol_ranges(df):
        """Typical (1 sigma) price range per horizon from recent one-bar volatility."""
        close = df["close"].astype(float)
        r1 = np.log(close).diff().iloc[-RANGE_WINDOW:].dropna()
        if len(r1) < 20:
            return {}
        sigma1 = float(r1.std())
        last = float(close.iloc[-1])
        ranges = {}
        for h in HORIZONS:
            s = sigma1 * np.sqrt(h)
            ranges[h] = {"sigma": float(s), "lower": last * float(np.exp(-s)),
                         "upper": last * float(np.exp(s)),
                         "pct": float(np.expm1(s) * 100.0)}
        return ranges
