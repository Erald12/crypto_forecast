"""
Text for the up/down odds. No Kivy imports, so it can be tested on its own.

Each helper takes one horizon result from DirectionForecaster.analyze(), or None.
"""

from app.forecasting.direction import HORIZON_LABELS, HORIZON_NAMES, HORIZONS

MIN_BIN_BARS = 20     # reliability bins with fewer bars say nothing


def horizon_result(direction, horizon):
    """The result dict for a horizon, or None if odds are missing or that horizon failed."""
    if not direction:
        return None
    result = (direction.get("horizons") or {}).get(horizon)
    if not result or "error" in result:
        return None
    return result


def side_and_pct(p_up):
    """(side, percent) of the more likely side: 0.54 -> ('Up', 54), 0.43 -> ('Down', 57)."""
    if p_up >= 0.5:
        return "Up", p_up * 100.0
    return "Down", (1.0 - p_up) * 100.0


def fmt_odds(result):
    """Short form for tiles: 'Up 54%'. '--' when there is no result."""
    if result is None:
        return "--"
    side, pct = side_and_pct(result["p_up"])
    return f"{side} {pct:.0f}%"


def fmt_odds_pair(result):
    """'Up 54% / Down 46%'."""
    if result is None:
        return "--"
    up = result["p_up"] * 100.0
    return f"Up {up:.0f}% / Down {100.0 - up:.0f}%"


def odds_direction(result):
    """+1 for a clear up call, -1 for a clear down call, 0 when the edge is not clear."""
    if result is None or not result.get("edge_clear"):
        return 0
    return 1 if result["p_up"] >= 0.5 else -1


def unavailable_reason(direction, horizon):
    """Why a horizon has no odds, for the detail screen."""
    if not direction:
        return "Up/down odds are not available for this forecast."
    result = (direction.get("horizons") or {}).get(horizon) or {}
    return result.get("error") or "Up/down odds are not available."


def _pct(value):
    return f"{value * 100:.1f}%"


def check_lines(result):
    """Plain-text lines describing how the odds were validated for one horizon."""
    lines = [
        f"Model: {result['model_label']}, calibration: {result['calibration']}. "
        f"Trained on {result['trained_rows']} bars; tested on {result['n_eval']} bars "
        f"in {result['n_folds']} walk-forward windows."
    ]

    acc, acc0 = result["accuracy"], result["baseline_accuracy"]
    fold_acc = result.get("fold_accuracy") or []
    spread = ""
    if len(fold_acc) > 1:
        spread = f" (windows {_pct(min(fold_acc))} to {_pct(max(fold_acc))})"
    lines.append(f"Accuracy {_pct(acc)}{spread}. Always guessing the usual side scores "
                 f"{_pct(acc0)}. Up bars were {_pct(result['base_rate'])} of the test bars.")

    lines.append(
        f"Log loss {result['log_loss']:.4f} against {result['baseline_log_loss']:.4f} for the "
        f"base rate ({result['ll_skill'] * 100:+.2f}%). Brier score {result['brier']:.4f} "
        f"against {result['baseline_brier']:.4f}. AUC {result['auc']:.3f} "
        f"(about {result['auc_se']:.3f} either way is noise)."
    )

    table = [r for r in (result.get("reliability") or []) if r["n"] >= MIN_BIN_BARS]
    if table:
        rows = [f"{r['mean_pred'] * 100:.0f}% said -> {r['actual'] * 100:.0f}% rose ({r['n']} bars)"
                for r in table]
        lines.append("Reliability: " + "; ".join(rows) + ".")
    return lines


def range_text(direction):
    """One line with the typical (1 sigma) move per horizon, or '' when unknown."""
    ranges = (direction or {}).get("vol_ranges") or {}
    parts = [f"{HORIZON_LABELS[h].lower()} +/-{ranges[h]['pct']:.1f}%"
             for h in HORIZONS if h in ranges]
    if not parts:
        return ""
    return "Typical move (about 2 in 3 times): " + ", ".join(parts) + "."


# -- one-line verdict --------------------------------------------------------

_HORIZON_PHRASE = {1: "over the next 4 hours", 6: "over the next day", 42: "this week"}


def _phrase(horizon):
    return _HORIZON_PHRASE.get(horizon) or f"over {HORIZON_NAMES.get(horizon, 'the horizon')}"


def verdict(direction):
    """
    One headline for a coin, taken from the longest horizon with a clear edge.
    If no horizon has a clear edge, it reports the longest one as too close to call.

    Returns a dict:
      tone      +1 clear up, -1 clear down, 0 no clear edge or no odds
      clear     True when tone is not 0
      headline  e.g. 'Leaning up this week' or 'Too close to call this week'
      detail    one short line on how far to trust it
      p_up      chance of up for the chosen horizon, or None
      horizon   the chosen horizon in bars, or None
    """
    results = {h: horizon_result(direction, h) for h in HORIZONS}
    available = [h for h in sorted(HORIZONS, reverse=True) if results[h] is not None]
    if not available:
        return {"tone": 0, "clear": False, "headline": "No odds yet",
                "detail": "Up/down odds are not available for this forecast.",
                "p_up": None, "horizon": None}

    chosen = next((h for h in available if results[h].get("edge_clear")), available[0])
    result = results[chosen]
    tone = odds_direction(result)
    if tone > 0:
        headline, detail = f"Leaning up {_phrase(chosen)}", "Edge held up on data the model never saw."
    elif tone < 0:
        headline, detail = f"Leaning down {_phrase(chosen)}", "Edge held up on data the model never saw."
    else:
        headline, detail = f"Too close to call {_phrase(chosen)}", "No reliable edge over a coin flip."
    return {"tone": tone, "clear": tone != 0, "headline": headline, "detail": detail,
            "p_up": float(result["p_up"]), "horizon": chosen}


def summary_text(verdicts):
    """'2 leaning up · 1 too close to call' for a list of verdict() dicts, or '' if empty."""
    verdicts = [v for v in verdicts if v is not None and v.get("p_up") is not None]
    if not verdicts:
        return ""
    up = sum(1 for v in verdicts if v["tone"] > 0)
    down = sum(1 for v in verdicts if v["tone"] < 0)
    flat = len(verdicts) - up - down
    parts = []
    if up:
        parts.append(f"{up} leaning up")
    if down:
        parts.append(f"{down} leaning down")
    if flat:
        parts.append(f"{flat} too close to call")
    return " \u00b7 ".join(parts)
