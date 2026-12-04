"""
Claude as the feature advisor during training.

The forecaster trains several models on the current feature set, then asks Claude
what to add. Claude sees how every model scored, which feature sets were already
tried and whether each one was accepted or rejected, and replies with either more
features to add or "stop". The forecaster trains again and the loop repeats for a
few rounds (see forecaster.py).

Only a short summary leaves the phone: the ticker, feature names and model scores.
No prices and no account details are sent, and the API key is sent only to
api.anthropic.com in the x-api-key header.

Claude replies with JSON that picks entries from the feature catalog. Its reply is
treated as untrusted: normalize_specs() drops anything that is not in the catalog.
"""

import json

import requests

from app import config
from app.forecasting.feature_catalog import MAX_EXTRA, describe_catalog, normalize_specs
from app.forecasting.features import FEATURE_COLUMNS

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class ClaudeError(Exception):
    """A problem with the request that the user can read, such as a rejected key."""


def _system_prompt():
    return (
        "You are the feature advisor inside a small crypto price model that trains on a phone. "
        "The model predicts the next 4-hour log return of a Binance pair from 4-hour candles. "
        "Its built-in inputs are only two things, for the current bar and the 5 bars before it: "
        "an up flag (1 if close minus open is positive, else 0) and the raw close price. "
        "Several models (gradient boosting, random forest, extra trees) are trained and scored "
        "on data they did not train on. Skill is 1 minus model error over zero-change error, so "
        "values near or below 0 mean no edge.\n\n"
        "Each round you see the scores so far and decide which extra features to add. You cannot "
        "write code. Choose only from this catalog, as a kind and an integer window in bars:\n"
        f"{describe_catalog()}\n\n"
        f"The feature set may hold at most {MAX_EXTRA} extra features in total. A feature set "
        "that does not raise the best skill enough is rejected and rolled back, so do not repeat "
        "a kind and window that was already rejected. Raw close prices are not stationary, so "
        "scale-free features such as returns, volatility, range position and order flow are "
        "usually worth trying. Add features that carry information the current set lacks, and "
        "prefer a few well-chosen ones over many similar ones. If you think further changes are "
        "unlikely to help, stop.\n\n"
        "Reply with JSON only, no other text, in this shape:\n"
        '{"add": [{"kind": "ret_sum", "window": 12, "why": "short reason"}], '
        '"stop": false, "reason": "one short sentence"}'
    )


def build_context(symbol, rounds, rounds_left, current_extra=None):
    """
    The short summary sent to Claude.

    rounds is the list of what was tried so far, each entry holding "features" (names of
    extra features in that set), "skill_by_model", "best_skill" and "outcome".
    """
    return {
        "asset": symbol,
        "bar_size": "4h",
        "built_in_features": list(FEATURE_COLUMNS),
        "current_extra_features": [s["name"] for s in (current_extra or [])],
        "max_extra_features": MAX_EXTRA,
        "rounds_so_far": list(rounds),
        "rounds_left": int(rounds_left),
    }


def propose_features(api_key, context, model=None, timeout=None):
    """
    Ask Claude what to do next.

    Returns {"add": [validated specs], "stop": bool, "reason": str}. Raises ClaudeError
    with a readable message when the request fails or the reply cannot be used.
    """
    body = {
        "model": model or config.CLAUDE_MODEL,
        "max_tokens": 800,
        "system": _system_prompt(),
        "messages": [{"role": "user", "content": json.dumps(context)}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": API_VERSION,
        "content-type": "application/json",
    }
    try:
        response = requests.post(API_URL, headers=headers, json=body,
                                 timeout=timeout or config.CLAUDE_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise ClaudeError(f"Could not reach Claude: {exc.__class__.__name__}. "
                          "Check the internet connection.") from exc

    if response.status_code != 200:
        raise ClaudeError(_http_message(response))

    try:
        payload = response.json()
        text = "".join(block.get("text", "") for block in payload.get("content", [])
                       if block.get("type") == "text")
    except ValueError as exc:
        raise ClaudeError("Claude sent a reply the app could not read.") from exc

    data = _parse_reply(text)
    if data is None:
        raise ClaudeError("Claude sent a reply the app could not read.")
    add = normalize_specs(data.get("add"))
    reason = " ".join(str(data.get("reason", "")).split())[:200]
    return {"add": add, "stop": bool(data.get("stop")) or not add, "reason": reason}


class ClaudeAdvisor:
    """What the forecaster calls between training rounds: advisor(context) -> reply dict."""

    def __init__(self, api_key, model=None):
        self.api_key = api_key
        self.model = model

    def __call__(self, context):
        return propose_features(self.api_key, context, model=self.model)


def _parse_reply(text):
    """Pull the JSON object out of the reply, even if it came wrapped in a code fence."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _http_message(response):
    code = response.status_code
    try:
        detail = response.json().get("error", {}).get("message", "")
    except ValueError:
        detail = ""
    if code in (401, 403):
        return "Claude rejected the API key. Check it and save it again."
    if code == 404:
        return f"Claude model not found. Check CLAUDE_MODEL in app/config.py. {detail}".strip()
    if code == 429:
        return "Too many requests or no credit left on this key. Try again later."
    if code >= 500:
        return "Claude is temporarily unavailable. Try again in a minute."
    return f"Claude returned an error ({code}). {detail}".strip()
