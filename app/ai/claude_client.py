"""
Asks Claude which extra features might help the models.

Only a short summary leaves the phone: the ticker, the names of the current
features and the model scores. No prices and no account details are sent, and the
API key is sent only to api.anthropic.com in the x-api-key header.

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
        "You help improve a small crypto price model that runs on a phone. It predicts the "
        "next 4-hour log return from 4-hour Binance candles (open, high, low, close, volume, "
        "taker buy volume, trade count). You cannot write code. Choose extra input features "
        "only from this catalog, as a kind and an integer window in bars:\n"
        f"{describe_catalog()}\n\n"
        f"Recommend at most {MAX_EXTRA} features that add information the current features "
        "lack. Avoid features that repeat what the current features already measure. Reply "
        "with JSON only, no other text, in this shape:\n"
        '{"features": [{"kind": "ret_sum", "window": 12, "why": "short reason"}]}'
    )


def build_context(symbol, forecast=None, current_extra=None):
    """The short summary sent to Claude."""
    context = {
        "asset": symbol,
        "bar_size": "4h",
        "current_features": list(FEATURE_COLUMNS),
        "current_extra_features": [s["name"] for s in (current_extra or [])],
    }
    if forecast is not None:
        attrs = forecast.attrs
        context["best_model"] = attrs.get("model")
        context["holdout_skill_by_model"] = attrs.get("model_skills")
        context["note"] = ("skill is 1 minus model error over zero-change error; "
                           "values near or below 0 mean no edge")
    return context


def suggest_features(api_key, context, model=None, timeout=None):
    """Return a list of validated feature specs. Raises ClaudeError with a readable message."""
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

    specs = normalize_specs(_parse_features(text))
    if not specs:
        raise ClaudeError("Claude did not recommend any usable features. Try again.")
    return specs


def _parse_features(text):
    """Pull the JSON object out of the reply, even if it came wrapped in a code fence."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return []
    features = data.get("features") if isinstance(data, dict) else None
    return features if isinstance(features, list) else []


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
