"""
Application configuration.

Imported by main.py and the dashboard.
"""

APP_NAME = "Crypto Forecaster v1"

# Binance spot tickers loaded when the app starts. The Tickers field on the
# dashboard replaces these with whatever the user types.
ASSETS = ["BTCUSDT"]

# Most tickers one refresh will accept. Every ticker trains three models on the phone.
MAX_TICKERS = 5

# Bar size used for modelling and charts. 7 days = 42 bars of 4 hours.
INTERVAL = "4h"
FORECAST_STEPS = 42

# Dark background colour (RGBA, 0-1).
BG_COLOR = (0.05, 0.06, 0.08, 1)

# Claude feature advisor (optional). With an API key and the Claude switch on, Claude looks at
# the model scores during training and decides which extra features to add. Change
# CLAUDE_MODEL if you want a different model.
CLAUDE_MODEL = "claude-sonnet-5-5"
CLAUDE_TIMEOUT_SECONDS = 60

# Most rounds of "train, show Claude the scores, add features" per coin. Each round trains
# every model once more, so a higher number means a slower refresh and more API calls.
CLAUDE_MAX_ROUNDS = 3

# Claude's search is repeated for a coin after this many days. In between, the features it
# chose are reused and only checked, which makes no API call.
CLAUDE_RESEARCH_DAYS = 7
