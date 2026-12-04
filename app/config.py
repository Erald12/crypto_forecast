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

# Claude feature assistant (optional). The model is called only after the user enters an
# API key and taps "Ask Claude". Change CLAUDE_MODEL if you want a different model.
CLAUDE_MODEL = "claude-sonnet-5-5"
CLAUDE_TIMEOUT_SECONDS = 60
