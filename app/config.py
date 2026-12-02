"""
Application configuration.

Imported by main.py and the dashboard. It was missing from the project, which
makes the app crash at startup with ModuleNotFoundError.
"""

APP_NAME = "Crypto Forecast"

# Yahoo Finance tickers shown on the dashboard, in display order.
ASSETS = ["BTC-USD", "ETH-USD", "BNB-USD"]

# Bar size used for modelling and charts. 7 days = 42 bars of 4 hours.
INTERVAL = "4h"
FORECAST_STEPS = 42

# How much intraday history to request (Yahoo allows at most 730 days for 1h).
HISTORY_PERIOD = "730d"

# Dark background colour (RGBA, 0-1).
BG_COLOR = (0.05, 0.06, 0.08, 1)