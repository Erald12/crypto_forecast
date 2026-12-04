# Crypto Prediction

A mobile dashboard that forecasts the next 7 days of prices for any Binance spot
ticker (BTCUSDT, ETHUSDT, BNBUSDT and so on), built with Kivy and packaged as an
Android APK.

Crypto Prediction by Erald. Powered by Random Forest, Extra Trees and Gradient Boost.

> **Disclaimer.** This app is an educational and statistical tool. Its forecasts
> are model estimates, not financial advice. Crypto prices are volatile, and
> forecasts several days ahead have limited accuracy. Do not make investment
> decisions based only on this app.

---

## Features

- **Opens on forecasts, not a form:** the app loads your last coins on launch and
  shows a **Today's read** summary plus one card per coin, each with a one-line
  verdict (for example "Leaning up this week") and an up/down odds bar.
- **Any ticker:** tap **+** next to the coin selector, type one or more Binance spot
  tickers (for example `BTCUSDT ETHUSDT SOLUSDT`, up to 5), then tap
  **Apply & Forecast**. Your tickers are remembered between launches.
  Switch between coins with the segmented control.
- **Date range:** the **From** and **To** fields choose which history is used,
  as `YYYY-MM` or `YYYY-MM-DD`. Leave **To** blank for the latest data. The
  default is the last 24 months. A **To** date in the past shows what the
  forecast would have been at that date.
- **7-day forecast:** 42 steps of 4 hours (168 hours) ahead, with predicted prices,
  a 95% uncertainty band, and the projected % change.
- **Three models compared on every refresh:**
  - Gradient boosting
  - Random forest
  - Extra trees

  The model with the highest holdout skill is chosen for each coin. The detail
  screen shows which model was chosen, and every model's skill.
- **Up/down odds:** the chance that the close is above the latest close after
  4 hours, 1 day and 7 days, for example "Up 54% / Down 46%". The numbers are
  calibrated and checked on data the models never saw. They are coloured only
  when the edge over the base rate is clear; otherwise the app says the call is
  close to a coin flip. The detail screen also shows the typical move
  (about 2 in 3 times) for each horizon.
- **Interactive chart:** the price history and the projection on one chart.
  Drag to pan, pinch to zoom, or use the + / − and Reset buttons.
- **Claude feature assistant (optional):** paste an Anthropic API key in the customize
  panel (tap **+** or "tap to change") and Claude recommends extra model features. See the
  section below.
- **Offline-friendly:** downloaded months are kept on the device for good. If the
  network is unavailable, the app shows the last good data with a warning.
- **Error screen:** startup and refresh errors show the full traceback, with a
  Copy button, and are saved to `error.log`.

---

## How it works

For each coin, on every refresh:

1. **Fetch.** The 4-hour candles come from Binance. Every complete month in
   the chosen range is downloaded from
   `data.binance.vision/data/spot/monthly/klines/<TICKER>/4h/` and kept on the
   device (time, OHLCV, and the order-flow columns: quote volume, trade count,
   taker buy volume). The newest candles, from the end of the last monthly file
   to now, are read from Binance's public market-data API, which has the same
   columns. The candle that is still forming is dropped.

   Optionally (`USE_TRADINGVIEW = True` in `app/data/fetcher.py`) the newest
   candles come from TradingView's BINANCE chart through `tvdatafeed`, lined up
   with the monthly candles on closing price. TradingView has no order flow, so
   those bars get neutral flow features; with the default (`False`) the order
   flow is available up to the latest bar.
2. **Clean.** Duplicates and bad values are removed, and only short gaps are
   filled.
3. **Engineer features.** No moving averages, RSI, momentum or ATR. The
   features describe what the market is doing in each bar: recent returns,
   taker buy share and net flow, trade count and trade size, the close against
   the bar's VWAP, candle shape (close location and wick lengths),
   Garman-Klass volatility, the volume shock, and cyclical hour and
   day-of-week. Each feature uses only data available at its bar, so there is
   no look-ahead. Predicted bars in the 7-day rollout carry neutral order flow,
   so those features inform the first steps and fade to neutral after.
4. **Compare models.** Each model is trained on the first 85% of the history and
   tested on the last 15%. Skill is measured against a zero-change baseline.
5. **Forecast.** The chosen model is retrained on all the data and rolled forward
   42 steps. Each step predicts the next 4-hour log return.

6. **Up/down odds** (`app/forecasting/direction.py`), separate from the price
   path above:
   - One model per horizon (1, 6 and 42 bars), trained directly on that
     horizon's label (close above the latest close, or not). One-step
     probabilities are not chained, because the errors compound.
   - Logistic regression, gradient boosting and random forest classifiers are
     scored with walk-forward validation. The last 40% of the history is cut
     into up to 4 consecutive test windows, and each window is predicted by a
     model trained only on earlier bars. The last h bars before a window are
     left out of training, because their labels reach into the window.
   - Bars that moved less than 0.3 of recent volatility are skipped while
     training, since their label is mostly noise. Scoring still uses every bar.
   - Probabilities are calibrated (none, Platt or isotonic, whichever scores
     best). Each test window is calibrated by a calibrator fitted on the other
     windows, so no bar is calibrated on itself.
   - Scores are compared with a base-rate baseline: log loss, Brier score, AUC,
     accuracy, a reliability table, and the spread across windows.
   - An edge is called clear only when it beats the base rate on log loss, the
     AUC is more than 2 standard errors above 0.5 (counting overlapping labels
     as fewer independent bars), and it holds in at least 3 of 4 windows.
   - The model with the best calibrated log loss is retrained on all the data
     and predicts the latest bar.

All the models are written in NumPy, because scikit-learn cannot be built for
Android.

---

## Claude feature assistant (optional)

The app works fully without it. Open the customize panel (tap **+** or the "tap to change"
line). Below the tickers and dates there is a **Claude API key** field and a
**Claude: ON/OFF** switch:

1. Paste an Anthropic API key. Typing a key switches Claude on. (The key is kept
   unencrypted in the app's private storage; use a key with a spend limit. It is only sent
   to `api.anthropic.com`.)
2. Tap **Apply & Forecast** (or Refresh). Claude gets the ticker, the names of the current
   features and the model scores (no prices) and recommends up to 6 extra input features.
   They are saved, so later refreshes do not call Claude again.
3. The models are trained on the built-in features and again with Claude's, on the same
   rows. Claude's features are kept only if they raise holdout skill by 0.005 or more;
   otherwise the built-in set is used. The status line under the title says which happened.

To get fresh recommendations, turn the switch OFF, then ON, and tap Apply & Forecast, or
paste a key again. Leave the key field blank to keep the saved key.

Claude does not write code for the app. It picks from a fixed catalog in
`app/forecasting/feature_catalog.py` (kind plus window length, for example
`ret_sum` over 12 bars), and anything outside the catalog is dropped. Every feature
uses only data up to the close of each bar, so there is no look-ahead. The model name
is `CLAUDE_MODEL` in `app/config.py`.

Choosing the better of two feature sets on the same holdout is a small form of
selection on that holdout, so treat a gain of a few thousandths as noise.

---

## Project structure

```
crypto_forecast/
├── main.py                       App entry point, navigation, refresh and error handling
├── buildozer.spec                Android build settings (API 35, arm64-v8a, icon, presplash)
├── requirements.txt              Desktop dependencies for running on Windows or Linux
├── data/
│   ├── icon.png                  App icon (512x512)
│   └── presplash.png             Splash screen (1080x1920)
├── tools/
│   └── build_binance_4h.py       Optional: build one CSV of 4h history (monthly zips + TradingView)
├── tests/
│   ├── test_fetcher.py           Data loader tests with fake Binance responses
│   ├── test_features.py          Feature tests (no look-ahead, neutral flow) and forecast runs
│   └── test_direction.py         Classifier, calibration, embargo and up/down odds tests
├── app/
│   ├── config.py                 Default tickers, ticker limit, forecast steps, colours
│   ├── data/
│   │   ├── fetcher.py            Binance monthly zips + recent candles (API or TradingView), cache
│   │   └── cleaner.py            OHLCV cleaning and gap handling
│   ├── forecasting/
│   │   ├── features.py           Order-flow and candle features
│   │   ├── forecaster.py         Model comparison, selection, and 7-day rollout
│   │   ├── direction.py          Up/down odds: labels, walk-forward checks, calibration
│   │   ├── classifiers.py        NumPy classifiers, calibrators and scoring metrics
│   │   ├── gradient_boosting.py  Gradient boosting (NumPy)
│   │   ├── random_forest.py      Random forest (NumPy)
│   │   ├── extra_trees.py        Extra trees (NumPy)
│   │   └── trees.py              Shared tree code for the ensembles
│   └── ui/
│       ├── odds.py               Odds text and one-line verdicts (no Kivy)
│       ├── layout.py             Theme, buttons, tags, text helpers, formatting
│       ├── motion.py             Shimmer placeholders, count-up and fade-in
│       ├── components/
│       │   ├── asset_selector.py Segmented BTC / ETH / BNB selector
│       │   ├── forecast_card.py  Coin cards (verdict, odds bar, skeleton), sparkline, tiles
│       │   ├── forecast_chart.py Interactive chart and chart panel
│       │   └── odds_bar.py       Animated up/down odds bar
│       └── screens/
│           ├── dashboard_screen.py    Main screen
│           ├── asset_detail_screen.py Per-coin details and model check
│           └── chart_screen.py        Full-screen zoomable chart
├── .github/workflows/
│   └── build-apk.yml             GitHub Actions workflow that builds the APK
└── .gitignore
```

---

## Run on Windows (for testing)

Python 3.11 is recommended.

```powershell
cd D:\PythonProject\crypto_forecast
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The window is desktop-sized, so it won't match the phone exactly. Use the
+ / − buttons on the chart screen to zoom, since pinch needs a touch screen.

---

## Build the Android APK

The APK is built in GitHub Actions. You don't need Linux or Android Studio.

### 1. Push the project to GitHub

```powershell
git add .
git commit -m "Update app"
git push
```

### 2. Run the workflow

1. Open the repository on GitHub and click **Actions**.
2. Click **Build Android APK**, then **Run workflow**.
3. Choose `debug` (or `release`, if you have set up signing) and run it.
4. When the run finishes, download the `crypto-forecast-debug-arm64-v8a`
   artifact from the bottom of the run page. It's a zip containing the `.apk`.

The first build compiles Python, Kivy, NumPy, and pandas for Android and can take
more than an hour. The workflow caches the Android SDK and the compiled
dependencies, so later builds are much faster as long as `buildozer.spec` hasn't
changed.

### 3. Install on the phone

1. Copy the `.apk` to the phone, or open it from a file manager.
2. If Android asks, allow installs from that app under
   **Settings → Apps → Special app access → Install unknown apps**.
3. Tap **Install**, then **Open**.

### Release builds (optional)

To produce a signed release APK, add these repository secrets under
**Settings → Secrets and variables → Actions**:

| Secret | Contents |
|---|---|
| `ANDROID_KEYSTORE_B64` | Your keystore file, base64-encoded |
| `ANDROID_KEYSTORE_PASSWORD` | Keystore password |
| `ANDROID_KEY_ALIAS` | Key alias |
| `ANDROID_KEY_PASSWORD` | Key password |

Keep the keystore and its passwords safe. If you lose them, you can't update the
app with the same signature.

---

## Configuration

Edit `app/config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `ASSETS` | `BTCUSDT`, `ETHUSDT`, `BNBUSDT` | Tickers loaded at startup |
| `MAX_TICKERS` | `5` | Most tickers one load accepts |
| `INTERVAL` | `4h` | Bar size for modelling |
| `FORECAST_STEPS` | `42` | Steps ahead (42 × 4h = 7 days) |
| `BG_COLOR` | dark navy | Window background |

Other tunable values:

- **Default history:** `DEFAULT_HISTORY_MONTHS` in `app/data/fetcher.py` (24 months),
  used when **From** is blank.
- **Recent-candle cache:** `TAIL_TTL_SECONDS` in `app/data/fetcher.py` (30 minutes).
  Downloaded months never expire.
- **Model size:** `n_estimators` and `max_depth` in `random_forest.py`,
  `extra_trees.py`, and `gradient_boosting.py`. Smaller values refresh faster.
- **Up/down odds:** `HORIZONS` (4h, 1 day, 7 days), `DEADZONE_K` (0.3),
  `MAX_FOLDS` (4) and `EVAL_FRACTION` (0.4) in `app/forecasting/direction.py`.
  Fewer folds make the odds faster to compute. Pass `direction=False` to
  `Forecaster` to turn them off.
- **Holdout fraction:** `holdout_fraction` in `app/forecasting/forecaster.py`.

---

## Troubleshooting

**The app closes on startup.** Open `error.log` in the app's private storage, or
check the "Startup failed" screen, which shows the full traceback.

**A ticker says "no forecast yet" or shows a data error.** The message under the
title says what is wrong with the Tickers, From or To fields. Otherwise Binance
may be unreachable. The app keeps the last cached data when it can. Try again in
a few minutes. A ticker that is new, or a very short date range, may have fewer
than the 200 bars the models need. Choose an earlier **From** date.

**"was not found on Binance spot".** Check the ticker. It must be the Binance
spot symbol, such as `BTCUSDT`, not `BTC-USD`.

**Up/down odds say "needs about N usable 4h bars".** Walk-forward checks need
more history than the price forecast. Choose an earlier **From** date (a year or
more works well).

**The first load is slow.** The first load of a ticker downloads one file per
month and trains three price models and, for the odds, three classifiers per horizon on
the phone. Later loads reuse the downloaded
months. A longer date range means more bars, so training takes longer.

**The GitHub build fails.** Open the failed step and copy the first line
containing `ERROR`, `Command failed`, or `Traceback`. Changes to `buildozer.spec`
invalidate the build cache, so the next build will be a full one.

---

## Limitations

- Forecasts are recursive. Each step is built on the previous predicted bar, so
  errors accumulate, and the band widens further into the future.
- Trees can't predict returns larger than those seen in training. This limits
  forecasts during sharp rallies or crashes.
- Prices are shown with a `$` sign even for pairs not quoted in a dollar
  currency, such as `ETHBTC`.
- Binance publishes each monthly file a few days after the month ends. Until
  then, and for the current month, the recent candles come from the API.
- The up/down odds are close to 50% most of the time, and that is expected.
  A hit rate of 52 to 55% on 4h bars is a good result, and it fades at longer
  horizons. A 7-day call uses heavily overlapping labels, so very few
  independent bars back it, and the app will rarely call that edge clear.
- Choosing the best of three classifiers on the same test windows is slightly
  optimistic. Costs, spread and funding can remove a small edge, so a 53% hit
  rate is thin for trading.
- Holdout skill is measured on the last 15% of history only. A model that looks
  best on that period may not stay best.

---

## Acknowledgements

Built with [Kivy](https://kivy.org), [NumPy](https://numpy.org),
[pandas](https://pandas.pydata.org), [Requests](https://requests.readthedocs.io),
and [Buildozer](https://buildozer.readthedocs.io) with
[python-for-android](https://python-for-android.readthedocs.io).
