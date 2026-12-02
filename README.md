# Crypto Prediction

A mobile dashboard that forecasts the next 7 days of prices for Bitcoin (BTC),
Ethereum (ETH), and BNB, built with Kivy and packaged as an Android APK.

Crypto Prediction by Erald. Powered by Random Forest, Extra Trees and Gradient Boost.

> **Disclaimer.** This app is an educational and statistical tool. Its forecasts
> are model estimates, not financial advice. Crypto prices are volatile, and
> forecasts several days ahead have limited accuracy. Do not make investment
> decisions based only on this app.

---

## Features

- **Three coins:** BTC, ETH, and BNB, selected with a segmented control.
- **7-day forecast:** 42 steps of 4 hours (168 hours) ahead, with predicted prices,
  a 95% uncertainty band, and the projected % change.
- **Three models compared on every refresh:**
  - Gradient boosting
  - Random forest
  - Extra trees

  The model with the highest holdout skill is chosen for each coin. The detail
  screen shows which model was chosen, and every model's skill.
- **Interactive chart:** the price history and the projection on one chart.
  Drag to pan, pinch to zoom, or use the + / − and Reset buttons.
- **Offline-friendly:** prices are cached on the device. If the network is
  unavailable, the app shows the last good data with a warning.
- **Error screen:** startup and refresh errors show the full traceback, with a
  Copy button, and are saved to `error.log`.

---

## How it works

For each coin, on every refresh:

1. **Fetch.** Price history is read from Yahoo Finance's public chart endpoint.
   The app tries 4-hour bars first. Yahoo usually doesn't offer those, so it
   falls back to 1-hour bars and resamples them to 4 hours. Results are cached
   for 3 hours.
2. **Clean.** Duplicates and bad values are removed, and only short gaps are
   filled.
3. **Engineer features.** Lagged returns, momentum, moving-average gaps,
   volatility, ATR, RSI, volume ratio, and cyclical hour and day-of-week features.
   Each feature uses only data available at its bar, so there is no look-ahead.
4. **Compare models.** Each model is trained on the first 85% of the history and
   tested on the last 15%. Skill is measured against a zero-change baseline.
5. **Forecast.** The chosen model is retrained on all the data and rolled forward
   42 steps. Each step predicts the next 4-hour log return.

All the models are written in NumPy, because scikit-learn cannot be built for
Android.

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
├── app/
│   ├── config.py                 Assets, interval, history period, forecast steps, colours
│   ├── data/
│   │   ├── fetcher.py            Yahoo chart download, 4h then 1h fallback, retries, cache
│   │   ├── cleaner.py            OHLCV cleaning and gap handling
│   │   └── resampler.py          1h to 4h resampling
│   ├── forecasting/
│   │   ├── features.py           Technical features
│   │   ├── forecaster.py         Model comparison, selection, and 7-day rollout
│   │   ├── gradient_boosting.py  Gradient boosting (NumPy)
│   │   ├── random_forest.py      Random forest (NumPy)
│   │   ├── extra_trees.py        Extra trees (NumPy)
│   │   └── trees.py              Shared tree code for the ensembles
│   └── ui/
│       ├── layout.py             Theme, buttons, tags, text helpers, formatting
│       ├── components/
│       │   ├── asset_selector.py Segmented BTC / ETH / BNB selector
│       │   ├── forecast_card.py  Coin cards, sparkline, metric tiles
│       │   └── forecast_chart.py Interactive chart and chart panel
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
| `ASSETS` | `BTC-USD`, `ETH-USD`, `BNB-USD` | Coins shown on the dashboard |
| `INTERVAL` | `4h` | Bar size for modelling |
| `FORECAST_STEPS` | `42` | Steps ahead (42 × 4h = 7 days) |
| `HISTORY_PERIOD` | `730d` | History requested (Yahoo allows at most 730 days of hourly data) |
| `BG_COLOR` | dark navy | Window background |

Other tunable values:

- **Cache lifetime:** `CACHE_TTL_SECONDS` in `app/data/fetcher.py` (3 hours).
- **Model size:** `n_estimators` and `max_depth` in `random_forest.py`,
  `extra_trees.py`, and `gradient_boosting.py`. Smaller values refresh faster.
- **Holdout fraction:** `holdout_fraction` in `app/forecasting/forecaster.py`.

---

## Troubleshooting

**The app closes on startup.** Open `error.log` in the app's private storage, or
check the "Startup failed" screen, which shows the full traceback.

**A coin says "no forecast yet" or shows a data error.** Yahoo may be
unreachable or rate-limiting requests. The app keeps the last cached data
when it can. Try Refresh again in a few minutes.

**The first refresh is slow.** Every refresh trains the models on the phone. The
first run after install has no cache, so it takes longer. Later refreshes reuse
cached prices.

**The GitHub build fails.** Open the failed step and copy the first line
containing `ERROR`, `Command failed`, or `Traceback`. Changes to `buildozer.spec`
invalidate the build cache, so the next build will be a full one.

---

## Limitations

- Forecasts are recursive. Each step is built on the previous predicted bar, so
  errors accumulate, and the band widens further into the future.
- Trees can't predict returns larger than those seen in training. This limits
  forecasts during sharp rallies or crashes.
- Yahoo's chart endpoint is unofficial and may change or stop working.
- Holdout skill is measured on the last 15% of history only. A model that looks
  best on that period may not stay best.

---

## Acknowledgements

Built with [Kivy](https://kivy.org), [NumPy](https://numpy.org),
[pandas](https://pandas.pydata.org), [Requests](https://requests.readthedocs.io),
and [Buildozer](https://buildozer.readthedocs.io) with
[python-for-android](https://python-for-android.readthedocs.io).
