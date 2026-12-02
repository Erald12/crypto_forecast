[app]

# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
title = Crypto Forecast
package.name = cryptoforecast
package.domain = com.example.cryptoforecast
version = 1.0.0

# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------
source.dir = .
source.include_exts = py,png,jpg,jpeg,kv,atlas,json,txt
source.exclude_dirs = tests,bin,.buildozer,.github,.git,__pycache__,venv
source.exclude_patterns = *.md,*.spec,*.pyc

# ---------------------------------------------------------------------------
# Python dependencies (python-for-android recipes)
#
# Kept lean on purpose:
#   * matplotlib is NOT included: charts are drawn with Kivy canvas primitives.
#   * kivy is pinned so the CI build is reproducible.
#   * yfinance is pinned to a release that uses requests (no curl_cffi, which
#     ships native binaries that are not available for python-for-android).
#     Verify the pin in CI; see the notes in the workflow file.
#
# Recipes that may need custom p4a recipes if the build reports them missing:
#   pandas, scikit-learn (and its scipy dependency), lxml (yfinance dependency).
# ---------------------------------------------------------------------------
requirements = python3,kivy==2.3.0,numpy,pandas,scikit-learn,yfinance==0.2.50,requests,urllib3,certifi,charset-normalizer,idna,pytz,multitasking,platformdirs,frozendict,peewee,beautifulsoup4,html5lib,lxml

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
orientation = portrait
# Keep fullscreen off so Android draws the status bar and gesture bar normally.
# main.py pads the root container for the system bar insets.
fullscreen = 0

# ---------------------------------------------------------------------------
# Android
# ---------------------------------------------------------------------------
# INTERNET for yfinance; ACCESS_NETWORK_STATE lets the app detect offline mode.
android.permissions = INTERNET,ACCESS_NETWORK_STATE

# Android 15 (API 35) target. Android 15 enables edge-to-edge for apps targeting 35.
android.api = 35
android.minapi = 24
android.ndk_api = 24

# NDK r27 supports API 35 targets and arm64. Adjust if p4a reports a newer requirement.
android.ndk = 27b

# Vivo Y27 is a 64-bit ARM device.
android.archs = arm64-v8a

# Accept SDK licences non-interactively in CI.
android.accept_sdk_license = True

# Data privacy: do not allow adb backup of cached market data.
android.allow_backup = False

# Logcat: show Python output and errors for the app only.
android.logcat_filters = *:S python:D

# Store app files in private storage (where error.log and the cache live).
android.private_storage = True

# ---------------------------------------------------------------------------
# Build tool
# ---------------------------------------------------------------------------
[buildozer]
log_level = 2
warn_on_root = 1
