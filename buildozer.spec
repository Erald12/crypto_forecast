[app]

# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
title = Crypto Forecast
package.name = cryptoforecast
package.domain = com.example.cryptoforecast
version = 1.0.0


# App icon (launcher thumbnail) and splash screen. Both are in data/.
icon.filename = %(source.dir)s/data/icon.png
presplash.filename = %(source.dir)s/data/presplash.png

# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------
source.dir = .
source.include_exts = py,png,jpg,jpeg,kv,atlas,json,txt
source.exclude_dirs = tests,bin,.buildozer,.github,.git,__pycache__,venv,.venv
source.exclude_patterns = *.md,*.spec,*.pyc

# ---------------------------------------------------------------------------
# Python dependencies (python-for-android recipes only)
#
# Every package here has a python-for-android recipe, so nothing is installed
# with pip for Android. yfinance, scikit-learn, and lxml are not used.
# ---------------------------------------------------------------------------
requirements = python3,kivy==2.3.0,numpy,pandas,python-dateutil,pytz,six,requests,urllib3,certifi,charset-normalizer,idna

# Pin python-for-android to a release. "master" moved to Python 3.14, which
# broke the build. Verify the tag exists with:
#   git ls-remote --tags https://github.com/kivy/python-for-android
p4a.branch = v2024.01.21

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
orientation = portrait
fullscreen = 0

# ---------------------------------------------------------------------------
# Android
# ---------------------------------------------------------------------------
android.permissions = INTERNET,ACCESS_NETWORK_STATE

# Android 15 target. Native code is built against API 24 so it runs on
# Android 7.0 and newer.
android.api = 35
android.minapi = 24
android.ndk_api = 24

# Use the NDK the pinned p4a release recommends. The build log prints it as
# "Recommended android's NDK version by p4a is: ...". Update this line to match.
android.ndk = 25b

android.archs = arm64-v8a
android.accept_sdk_license = True
android.allow_backup = False
android.logcat_filters = *:S python:D
android.private_storage = True


# Background colour behind the presplash image (matches the artwork).
android.presplash_color = #060A14
android.accept_sdk_license = True
android.allow_backup = False
android.logcat_filters = *:S python:D
android.private_storage = True

# ---------------------------------------------------------------------------
# Build tool
# ---------------------------------------------------------------------------
[buildozer]
log_level = 2
warn_on_root = 1
