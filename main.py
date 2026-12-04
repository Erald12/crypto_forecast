"""
main.py - Kivy entry point for the crypto 7-day forecast dashboard.

Target: Vivo Y27, Android 15 (edge-to-edge), portrait, arm64-v8a.
Packaged with Buildozer and built by GitHub Actions.

Module contracts this file relies on:
  app/config.py
      APP_NAME, ASSETS, MAX_TICKERS, INTERVAL ("4h"), FORECAST_STEPS (42), BG_COLOR
  app/data/fetcher.py
      load_history(symbol, start, end) -> pandas.DataFrame   (Binance 4h klines)
      parse_symbols(text, limit), parse_range(start, end), default_start(),
      set_cache_dir(path), InputError
  app/forecasting/forecaster.py
      class Forecaster(horizon_steps)
          .forecast(history_df, symbol, extra_specs=None) -> pandas.DataFrame
  app/ai/settings.py, app/ai/claude_client.py
      Optional Claude feature assistant, opened from the Claude logo on the dashboard
  app/ui/screens/dashboard_screen.py
      class DashboardScreen(Screen): __init__(assets, on_refresh, on_asset_selected,
                                              on_expand, default_request, **kwargs)
          on_refresh(request: {"tickers", "start", "end"} as typed by the user)
          set_assets(list), set_busy(bool), show_input_error(str),
          render(forecasts: dict[str, DataFrame])
  app/ui/screens/asset_detail_screen.py
      class AssetDetailScreen(Screen): __init__(on_back, **kwargs)
          show_asset(symbol, forecast)
"""

import datetime
import json
import os
import sys
import threading
import traceback

from kivy.app import App
from kivy.clock import Clock
from kivy.core.clipboard import Clipboard
from kivy.core.window import Window
from kivy.metrics import Metrics, dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.modalview import ModalView
from kivy.uix.screenmanager import Screen, ScreenManager, SlideTransition
from kivy.uix.scrollview import ScrollView

# Import failures happen before any handler exists, so they are caught here and
# shown on screen by ImportErrorApp instead of closing the app silently.
_IMPORT_ERROR = None
try:
    from app import config
    from app.ai.claude_client import ClaudeError, build_context, suggest_features
    from app.ai.settings import ClaudeSettings
    from app.data.fetcher import (
        InputError,
        default_start,
        load_history,
        parse_range,
        parse_symbols,
        set_cache_dir,
    )
    from app.forecasting.forecaster import Forecaster
    from app.ui.screens.asset_detail_screen import AssetDetailScreen
    from app.ui.screens.dashboard_screen import DashboardScreen
    from app.ui.screens.chart_screen import ChartScreen
    from app.ui.claude_dialog import ClaudeDialog
    from app.ui.layout import display_name
except Exception:
    _IMPORT_ERROR = traceback.format_exc()


# ---------------------------------------------------------------------------
# Error logging
# ---------------------------------------------------------------------------

LOG_FILENAME = "error.log"
LOG_MAX_BYTES = 512 * 1024
_log_lock = threading.Lock()
_log_dir = None

# Fallback system-bar insets in dp (status bar ~24-28dp, gesture bar ~24-40dp).
FALLBACK_TOP_DP = 28
FALLBACK_BOTTOM_DP = 36


def set_log_dir(path):
    """Set the folder that holds error.log (the app's user_data_dir)."""
    global _log_dir
    try:
        os.makedirs(path, exist_ok=True)
        _log_dir = path
    except Exception:
        sys.stderr.write(traceback.format_exc())


def log_error(context, tb_text):
    """Append a full traceback to error.log. Never raises."""
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    entry = f"\n===== {stamp} | {context} =====\n{tb_text}\n"
    try:
        target_dir = (_log_dir or os.environ.get("ANDROID_PRIVATE")
                      or os.path.expanduser("~"))
        path = os.path.join(target_dir, LOG_FILENAME)
        with _log_lock:
            if os.path.exists(path) and os.path.getsize(path) > LOG_MAX_BYTES:
                os.replace(path, path + ".1")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(entry)
    except Exception:
        # Logging must never take the app down; fall back to stderr.
        sys.stderr.write(entry)
        sys.stderr.write(traceback.format_exc())


def _install_global_excepthook():
    """Catch exceptions that escape every explicit handler."""
    def hook(exc_type, exc_value, exc_tb):
        try:
            text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            log_error("uncaught", text)
        except Exception:
            sys.stderr.write(traceback.format_exc())
    sys.excepthook = hook


# ---------------------------------------------------------------------------
# Shared UI helpers
# ---------------------------------------------------------------------------

def _wrapped_label(text, **kwargs):
    """Label that wraps to its container width and grows to fit its text."""
    lbl = Label(text=text, halign="left", valign="top", size_hint_y=None, **kwargs)
    lbl.bind(width=lambda inst, w: setattr(inst, "text_size", (w, None)))
    lbl.bind(texture_size=lambda inst, ts: setattr(inst, "height", ts[1] + dp(4)))
    return lbl


def _copy_to_clipboard(text):
    try:
        Clipboard.copy(text)
    except Exception:
        log_error("clipboard", traceback.format_exc())


class ErrorPanel(BoxLayout):
    """Scrollable error view with Copy / Retry (and optional Close) actions."""

    def __init__(self, title, details, on_retry, on_dismiss=None, **kwargs):
        super().__init__(orientation="vertical", spacing=dp(10),
                         padding=dp(16), **kwargs)

        self.add_widget(_wrapped_label(title, font_size=sp(20), bold=True))
        self.add_widget(_wrapped_label(
            "Full traceback saved to error.log in the app storage folder.",
            font_size=sp(14), color=(0.75, 0.75, 0.75, 1)))

        scroll = ScrollView(do_scroll_x=False, bar_width=dp(6), size_hint=(1, 1))
        scroll.add_widget(_wrapped_label(details, font_size=sp(12)))
        self.add_widget(scroll)

        row = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(10))
        row.add_widget(Button(text="Copy", font_size=sp(16),
                              on_release=lambda *_: _copy_to_clipboard(details)))
        row.add_widget(Button(text="Retry", font_size=sp(16),
                              on_release=lambda *_: on_retry()))
        if on_dismiss is not None:
            row.add_widget(Button(text="Close", font_size=sp(16),
                                  on_release=lambda *_: on_dismiss()))
        self.add_widget(row)


# ---------------------------------------------------------------------------
# Android system-bar insets (edge-to-edge on Android 15)
# ---------------------------------------------------------------------------

def _system_bar_insets_dp():
    """
    Best-effort status/navigation bar heights in dp via pyjnius.
    Falls back to constants on desktop or if the Android API is unavailable.
    """
    try:
        from jnius import autoclass  # Android only

        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        WindowInsetsType = autoclass("android.view.WindowInsets$Type")

        activity = PythonActivity.mActivity
        decor = activity.getWindow().getDecorView()
        insets = decor.getRootWindowInsets()
        if insets is None:
            return FALLBACK_TOP_DP, FALLBACK_BOTTOM_DP

        bars = insets.getInsets(WindowInsetsType.systemBars())
        density = Metrics.density or 1.0
        return bars.top / density, bars.bottom / density
    except Exception:
        log_error("insets (using fallback values)", traceback.format_exc())
        return FALLBACK_TOP_DP, FALLBACK_BOTTOM_DP


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class CryptoForecastApp(App):
    title = "Crypto Forecast"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.screen_manager = None
        self.root_container = None
        self.forecaster = None
        self._forecasts = {}
        self._request = None          # validated: {"symbols": [...], "start": str|None, "end": str|None}
        self._busy = False
        self.claude = None            # ClaudeSettings: API key, on/off, recommended features
        self._claude_busy = False
        self._retry_action = self._bootstrap

    # -- lifecycle ----------------------------------------------------------

    def build(self):
        self.screen_manager = ScreenManager(transition=SlideTransition(duration=0.22))
        self.root_container = BoxLayout(orientation="vertical",
                                        padding=[dp(12), dp(FALLBACK_TOP_DP),
                                                 dp(12), dp(FALLBACK_BOTTOM_DP)])
        self.root_container.add_widget(self.screen_manager)
        try:
            set_log_dir(self.user_data_dir)
            set_cache_dir(os.path.join(self.user_data_dir, "market_cache"))
            self.claude = ClaudeSettings(self.user_data_dir)
            Window.clearcolor = config.BG_COLOR
            Window.softinput_mode = "below_target"
            Window.bind(on_keyboard=self._on_keyboard)
            self._bootstrap()
        except Exception:
            self._show_fatal("startup", traceback.format_exc())
        return self.root_container

    def on_start(self):
        # Insets are only valid once the window is attached, so apply them late.
        try:
            Clock.schedule_once(self._apply_safe_area, 0.5)
        except Exception:
            log_error("on_start", traceback.format_exc())

    def on_pause(self):
        # Keep the process alive so the user returns to the same state.
        return True

    # -- setup --------------------------------------------------------------

    def _bootstrap(self, *_):
        """Create screens (once) and kick off the first refresh."""
        self._retry_action = self._bootstrap
        self._remove_screen("error")

        if not self.screen_manager.has_screen("dashboard"):
            if self.forecaster is None:
                self.forecaster = Forecaster(horizon_steps=config.FORECAST_STEPS)
            symbols = self._saved_symbols()
            dashboard = DashboardScreen(
                name="dashboard",
                assets=symbols,
                on_refresh=self.refresh_forecasts,
                on_asset_selected=self.open_asset,
                on_expand=self.open_chart,
                on_claude=self.open_claude,
                default_request={
                    "tickers": " ".join(symbols),
                    "start": default_start().strftime("%Y-%m"),
                    "end": "",
                },
            )
            self.screen_manager.add_widget(dashboard)
            self._sync_claude_indicator()
            detail = AssetDetailScreen(name="detail", on_back=self.go_dashboard,
                                       on_expand=self.open_chart)
            self.screen_manager.add_widget(detail)
            chart = ChartScreen(name="chart", on_back=self.go_back_from_chart)
            self.screen_manager.add_widget(chart)

        self.screen_manager.current = "dashboard"
        self.refresh_forecasts()

    def _apply_safe_area(self, *_):
        try:
            top, bottom = _system_bar_insets_dp()
            self.root_container.padding = [
                dp(12),
                dp(max(top, 12)),
                dp(12),
                dp(max(bottom, 12)),
            ]
        except Exception:
            self._report_error("safe-area", "Layout adjustment failed")

    # -- navigation ---------------------------------------------------------

    @property
    def dashboard(self):
        return self.screen_manager.get_screen("dashboard")

    def open_asset(self, symbol):
        try:
            detail = self.screen_manager.get_screen("detail")
            detail.show_asset(symbol, self._forecasts.get(symbol))
            self.screen_manager.transition.direction = "left"
            self.screen_manager.current = "detail"
        except Exception:
            self._report_error(f"open_asset:{symbol}", "Could not open asset")

    def open_chart(self, symbol):
        try:
            current = self.screen_manager.current
            if current != "chart":
                self._chart_return = current
            chart = self.screen_manager.get_screen("chart")
            chart.show_forecast(symbol, self._forecasts.get(symbol))
            self.screen_manager.transition.direction = "left"
            self.screen_manager.current = "chart"
        except Exception:
            self._report_error(f"open_chart:{symbol}", "Could not open chart")

    def go_back_from_chart(self, *_):
        try:
            self.screen_manager.transition.direction = "right"
            self.screen_manager.current = getattr(self, "_chart_return", None) or "dashboard"
        except Exception:
            self._report_error("back-from-chart", "Navigation error")

    def go_dashboard(self, *_):
        try:
            self.screen_manager.transition.direction = "right"
            self.screen_manager.current = "dashboard"
        except Exception:
            self._report_error("go_dashboard", "Navigation error")

    def _on_keyboard(self, window, key, *args):
        # 27 = Android back. Return to dashboard from detail; otherwise let the OS handle it.
        if key == 27:
            try:
                current = self.screen_manager.current
                if current == "chart":
                    self.go_back_from_chart()
                    return True
                if current == "detail":
                    self.go_dashboard()
                    return True
            except Exception:
                self._report_error("back-key", "Navigation error")
        return False

    # -- refresh (background work) -----------------------------------------

    def refresh_forecasts(self, *args):
        """
        Load data and forecast. The dashboard passes the typed request
        ({"tickers", "start", "end"}). With no request (startup, Retry) the
        last valid one is used, or the defaults on the first run.
        """
        self._retry_action = self.refresh_forecasts
        try:
            if self._busy:
                return
            typed = args[0] if args and isinstance(args[0], dict) else None
            try:
                self._request = self._validate_request(typed or self._request_or_default())
            except InputError as exc:
                self.dashboard.show_input_error(exc)
                return
            self._save_symbols(self._request["symbols"])

            self._busy = True
            self._remove_screen("error")
            self.screen_manager.current = "dashboard"
            self.dashboard.set_assets(self._request["symbols"])
            self.dashboard.set_busy(True)
            threading.Thread(target=self._refresh_worker, args=(self._request,),
                             name="forecast-refresh", daemon=True).start()
        except Exception:
            self._busy = False
            self._report_error("refresh-start", "Could not start refresh")

    def _request_or_default(self):
        if self._request is not None:
            return {"tickers": " ".join(self._request["symbols"]),
                    "start": self._request["start"] or "",
                    "end": self._request["end"] or ""}
        return {"tickers": " ".join(self._saved_symbols()),
                "start": default_start().strftime("%Y-%m"),
                "end": ""}

    # -- remembered tickers -------------------------------------------------

    def _prefs_path(self):
        return os.path.join(self.user_data_dir, "prefs.json")

    def _saved_symbols(self):
        """The tickers used last time, so the app opens on the user's own coins."""
        try:
            with open(self._prefs_path(), encoding="utf-8") as fh:
                saved = json.load(fh).get("tickers") or []
            symbols = parse_symbols(" ".join(saved), limit=config.MAX_TICKERS)
            if symbols:
                return list(symbols)
        except Exception:
            pass                          # no file yet, or unreadable: use the defaults
        return list(config.ASSETS)

    def _save_symbols(self, symbols):
        try:
            with open(self._prefs_path(), "w", encoding="utf-8") as fh:
                json.dump({"tickers": list(symbols)}, fh)
        except Exception:
            log_error("save-prefs", traceback.format_exc())

    @staticmethod
    def _validate_request(typed):
        """Turn the typed text into a checked request. Raises InputError with a readable message."""
        symbols = parse_symbols(typed.get("tickers", ""), limit=config.MAX_TICKERS)
        start = (typed.get("start") or "").strip()
        end = (typed.get("end") or "").strip()
        parse_range(start, end)           # validates both dates and their order
        return {"symbols": symbols, "start": start or None, "end": end or None}

    def _refresh_worker(self, request):
        """Runs off the UI thread. Downloads data and runs the models per ticker."""
        forecasts, failures = {}, {}
        try:
            for symbol in request["symbols"]:
                try:
                    history = load_history(symbol, start=request["start"],
                                           end=request["end"])
                    forecasts[symbol] = self.forecaster.forecast(
                        history, symbol, extra_specs=self.claude.active_specs())
                except Exception:
                    tb = traceback.format_exc()
                    log_error(f"refresh:{symbol}", tb)
                    failures[symbol] = tb
            Clock.schedule_once(
                lambda _dt: self._on_refresh_done(forecasts, failures), 0)
        except Exception:
            tb = traceback.format_exc()
            log_error("refresh-worker", tb)
            Clock.schedule_once(
                lambda _dt: self._on_refresh_done({}, {"worker": tb}), 0)

    def _on_refresh_done(self, forecasts, failures):
        """Runs on the UI thread."""
        self._busy = False
        try:
            self._forecasts = dict(forecasts)
            self.dashboard.set_busy(False)
            self.dashboard.render(self._forecasts)
            if failures:
                details = "\n\n".join(f"[{key}]\n{tb}" for key, tb in failures.items())
                self._show_error_dialog(
                    f"{len(failures)} item(s) failed to refresh", details)
        except Exception:
            try:
                self.dashboard.set_busy(False)
            except Exception:
                log_error("set_busy(false)", traceback.format_exc())
            self._report_error("render", "Dashboard update failed")

    # -- Claude feature assistant ----------------------------------------------

    def open_claude(self, *_):
        try:
            ClaudeDialog(self).open()
        except Exception:
            self._report_error("claude-dialog", "Could not open the Claude window")

    def claude_state(self):
        """What the Claude window shows."""
        return {
            "has_key": self.claude.has_key,
            "masked": self.claude.masked_key(),
            "enabled": self.claude.enabled,
            "specs": list(self.claude.specs),
            "busy": self._busy,
            "outcome": self._claude_outcome_text(),
        }

    def claude_save_key(self, key):
        self.claude.set_key(key)
        self._sync_claude_indicator()

    def claude_remove_key(self):
        self.claude.remove_key()
        self._sync_claude_indicator()

    def claude_set_enabled(self, enabled):
        self.claude.set_enabled(enabled)
        self._sync_claude_indicator()

    def claude_apply(self):
        """Re-run the forecast with the Claude features. False if a refresh is running."""
        if self._busy:
            return False
        self.refresh_forecasts()
        return True

    def claude_request_suggestions(self, on_done):
        """
        Ask Claude for features on a worker thread. on_done(error_or_None) is called on
        the UI thread. Recommended features are saved and switched on when they arrive.
        """
        if self._claude_busy:
            return
        if not self.claude.has_key:
            on_done("Save an API key first.")
            return
        self._claude_busy = True
        symbol = self.dashboard.focus_symbol
        context = build_context(symbol, self._forecasts.get(symbol), self.claude.specs)
        key = self.claude.api_key

        def finish(specs, error):
            self._claude_busy = False
            try:
                if specs:
                    self.claude.set_specs(specs)
                    self.claude.set_enabled(True)
                    self._sync_claude_indicator()
                on_done(error)
            except Exception:
                self._report_error("claude-suggest-finish", "Claude update failed")

        def work():
            specs, error = None, None
            try:
                specs = suggest_features(key, context)
            except ClaudeError as exc:
                error = str(exc)
            except Exception:
                log_error("claude-suggest", traceback.format_exc())
                error = "Unexpected error. Details were saved to error.log."
            Clock.schedule_once(lambda _dt: finish(specs, error), 0)

        threading.Thread(target=work, name="claude-suggest", daemon=True).start()

    def _claude_outcome_text(self):
        """One line per coin: were the Claude features kept, and what they did to skill."""
        def fmt(value):
            return "n/a" if value is None else f"{value:+.3f}"

        lines = []
        for symbol, forecast in self._forecasts.items():
            report = forecast.attrs.get("ai_features")
            if not report:
                continue
            verdict = ("used" if report["kept"]
                       else "not used (did not beat the built-in features)")
            lines.append(f"{display_name(symbol)}: {verdict}. Holdout skill "
                         f"{fmt(report['base_skill'])} without, {fmt(report['with_skill'])} with.")
        return "\n".join(lines)

    def _sync_claude_indicator(self):
        try:
            self.dashboard.set_claude_active(self.claude.active_specs() is not None)
        except Exception:
            log_error("claude-indicator", traceback.format_exc())

    # -- error reporting ----------------------------------------------------

    def _report_error(self, context, title):
        """Call from inside an except block. Logs the traceback and shows the dialog."""
        tb = traceback.format_exc()
        log_error(context, tb)
        try:
            self._show_error_dialog(title, tb)
        except Exception:
            log_error("error-dialog", traceback.format_exc())

    def _show_error_dialog(self, title, details):
        modal = ModalView(size_hint=(0.94, 0.85), auto_dismiss=False,
                          background_color=(0, 0, 0, 0.7))

        def retry():
            modal.dismiss()
            self._retry_action()

        panel = ErrorPanel(title=title, details=details,
                           on_retry=retry, on_dismiss=modal.dismiss)
        modal.add_widget(panel)
        modal.open()

    def _show_fatal(self, context, tb):
        """Full-screen error for startup failures. Never leaves a blank window."""
        log_error(context, tb)
        try:
            self._busy = False
            self._retry_action = self._bootstrap
            self._remove_screen("error")
            panel = ErrorPanel(
                title="Startup failed",
                details=tb,
                on_retry=lambda: self._retry_action(),
            )
            screen = Screen(name="error")
            screen.add_widget(panel)
            self.screen_manager.add_widget(screen)
            self.screen_manager.current = "error"
        except Exception:
            log_error("error-screen", traceback.format_exc())
            if self.root_container is not None:
                self.root_container.clear_widgets()
                self.root_container.add_widget(
                    _wrapped_label(f"Startup failed.\n\n{tb}", font_size=sp(12)))

    def _remove_screen(self, name):
        if self.screen_manager is not None and self.screen_manager.has_screen(name):
            self.screen_manager.remove_widget(self.screen_manager.get_screen(name))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

class ImportErrorApp(App):
    """Shown instead of the dashboard when the app modules fail to import."""

    title = "Crypto Forecast"

    def __init__(self, details, **kwargs):
        super().__init__(**kwargs)
        self._details = details

    def build(self):
        try:
            set_log_dir(self.user_data_dir)
            log_error("startup: import failed", self._details)

            root = BoxLayout(orientation="vertical", spacing=dp(10),
                             padding=[dp(16), dp(36), dp(16), dp(36)])
            root.add_widget(_wrapped_label("Startup failed", font_size=sp(20), bold=True))
            root.add_widget(_wrapped_label(
                "A module could not be loaded. The full error is below and saved "
                "to error.log.", font_size=sp(14), color=(0.75, 0.75, 0.75, 1)))

            scroll = ScrollView(do_scroll_x=False, bar_width=dp(6), size_hint=(1, 1))
            scroll.add_widget(_wrapped_label(self._details, font_size=sp(12)))
            root.add_widget(scroll)

            row = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(10))
            row.add_widget(Button(text="Copy", font_size=sp(16),
                                  on_release=lambda *_: _copy_to_clipboard(self._details)))
            root.add_widget(row)
            return root
        except Exception:
            # Last resort: plain label so the window is never blank.
            log_error("import-error screen", traceback.format_exc())
            return _wrapped_label(self._details, font_size=sp(12))


if __name__ == "__main__":
    _install_global_excepthook()
    if _IMPORT_ERROR is not None:
        ImportErrorApp(_IMPORT_ERROR).run()
    else:
        try:
            CryptoForecastApp().run()
        except Exception:
            log_error("app.run", traceback.format_exc())
            raise
