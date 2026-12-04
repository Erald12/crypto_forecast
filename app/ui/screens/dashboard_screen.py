"""
Dashboard screen.

Layout (top to bottom, portrait):
  fixed    header: title and live status line            (56dp)
  fixed    Tickers field                                  (44dp)
  fixed    From / To date fields                          (44dp)
  fixed    segmented ticker selector                      (46dp)
  fixed    Load & Forecast button                         (52dp)
  scroll   focused projection chart, then one card per ticker

Only the scroll area grows. Fixed rows keep their heights, and main.py applies
the status and gesture bar clearance to the root container.

The fields only collect text. main.py validates it and loads the data.

Interface used by main.py:
  DashboardScreen(name, assets, on_refresh, on_asset_selected, on_expand, default_request)
      on_refresh(request) is called with {"tickers": str, "start": str, "end": str}
  set_assets(list_of_symbols)
  set_busy(bool)
  show_input_error(message)
  render({symbol: forecast_df})
"""

import datetime

from kivy.clock import Clock
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.screenmanager import Screen

from app.ui.components.asset_selector import AssetSelector
from app.ui.components.forecast_card import ForecastCard
from app.ui.components.forecast_chart import ChartPanel
from app.ui.layout import (
    BUTTON,
    BUTTON_BUSY,
    DOWN,
    GUTTER_DP,
    MUTED,
    TEXT,
    coin_title,
    display_name,
    make_button,
    make_input,
    make_label,
    make_paragraph,
    scroll_column,
)

REFRESH_LABEL = "Load & Forecast"
LOADING_LABEL = "Loading"
DOT_INTERVAL_SECONDS = 0.45
INPUT_HEIGHT_DP = 44
SELECTOR_HEIGHT_DP = 46
DISCLAIMER = (
    "Statistical model output for information only, not financial advice. "
    "Forecasts of crypto prices have limited accuracy, especially several "
    "days ahead. Check the model skill on the detail screen."
)


class DashboardScreen(Screen):
    def __init__(self, assets, on_refresh, on_asset_selected, on_expand=None,
                 default_request=None, **kwargs):
        super().__init__(**kwargs)
        self.assets = list(assets)
        self.focus_symbol = self.assets[0]
        self._on_refresh = on_refresh
        self._on_asset_selected = on_asset_selected
        self._on_expand = on_expand or (lambda symbol: None)
        self._forecasts = {}
        self._busy = False
        self._dots = 0
        self._dots_event = None
        self._last_updated = None
        self._input_error = None

        request = default_request or {}

        root = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            padding=[dp(GUTTER_DP), 0, dp(GUTTER_DP), 0],
        )

        # Header: title over a live status line.
        header = BoxLayout(orientation="vertical", size_hint_y=None, height=dp(56))
        header.add_widget(make_label("Crypto Forecast", font_size=sp(24), bold=True,
                                     height_dp=34))
        self.status_label = make_label("Pick tickers and dates, then tap Load & Forecast",
                                       font_size=sp(12), color=MUTED, height_dp=20)
        header.add_widget(self.status_label)
        root.add_widget(header)

        # Data request: tickers, then the date range.
        form = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(8),
                         height=dp(2 * INPUT_HEIGHT_DP + 8))
        self.ticker_input = make_input(
            text=request.get("tickers", " ".join(self.assets)),
            hint="Tickers, e.g. BTCUSDT ETHUSDT",
            height_dp=INPUT_HEIGHT_DP,
        )
        form.add_widget(self.ticker_input)

        dates = BoxLayout(size_hint_y=None, height=dp(INPUT_HEIGHT_DP), spacing=dp(8))
        self.start_input = make_input(text=request.get("start", ""),
                                      hint="From  YYYY-MM", height_dp=INPUT_HEIGHT_DP)
        self.end_input = make_input(text=request.get("end", ""),
                                    hint="To  (blank = latest)", height_dp=INPUT_HEIGHT_DP)
        dates.add_widget(self.start_input)
        dates.add_widget(self.end_input)
        form.add_widget(dates)
        root.add_widget(form)

        for field in (self.ticker_input, self.start_input, self.end_input):
            field.bind(on_text_validate=self._on_refresh_pressed)

        # Selector sits in a holder so it can be rebuilt when the tickers change.
        self.selector_holder = BoxLayout(size_hint_y=None, height=dp(SELECTOR_HEIGHT_DP))
        root.add_widget(self.selector_holder)

        self.refresh_btn = make_button(REFRESH_LABEL, on_release=self._on_refresh_pressed,
                                       color=BUTTON, height_dp=52)
        root.add_widget(self.refresh_btn)

        scroll, self.content = scroll_column()
        self.chart_panel = ChartPanel(on_expand=lambda: self._on_expand(self.focus_symbol))
        self.markets_label = make_label("Markets", font_size=sp(16), bold=True, height_dp=26)
        self.disclaimer = make_paragraph(DISCLAIMER, font_size=sp(12), color=MUTED)
        self.cards = {}
        root.add_widget(scroll)
        self.add_widget(root)

        self._rebuild_assets()
        self._refresh_views()

    # -- public interface used by main.py ------------------------------------

    def set_assets(self, assets):
        """Show these tickers (selector and cards). Does nothing if they are unchanged."""
        assets = list(assets)
        if not assets or assets == self.assets:
            return
        self.assets = assets
        if self.focus_symbol not in assets:
            self.focus_symbol = assets[0]
        self._forecasts = {}
        self._rebuild_assets()
        self._refresh_views()
        self._update_status()

    def set_busy(self, busy):
        self._busy = bool(busy)
        self.refresh_btn.disabled = self._busy
        for field in (self.ticker_input, self.start_input, self.end_input):
            field.disabled = self._busy
        if self._busy:
            self._input_error = None
            self.status_label.color = MUTED
            self.refresh_btn.set_fill(BUTTON_BUSY, text_color=MUTED)
            self.status_label.text = "Downloading Binance data and training models..."
            if self._dots_event is None:
                self._dots_event = Clock.schedule_interval(self._tick_dots,
                                                           DOT_INTERVAL_SECONDS)
        else:
            if self._dots_event is not None:
                self._dots_event.cancel()
                self._dots_event = None
            self.refresh_btn.text = REFRESH_LABEL
            self.refresh_btn.set_fill(BUTTON, text_color=TEXT)
            self._update_status()

    def show_input_error(self, message):
        """Show a problem with the typed tickers or dates under the title."""
        self._input_error = str(message)
        self.status_label.color = DOWN
        self.status_label.text = self._input_error

    def render(self, forecasts):
        self._forecasts = dict(forecasts)
        self._last_updated = datetime.datetime.now()
        self._refresh_views()
        self._update_status()

    # -- internals -----------------------------------------------------------

    def _rebuild_assets(self):
        self.selector = AssetSelector(
            self.assets,
            on_select=self._on_focus_change,
            selected=self.focus_symbol,
        )
        self.selector_holder.clear_widgets()
        self.selector_holder.add_widget(self.selector)

        self.cards = {symbol: ForecastCard(symbol, on_press=self._on_card_pressed)
                      for symbol in self.assets}
        self.content.clear_widgets()
        self.content.add_widget(self.chart_panel)
        self.content.add_widget(self.markets_label)
        for card in self.cards.values():
            self.content.add_widget(card)
        self.content.add_widget(self.disclaimer)

    def _tick_dots(self, _dt):
        self._dots = (self._dots + 1) % 4
        self.refresh_btn.text = LOADING_LABEL + "." * self._dots

    def _on_refresh_pressed(self, *_):
        if self._busy:
            return
        self._on_refresh({
            "tickers": self.ticker_input.text,
            "start": self.start_input.text,
            "end": self.end_input.text,
        })

    def _on_focus_change(self, symbol):
        self.focus_symbol = symbol
        self._refresh_views()

    def _on_card_pressed(self, symbol):
        self._on_asset_selected(symbol)

    def _refresh_views(self):
        name = display_name(self.focus_symbol)
        forecast = self._forecasts.get(self.focus_symbol)
        if forecast is None:
            title = f"{name} · no forecast yet"
        else:
            title = f"{coin_title(self.focus_symbol)} · 7-day projection"
        self.chart_panel.show_forecast(title, forecast)

        for symbol, card in self.cards.items():
            card.update(self._forecasts.get(symbol))

    def _update_status(self):
        if self._input_error is not None and not self._busy:
            # Keep showing the input problem until the next load starts.
            return
        self.status_label.color = MUTED
        loaded = sum(1 for s in self.assets if s in self._forecasts)
        parts = []
        if self._last_updated is not None:
            parts.append(f"Updated {self._last_updated:%H:%M}")
        parts.append(f"{loaded}/{len(self.assets)} loaded")

        warnings = [w for fc in self._forecasts.values()
                    for w in (fc.attrs.get("warnings") or [])]
        if warnings:
            parts.append(warnings[0])

        self.status_label.text = " · ".join(parts)
