"""
Dashboard screen.

Layout (top to bottom, portrait):
  fixed   header: title + status line            (52dp)
  fixed   coin selector: BTC / ETH / BNB         (48dp)
  fixed   Refresh Forecast button                (52dp)
  scroll  focused chart panel, then one summary card per coin

Only the scroll area grows. Fixed rows keep their heights, so the status bar
and gesture bar clearance from main.py is applied once to the root container.

Interface used by main.py:
  DashboardScreen(name, assets, on_refresh, on_asset_selected)
  set_busy(bool)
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
    BG,
    BUTTON,
    BUTTON_BUSY,
    GUTTER_DP,
    MUTED,
    TEXT,
    display_name,
    make_button,
    make_label,
    make_paragraph,
    scroll_column,
)

REFRESH_LABEL = "Refresh Forecast"
LOADING_LABEL = "Loading forecasts"
DOT_INTERVAL_SECONDS = 0.45
DISCLAIMER = (
    "Statistical model output for information only, not financial advice. "
    "Gradient boosting forecasts of crypto prices have limited accuracy, "
    "especially several days ahead. Check the model skill on the detail screen."
)


class DashboardScreen(Screen):
    def __init__(self, assets, on_refresh, on_asset_selected, on_expand=None, **kwargs):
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

        root = BoxLayout(
            orientation="vertical",
            spacing=dp(8),
            padding=[dp(GUTTER_DP), 0, dp(GUTTER_DP), 0],
        )

        # Fixed header: title (32dp) + status line (20dp) = 52dp, no spacing.
        header = BoxLayout(orientation="vertical", size_hint_y=None, height=dp(52))
        header.add_widget(make_label("Crypto Forecast", font_size=sp(22), bold=True,
                                     height_dp=32))
        self.status_label = make_label("Waiting for first refresh", font_size=sp(12),
                                       color=MUTED, height_dp=20)
        header.add_widget(self.status_label)
        root.add_widget(header)

        self.selector = AssetSelector(
            self.assets,
            on_select=self._on_focus_change,
            selected=self.focus_symbol,
        )
        root.add_widget(self.selector)

        self.refresh_btn = make_button(REFRESH_LABEL, on_release=self._on_refresh_pressed,
                                       height_dp=52)
        root.add_widget(self.refresh_btn)

        scroll, content = scroll_column()
        self.chart_panel = ChartPanel(on_expand=lambda: self._on_expand(self.focus_symbol))
        content.add_widget(self.chart_panel)

        content.add_widget(make_label("All assets", font_size=sp(16), bold=True,
                                      height_dp=26))
        self.cards = {}
        for symbol in self.assets:
            card = ForecastCard(symbol, on_press=self._on_card_pressed)
            self.cards[symbol] = card
            content.add_widget(card)

        content.add_widget(make_paragraph(DISCLAIMER, font_size=sp(12), color=MUTED))

        root.add_widget(scroll)
        self.add_widget(root)

        self._refresh_views()

    # -- public interface used by main.py ------------------------------------

    def set_busy(self, busy):
        self._busy = bool(busy)
        self.refresh_btn.disabled = self._busy
        if self._busy:
            self.refresh_btn.background_color = BUTTON_BUSY
            self.refresh_btn.color = MUTED
            self.status_label.text = "Fetching market data and training models..."
            if self._dots_event is None:
                self._dots_event = Clock.schedule_interval(self._tick_dots,
                                                           DOT_INTERVAL_SECONDS)
        else:
            if self._dots_event is not None:
                self._dots_event.cancel()
                self._dots_event = None
            self.refresh_btn.text = REFRESH_LABEL
            self.refresh_btn.background_color = BUTTON
            self.refresh_btn.color = TEXT
            self._update_status()

    def render(self, forecasts):
        self._forecasts = dict(forecasts)
        self._last_updated = datetime.datetime.now()
        self._refresh_views()
        self._update_status()

    # -- internals -----------------------------------------------------------

    def _tick_dots(self, _dt):
        self._dots = (self._dots + 1) % 4
        self.refresh_btn.text = LOADING_LABEL + "." * self._dots

    def _on_refresh_pressed(self, *_):
        if not self._busy:
            self._on_refresh()

    def _on_focus_change(self, symbol):
        self.focus_symbol = symbol
        self._refresh_views()

    def _on_card_pressed(self, symbol):
        self._on_asset_selected(symbol)

    def _refresh_views(self):
        name = display_name(self.focus_symbol)
        forecast = self._forecasts.get(self.focus_symbol)
        if forecast is None:
            title = f"{name}: no forecast yet"
        else:
            title = f"{name} · 7-day forecast (4h bars)"
        self.chart_panel.show_forecast(title, forecast)

        for symbol, card in self.cards.items():
            card.update(self._forecasts.get(symbol))

    def _update_status(self):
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