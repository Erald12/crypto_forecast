"""
Dashboard screen.

Layout (top to bottom, portrait):
  fixed    header: title, live status line, Refresh button        (56dp)
  fixed    coin selector and a "+" chip                            (46dp)
  fixed    customize panel (tickers, dates, Apply), collapsed by default
  scroll   "Today's read" summary, focused projection chart, one card per ticker

The data request fields live in the customize panel, so the first thing a person
sees is forecasts, not a form. The "+" chip opens the panel, and it also opens by
itself when main.py reports a problem with what was typed.

Only the scroll area grows. Fixed rows keep their heights, and main.py applies
the status and gesture bar clearance to the root container.

The fields only collect text. main.py validates it and loads the data.

Interface used by main.py (unchanged):
  DashboardScreen(name, assets, on_refresh, on_asset_selected, on_expand, default_request)
      on_refresh(request) is called with {"tickers": str, "start": str, "end": str}
  set_assets(list_of_symbols)
  set_busy(bool)
  show_input_error(message)
  render({symbol: forecast_df})
  set_claude_state(has_key, enabled, masked)   Claude key row: hint text and ON/OFF switch
  set_claude_note(text)                        short Claude result shown in the status line
  clear_api_key()                              empties the key field once main.py has saved it

The customize panel also holds the optional Anthropic API key and a "Claude: ON/OFF" switch.
on_refresh(request) then carries "api_key" (text typed, may be blank) and "claude_enabled".
"""

import datetime

from kivy.animation import Animation
from kivy.clock import Clock
from kivy.metrics import dp, sp
from kivy.uix.anchorlayout import AnchorLayout
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.screenmanager import Screen
from kivy.uix.stencilview import StencilView

from app.ui.components.asset_selector import AssetSelector
from app.ui.components.forecast_card import ForecastCard
from app.ui.components.forecast_chart import ChartPanel
from app.ui.motion import fade_in
from app.ui.odds import summary_text, verdict
from app.ui.layout import (
    ACCENT,
    BUTTON,
    BUTTON_BUSY,
    CARD,
    CARD_HI,
    CHIP_ACTIVE,
    DOWN,
    GUTTER_DP,
    MUTED,
    TEXT,
    UP,
    apply_background,
    coin_title,
    display_name,
    make_button,
    make_input,
    make_label,
    make_paragraph,
    scroll_column,
)

REFRESH_LABEL = "Refresh"
APPLY_LABEL = "Apply & Forecast"
LOADING_LABEL = "Loading"
DOT_INTERVAL_SECONDS = 0.45
INPUT_HEIGHT_DP = 44
APPLY_HEIGHT_DP = 48
PANEL_GAP_DP = 8
PANEL_HEIGHT_DP = 3 * INPUT_HEIGHT_DP + APPLY_HEIGHT_DP + 3 * PANEL_GAP_DP
PANEL_OPEN_SECONDS = 0.22
PANEL_CLOSE_SECONDS = 0.18
SELECTOR_HEIGHT_DP = 46
RANGE_HEIGHT_DP = 32
CARD_STAGGER_SECONDS = 0.07
IDLE_STATUS = "Tap + to change coins or dates"
KEY_HINT = "Claude API key (optional, sk-ant-...)"
TOGGLE_WIDTH_DP = 104
DISCLAIMER = (
    "Statistical model output for information only, not financial advice. "
    "Forecasts of crypto prices have limited accuracy, especially several "
    "days ahead. Check the model skill on the detail screen."
)


class ClipBox(StencilView, BoxLayout):
    """
    A BoxLayout that clips its children to its own bounds, so it can collapse to zero height.

    StencilView clips drawing only, not touches. A collapsed vertical BoxLayout stacks its
    children upward from its bottom edge, so the hidden fields would sit on top of the
    selector and header and swallow their taps. Touches that start outside the box are
    therefore ignored.
    """

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return False
        return super().on_touch_down(touch)


class SummaryCard(BoxLayout):
    """'Today's read': one line that sums up every loaded coin."""

    def __init__(self, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            height=dp(66),
            padding=[dp(16), dp(10), dp(16), dp(10)],
            spacing=dp(2),
            **kwargs,
        )
        apply_background(self, CARD)
        self.caption = make_label("Today's read", font_size=sp(11), color=MUTED, height_dp=16)
        self.line = make_label("", font_size=sp(16), bold=True, height_dp=24)
        self.add_widget(self.caption)
        self.add_widget(self.line)

    def set_text(self, caption, line, color=TEXT):
        self.caption.text = caption
        self.line.text = line
        self.line.color = color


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
        self._panel_open = False
        self._claude_on = False
        self._claude_saved = False
        self._claude_note = ""

        request = default_request or {}

        root = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            padding=[dp(GUTTER_DP), 0, dp(GUTTER_DP), 0],
        )

        # Header: title over a live status line, Refresh on the right.
        header = BoxLayout(size_hint_y=None, height=dp(56), spacing=dp(8))
        titles = BoxLayout(orientation="vertical")
        titles.add_widget(make_label("Crypto Forecast", font_size=sp(24), bold=True,
                                     height_dp=34))
        self.status_label = make_label(IDLE_STATUS, font_size=sp(12), color=MUTED,
                                       height_dp=20)
        titles.add_widget(self.status_label)
        header.add_widget(titles)

        refresh_slot = AnchorLayout(anchor_x="right", anchor_y="center",
                                    size_hint_x=None, width=dp(104))
        self.refresh_btn = make_button(REFRESH_LABEL, on_release=self._on_refresh_pressed,
                                       color=BUTTON, height_dp=36, font_size=sp(14))
        self.refresh_btn.size_hint_x = None
        self.refresh_btn.width = dp(100)
        refresh_slot.add_widget(self.refresh_btn)
        header.add_widget(refresh_slot)
        root.add_widget(header)

        # Coin selector with a "+" chip that opens the customize panel.
        selector_row = BoxLayout(size_hint_y=None, height=dp(SELECTOR_HEIGHT_DP),
                                 spacing=dp(8))
        self.selector_holder = BoxLayout(size_hint_y=None, height=dp(SELECTOR_HEIGHT_DP))
        selector_row.add_widget(self.selector_holder)
        self.plus_btn = make_button("+", on_release=self._toggle_panel, color=CARD_HI,
                                    height_dp=SELECTOR_HEIGHT_DP, font_size=sp(24))
        self.plus_btn.set_fill(CARD_HI, text_color=ACCENT)
        self.plus_btn.size_hint_x = None
        self.plus_btn.width = dp(SELECTOR_HEIGHT_DP)
        selector_row.add_widget(self.plus_btn)
        root.add_widget(selector_row)

        # Shows the date range in use, and opens the panel where it can be changed.
        self.range_btn = make_button("", on_release=self._toggle_panel, color=CARD,
                                     height_dp=RANGE_HEIGHT_DP, font_size=sp(12))
        self.range_btn.set_fill(CARD, text_color=MUTED)
        root.add_widget(self.range_btn)

        # Customize panel: tickers, date range, Apply. Collapsed until asked for.
        self.panel = ClipBox(orientation="vertical", size_hint_y=None, height=0,
                             opacity=0, disabled=True, spacing=dp(PANEL_GAP_DP))
        self.ticker_input = make_input(
            text=request.get("tickers", " ".join(self.assets)),
            hint="Tickers, e.g. BTCUSDT ETHUSDT",
            height_dp=INPUT_HEIGHT_DP,
        )
        self.panel.add_widget(self.ticker_input)

        dates = BoxLayout(size_hint_y=None, height=dp(INPUT_HEIGHT_DP), spacing=dp(8))
        self.start_input = make_input(text=request.get("start", ""),
                                      hint="From  YYYY-MM", height_dp=INPUT_HEIGHT_DP)
        self.end_input = make_input(text=request.get("end", ""),
                                    hint="To  (blank = latest)", height_dp=INPUT_HEIGHT_DP)
        dates.add_widget(self.start_input)
        dates.add_widget(self.end_input)
        self.panel.add_widget(dates)

        # Optional Claude: API key (masked) and an ON/OFF switch.
        key_row = BoxLayout(size_hint_y=None, height=dp(INPUT_HEIGHT_DP), spacing=dp(8))
        self.key_input = make_input(hint=KEY_HINT, height_dp=INPUT_HEIGHT_DP)
        self.key_input.password = True
        self.claude_toggle = make_button("Claude: OFF", on_release=self._toggle_claude,
                                         color=CARD_HI, height_dp=INPUT_HEIGHT_DP,
                                         font_size=sp(13))
        self.claude_toggle.size_hint_x = None
        self.claude_toggle.width = dp(TOGGLE_WIDTH_DP)
        key_row.add_widget(self.key_input)
        key_row.add_widget(self.claude_toggle)
        self.panel.add_widget(key_row)

        self.apply_btn = make_button(APPLY_LABEL, on_release=self._on_apply_pressed,
                                     color=BUTTON, height_dp=APPLY_HEIGHT_DP)
        self.panel.add_widget(self.apply_btn)
        root.add_widget(self.panel)

        for field in self._fields:
            field.bind(on_text_validate=self._on_apply_pressed)
        self.key_input.bind(text=self._on_key_text)
        self.start_input.bind(text=self._update_range_text)
        self.end_input.bind(text=self._update_range_text)
        self._update_range_text()
        self._update_claude_toggle()

        scroll, self.content = scroll_column()
        self.summary = SummaryCard()
        self.chart_panel = ChartPanel(on_expand=lambda: self._on_expand(self.focus_symbol))
        self.markets_label = make_label("Markets", font_size=sp(16), bold=True, height_dp=26)
        self.disclaimer = make_paragraph(DISCLAIMER, font_size=sp(12), color=MUTED)
        self.cards = {}
        root.add_widget(scroll)
        self.add_widget(root)

        self._rebuild_assets()
        self._refresh_views()

    @property
    def _fields(self):
        return (self.ticker_input, self.start_input, self.end_input, self.key_input)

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

    def set_claude_state(self, has_key, enabled, masked=""):
        """Called by main.py: whether a key is saved, whether Claude is on, and the masked key."""
        self._claude_saved = bool(has_key)
        self._claude_on = bool(enabled) and bool(has_key)
        self.key_input.hint_text = (f"Saved {masked} (paste to replace)"
                                    if has_key else KEY_HINT)
        self._update_claude_toggle()

    def set_claude_note(self, text):
        """Short Claude result (or error) for the status line."""
        self._claude_note = str(text or "")
        self._update_status()

    def clear_api_key(self):
        self.key_input.text = ""

    def set_busy(self, busy):
        self._busy = bool(busy)
        for button in (self.refresh_btn, self.apply_btn):
            button.disabled = self._busy
        self.claude_toggle.disabled = self._busy or not self._claude_available()
        for field in self._fields:
            field.disabled = self._busy
        for card in self.cards.values():
            card.set_loading(self._busy)

        if self._busy:
            self._input_error = None
            self.status_label.color = MUTED
            for button in (self.refresh_btn, self.apply_btn):
                button.set_fill(BUTTON_BUSY, text_color=MUTED)
            self.status_label.text = "Downloading Binance data and training models..."
            if self._dots_event is None:
                self._dots_event = Clock.schedule_interval(self._tick_dots,
                                                           DOT_INTERVAL_SECONDS)
        else:
            if self._dots_event is not None:
                self._dots_event.cancel()
                self._dots_event = None
            self.refresh_btn.text = REFRESH_LABEL
            self.apply_btn.text = APPLY_LABEL
            for button in (self.refresh_btn, self.apply_btn):
                button.set_fill(BUTTON, text_color=TEXT)
            self._update_status()
        self._update_summary()

    def show_input_error(self, message):
        """Show a problem with the typed tickers or dates under the title, and open the panel."""
        self._input_error = str(message)
        self.status_label.color = DOWN
        self.status_label.text = self._input_error
        self._set_panel(True)

    def render(self, forecasts):
        self._forecasts = dict(forecasts)
        self._last_updated = datetime.datetime.now()
        self._refresh_views()
        self._update_status()
        self._update_summary()
        for index, symbol in enumerate(self.assets):
            if symbol in self._forecasts and symbol in self.cards:
                fade_in(self.cards[symbol], delay=index * CARD_STAGGER_SECONDS)

    # -- customize panel -----------------------------------------------------

    def _toggle_panel(self, *_):
        self._set_panel(not self._panel_open, focus=True)

    def _set_panel(self, open_, focus=False):
        if open_ == self._panel_open:
            return
        self._panel_open = open_
        Animation.cancel_all(self.panel)
        if open_:
            self.panel.disabled = False
            Animation(height=dp(PANEL_HEIGHT_DP), opacity=1,
                      duration=PANEL_OPEN_SECONDS, t="out_cubic").start(self.panel)
            self.plus_btn.set_fill(CHIP_ACTIVE, text_color=TEXT)
            if focus and not self._busy:
                Clock.schedule_once(lambda _dt: setattr(self.ticker_input, "focus", True),
                                    PANEL_OPEN_SECONDS)
        else:
            for field in self._fields:
                field.focus = False
            self.panel.disabled = True
            Animation(height=0, opacity=0, duration=PANEL_CLOSE_SECONDS,
                      t="in_cubic").start(self.panel)
            self.plus_btn.set_fill(CARD_HI, text_color=ACCENT)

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
        self.content.add_widget(self.summary)
        self.content.add_widget(self.chart_panel)
        self.content.add_widget(self.markets_label)
        for card in self.cards.values():
            self.content.add_widget(card)
        self.content.add_widget(self.disclaimer)

    def _update_range_text(self, *_):
        start = self.start_input.text.strip() or "default"
        end = self.end_input.text.strip() or "latest"
        self.range_btn.text = f"Data: {start} to {end}  ·  tap to change"

    def _tick_dots(self, _dt):
        self._dots = (self._dots + 1) % 4
        self.refresh_btn.text = LOADING_LABEL + "." * self._dots
        self.apply_btn.text = LOADING_LABEL + "." * self._dots

    def _request(self):
        return {
            "tickers": self.ticker_input.text,
            "start": self.start_input.text,
            "end": self.end_input.text,
            "api_key": self.key_input.text,
            "claude_enabled": self._claude_on,
        }

    # -- Claude switch -------------------------------------------------------

    def _claude_available(self):
        """Claude can be switched on once a key is saved or typed."""
        return self._claude_saved or bool(self.key_input.text.strip())

    def _on_key_text(self, *_):
        if self.key_input.text.strip() and not self._claude_saved:
            self._claude_on = True            # typing a first key switches Claude on
        self._update_claude_toggle()

    def _toggle_claude(self, *_):
        if self._busy or not self._claude_available():
            return
        self._claude_on = not self._claude_on
        self._update_claude_toggle()

    def _update_claude_toggle(self):
        available = self._claude_available()
        on = self._claude_on and available
        self.claude_toggle.text = "Claude: ON" if on else "Claude: OFF"
        self.claude_toggle.set_fill(CARD_HI, text_color=UP if on else MUTED)
        self.claude_toggle.disabled = self._busy or not available

    def _on_refresh_pressed(self, *_):
        if self._busy:
            return
        self._on_refresh(self._request())

    def _on_apply_pressed(self, *_):
        if self._busy:
            return
        # Close first: if the text is invalid, show_input_error() reopens the panel.
        self._set_panel(False)
        self._on_refresh(self._request())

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
        self._update_summary()

    def _update_summary(self):
        verdicts = [verdict(fc.attrs.get("direction")) for fc in self._forecasts.values()]
        line = summary_text(verdicts)
        if line:
            caption = "Today's read"
            if self._last_updated is not None:
                caption += f" · updated {self._last_updated:%H:%M}"
            self.summary.set_text(caption, line)
        elif self._busy:
            self.summary.set_text("Today's read", "Crunching the numbers...", MUTED)
        else:
            self.summary.set_text("Today's read", "No forecasts yet", MUTED)

    def _update_status(self):
        if self._input_error is not None and not self._busy:
            # Keep showing the input problem until the next load starts.
            return
        self.status_label.color = MUTED
        loaded = sum(1 for s in self.assets if s in self._forecasts)
        if loaded == 0:
            self.status_label.text = IDLE_STATUS
            return

        parts = []
        if self._last_updated is not None:
            parts.append(f"Updated {self._last_updated:%H:%M}")
        parts.append(f"{loaded}/{len(self.assets)} loaded")

        if self._claude_note:
            parts.append(self._claude_note)
        warnings = [w for fc in self._forecasts.values()
                    for w in (fc.attrs.get("warnings") or [])]
        if warnings:
            parts.append(warnings[0])

        self.status_label.text = " · ".join(parts)
