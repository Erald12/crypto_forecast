"""
Expanded chart screen.

The chart fills the screen. It opens on the last 7 days plus the 7-day
projection and its confidence band. Zoom out (- or pinch) to scroll back through
the longer history, tap Forecast to zoom in on the projection, and tap Reset to
return to the opening view. The axis labels show the visible price range and
dates, so they update as you zoom and pan.

Interface used by main.py:
  ChartScreen(name, on_back)
  show_forecast(symbol, forecast_df_or_None)
"""

from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.screenmanager import Screen

from app.ui.components.forecast_chart import (
    LEGEND_MARKUP,
    ZOOM_STEP,
    ForecastChart,
)
from app.ui.layout import (
    CARD,
    CHIP,
    GUTTER_DP,
    MUTED,
    apply_background,
    display_name,
    fmt_pct,
    fmt_price,
    fmt_ts,
    make_button,
    make_label,
)

HINT = "Drag to pan · pinch or +/- to zoom"
FOCUS_BARS = 42          # history bars shown when the chart opens (7 days)


class ChartScreen(Screen):
    def __init__(self, on_back, **kwargs):
        super().__init__(**kwargs)
        self._on_back = on_back
        self._timestamps = []

        root = BoxLayout(
            orientation="vertical",
            spacing=dp(8),
            padding=[dp(GUTTER_DP), 0, dp(GUTTER_DP), 0],
        )

        # Header: back button and title, 48dp tall.
        header = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(8))
        back = make_button("Back", on_release=self._back, height_dp=48)
        back.size_hint_x = None
        back.width = dp(96)
        self.title_label = make_label("", font_size=sp(18), bold=True, height_dp=48)
        header.add_widget(back)
        header.add_widget(self.title_label)
        root.add_widget(header)

        # Chart card: fills the rest of the screen.
        panel = BoxLayout(orientation="vertical", spacing=dp(6), padding=dp(10))
        apply_background(panel, CARD)

        self.summary_label = make_label("", font_size=sp(13), height_dp=22)
        panel.add_widget(self.summary_label)

        self.chart = ForecastChart(interactive=True, fill=True)
        self.chart.on_view_changed = self._refresh_labels
        panel.add_widget(self.chart)

        values_row = BoxLayout(size_hint_y=None, height=dp(20))
        self.axis_low = make_label("", font_size=sp(12), color=MUTED, height_dp=20)
        self.axis_high = make_label("", font_size=sp(12), color=MUTED, halign="right",
                                    height_dp=20)
        values_row.add_widget(self.axis_low)
        values_row.add_widget(self.axis_high)
        panel.add_widget(values_row)

        dates_row = BoxLayout(size_hint_y=None, height=dp(20))
        self.axis_start = make_label("", font_size=sp(12), color=MUTED, height_dp=20)
        self.axis_end = make_label("", font_size=sp(12), color=MUTED, halign="right",
                                   height_dp=20)
        dates_row.add_widget(self.axis_start)
        dates_row.add_widget(self.axis_end)
        panel.add_widget(dates_row)

        panel.add_widget(make_label(LEGEND_MARKUP, font_size=sp(11), color=MUTED,
                                    markup=True, height_dp=18))
        panel.add_widget(make_label(HINT, font_size=sp(11), color=MUTED, height_dp=18))

        controls = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(8))
        controls.add_widget(make_button("-", on_release=lambda *_: self.chart.zoom(ZOOM_STEP),
                                        color=CHIP, height_dp=48))
        controls.add_widget(make_button("+", on_release=lambda *_: self.chart.zoom(1.0 / ZOOM_STEP),
                                        color=CHIP, height_dp=48))
        controls.add_widget(make_button("Forecast",
                                        on_release=lambda *_: self.chart.focus_forecast(),
                                        color=CHIP, height_dp=48, font_size=sp(14)))
        controls.add_widget(make_button("Reset", on_release=lambda *_: self.chart.reset_view(),
                                        color=CHIP, height_dp=48, font_size=sp(14)))
        panel.add_widget(controls)

        root.add_widget(panel)
        self.add_widget(root)

    # -- public --------------------------------------------------------------

    def show_forecast(self, symbol, forecast):
        name = display_name(symbol)
        self.title_label.text = f"{name} forecast"

        if forecast is None:
            self.chart.clear()
            self._timestamps = []
            self.summary_label.text = f"No forecast for {name} yet. Refresh on the dashboard."
            self._refresh_labels()
            return

        attrs = forecast.attrs
        recent = attrs["recent_series"]          # up to 30 days of closes
        self._timestamps = list(recent["timestamp"]) + list(forecast["timestamp"])
        self.chart.set_series(
            recent["close"].tolist(),
            forecast["predicted_close"].tolist(),
            forecast["lower"].tolist(),
            forecast["upper"].tolist(),
            focus_bars=FOCUS_BARS,
        )

        pct = attrs.get("pct_change_7d")
        self.summary_label.text = (
            f"Now {fmt_price(attrs.get('last_price'))}   "
            f"7-day target {fmt_price(attrs.get('expected_price_7d'))} ({fmt_pct(pct)})"
        )
        self._refresh_labels()

    # -- internals -----------------------------------------------------------

    def _back(self, *_):
        self._on_back()

    def _refresh_labels(self):
        low, high = self.chart.value_range or (None, None)
        self.axis_low.text = f"Low {fmt_price(low)}" if low is not None else ""
        self.axis_high.text = f"High {fmt_price(high)}" if high is not None else ""

        visible = self.chart.visible_range()
        if visible is None or not self._timestamps:
            self.axis_start.text = ""
            self.axis_end.text = ""
            return

        last = len(self._timestamps) - 1
        first_i = max(0, min(last, int(round(visible[0]))))
        last_i = max(0, min(last, int(round(visible[1]))))
        self.axis_start.text = "From " + fmt_ts(self._timestamps[first_i], short=True)
        self.axis_end.text = "To " + fmt_ts(self._timestamps[last_i], short=True)