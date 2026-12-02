"""
Price + 7-day forecast chart.

ForecastChart draws only inside its own bounds. Every point is clamped to the
plot rectangle, so a wide uncertainty band can never spill onto neighbouring
widgets. Axis values, dates, and the legend are separate Labels in fixed rows
below the plot, so they cannot overlap the line.

ChartPanel stacks title, plot, axis rows, and legend with explicit heights.
"""

from kivy.graphics import Color, Line, Mesh
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.widget import Widget

from app.ui.layout import (
    ACCENT,
    BAND,
    CARD,
    MUTED,
    UP,
    apply_background,
    fmt_price,
    fmt_ts,
    make_label,
)

PLOT_HEIGHT_DP = 220
LEGEND_MARKUP = (
    "[color=5cb8ff]Actual[/color]      "
    "[color=45d98c]Forecast[/color]      "
    "[color=5cb8ff]Shaded: approx. 95% range[/color]"
)


def _flatten(points):
    flat = []
    for x, y in points:
        flat.append(x)
        flat.append(y)
    return flat


class ForecastChart(Widget):
    def __init__(self, **kwargs):
        super().__init__(size_hint_y=None, height=dp(PLOT_HEIGHT_DP), **kwargs)
        self._series = None
        self.value_range = None  # (min, max) of actual + forecast prices
        self.bind(pos=self._redraw, size=self._redraw)

    def set_series(self, history, forecast, lower, upper):
        self._series = (list(history), list(forecast), list(lower), list(upper))
        self._redraw()

    def clear(self):
        self._series = None
        self.value_range = None
        self.canvas.clear()

    def _redraw(self, *_):
        self.canvas.clear()
        if not self._series:
            return

        hist, pred, lower, upper = self._series
        n_hist, n_pred = len(hist), len(pred)
        if n_hist < 2 or n_pred < 1:
            return

        values = hist + pred
        raw_min, raw_max = min(values), max(values)
        self.value_range = (raw_min, raw_max)

        span = raw_max - raw_min
        pad = span * 0.08 if span > 0 else max(abs(raw_max) * 0.01, 1.0)
        lo_s, hi_s = raw_min - pad, raw_max + pad

        left, right = self.x + dp(6), self.right - dp(6)
        bottom, top = self.y + dp(8), self.top - dp(8)
        if right <= left or top <= bottom:
            return

        last_index = n_hist + n_pred - 1

        def px(i):
            return left + (right - left) * i / last_index

        def py(v):
            t = (v - lo_s) / (hi_s - lo_s)
            return bottom + (top - bottom) * min(max(t, 0.0), 1.0)

        with self.canvas:
            # Horizontal grid lines at quartiles.
            Color(1, 1, 1, 0.07)
            for frac in (0.25, 0.5, 0.75):
                y = bottom + (top - bottom) * frac
                Line(points=[left, y, right, y], width=dp(1))

            # Divider between actual and forecast.
            x_div = px(n_hist - 1)
            Color(1, 1, 1, 0.15)
            Line(points=[x_div, bottom, x_div, top], width=dp(1))

            # Uncertainty band as a triangle strip.
            if len(lower) == n_pred and len(upper) == n_pred:
                verts, idx = [], []
                for j in range(n_pred):
                    x = px(n_hist + j)
                    verts += [x, py(lower[j]), 0, 0, x, py(upper[j]), 0, 0]
                    if j > 0:
                        a, b = 2 * (j - 1), 2 * (j - 1) + 1
                        c, d = 2 * j, 2 * j + 1
                        idx += [a, b, c, b, d, c]
                if idx:
                    Color(*BAND)
                    Mesh(vertices=verts, indices=idx, mode="triangles")

            # Actual price line.
            Color(*ACCENT)
            actual = [(px(i), py(v)) for i, v in enumerate(hist)]
            Line(points=_flatten(actual), width=dp(1.8))

            # Forecast line, dashed, starting from the last actual close.
            forecast_pts = [(px(n_hist - 1), py(hist[-1]))]
            forecast_pts += [(px(n_hist + j), py(v)) for j, v in enumerate(pred)]
            Color(*UP)
            Line(points=_flatten(forecast_pts), width=dp(2),
                 dash_length=dp(6), dash_offset=dp(3))


class ChartPanel(BoxLayout):
    """Card containing the title, plot, axis labels, and legend."""

    def __init__(self, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            padding=dp(12),
            spacing=dp(6),
            **kwargs,
        )
        apply_background(self, CARD)
        self.bind(minimum_height=self.setter("height"))

        self.title = make_label("", font_size=None, bold=True, height_dp=24)
        self.chart = ForecastChart()

        values_row = BoxLayout(size_hint_y=None, height=dp(20))
        self.axis_low = make_label("", font_size=None, color=MUTED, height_dp=20)
        self.axis_high = make_label("", font_size=None, color=MUTED, halign="right",
                                    height_dp=20)
        values_row.add_widget(self.axis_low)
        values_row.add_widget(self.axis_high)

        dates_row = BoxLayout(size_hint_y=None, height=dp(20))
        self.axis_start = make_label("", font_size=None, color=MUTED, height_dp=20)
        self.axis_end = make_label("", font_size=None, color=MUTED, halign="right",
                                   height_dp=20)
        dates_row.add_widget(self.axis_start)
        dates_row.add_widget(self.axis_end)

        legend = make_label(LEGEND_MARKUP, font_size=None, color=MUTED, markup=True,
                            height_dp=20)

        for widget in (self.title, self.chart, values_row, dates_row, legend):
            self.add_widget(widget)

    def show_forecast(self, title, forecast):
        """Show a forecast, or an empty state when forecast is None."""
        self.title.text = title
        if forecast is None:
            self.chart.clear()
            for lbl in (self.axis_low, self.axis_high, self.axis_start, self.axis_end):
                lbl.text = ""
            return

        recent = forecast.attrs["recent_series"]
        hist = recent["close"].tolist()
        pred = forecast["predicted_close"].tolist()
        lower = forecast["lower"].tolist()
        upper = forecast["upper"].tolist()

        self.chart.set_series(hist, pred, lower, upper)
        low, high = self.chart.value_range or (None, None)
        self.axis_low.text = f"Low {fmt_price(low)}"
        self.axis_high.text = f"High {fmt_price(high)}"
        self.axis_start.text = fmt_ts(recent["timestamp"].iloc[0], short=True)
        self.axis_end.text = "7-day end " + fmt_ts(forecast["timestamp"].iloc[-1], short=True)