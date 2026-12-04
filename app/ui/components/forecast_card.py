"""
Coin card for the dashboard and reusable stat tiles for the detail screen.

Card layout (top to bottom):
  badge + name + subtitle        change tag
  big current price
  sparkline: recent closes (solid) and 7-day projection (dashed)
  stat row: 7-day target | last 4h bar
  odds row: chance of up/down after 4h | 1 day | 7 days
  footer: data source, or the first warning

Every child has an explicit height, and the card height is the sum of its
children, so nothing overlaps or clips.
"""

from kivy.graphics import Color, Line, Mesh
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.widget import Widget

from app.forecasting.direction import HORIZON_LABELS, HORIZONS
from app.ui.components.forecast_chart import PREVIEW_HISTORY_BARS
from app.ui.odds import fmt_odds, horizon_result, odds_direction
from app.ui.layout import (
    ACCENT,
    CARD,
    CARD_HI,
    DOWN,
    MUTED,
    TEXT,
    TILE_RADIUS_DP,
    UP,
    WARN,
    Tag,
    apply_background,
    change_color,
    coin_title,
    display_name,
    fmt_pct,
    fmt_price,
    fmt_ts,
    pair_label,
    make_label,
    tint,
)

SPARKLINE_HEIGHT_DP = 64
TAP_SLOP_DP = 10


def _flatten(points):
    flat = []
    for x, y in points:
        flat.append(x)
        flat.append(y)
    return flat


class Sparkline(Widget):
    """Recent closes as a solid line, the projection as a dashed line, and a soft fill."""

    def __init__(self, **kwargs):
        super().__init__(size_hint_y=None, height=dp(SPARKLINE_HEIGHT_DP), **kwargs)
        self._hist = []
        self._pred = []
        self.bind(pos=self._redraw, size=self._redraw)

    def set_values(self, history, projection):
        self._hist = list(history)
        self._pred = list(projection)
        self._redraw()

    def clear(self):
        self._hist, self._pred = [], []
        self._redraw()

    def _redraw(self, *_):
        self.canvas.clear()
        if len(self._hist) < 2:
            return
        values = self._hist + self._pred
        lo, hi = min(values), max(values)
        span = hi - lo if hi > lo else max(abs(hi) * 0.01, 1.0)
        lo -= span * 0.06
        hi += span * 0.06

        n_hist, n_pred = len(self._hist), len(self._pred)
        total = n_hist + n_pred - 1
        left, right = self.x + dp(2), self.right - dp(2)
        bottom, top = self.y + dp(4), self.top - dp(4)
        if right <= left or top <= bottom:
            return

        def px(i):
            return left + (right - left) * min(max(i / total, 0.0), 1.0)

        def py(v):
            return bottom + (top - bottom) * min(max((v - lo) / (hi - lo), 0.0), 1.0)

        actual = [(px(i), py(v)) for i, v in enumerate(self._hist)]
        with self.canvas:
            # Soft fill under the actual line.
            Color(*tint(ACCENT, 0.10))
            verts, idx = [], []
            for k, (x, y) in enumerate(actual):
                verts += [x, y, 0, 0, x, bottom, 0, 0]
                if k > 0:
                    a, b = 2 * (k - 1), 2 * (k - 1) + 1
                    c, d = 2 * k, 2 * k + 1
                    idx += [a, b, c, b, d, c]
            if idx:
                Mesh(vertices=verts, indices=idx, mode="triangles")

            Color(*ACCENT)
            Line(points=_flatten(actual), width=dp(1.6))

            if self._pred:
                start = (px(n_hist - 1), py(self._hist[-1]))
                projection = [start] + [(px(n_hist + j), py(v)) for j, v in enumerate(self._pred)]
                Color(*UP)
                Line(points=_flatten(projection), width=dp(1.6),
                     dash_length=dp(4), dash_offset=dp(2))


class MetricTile(BoxLayout):
    """Small rounded tile: caption above value. Used on cards and the detail screen."""

    def __init__(self, caption, height_dp=54, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            height=dp(height_dp),
            padding=[dp(10), dp(6), dp(10), dp(6)],
            **kwargs,
        )
        apply_background(self, CARD_HI, radius_dp=TILE_RADIUS_DP)
        self.caption = make_label(caption, font_size=sp(11), color=MUTED, height_dp=16)
        self.value = make_label("--", font_size=sp(16), bold=True, height_dp=24)
        self.add_widget(self.caption)
        self.add_widget(self.value)

    def set_value(self, text, color=TEXT):
        self.value.text = text
        self.value.color = color


class ForecastCard(BoxLayout):
    def __init__(self, symbol, on_press=None, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            padding=dp(16),
            spacing=dp(10),
            **kwargs,
        )
        self.symbol = symbol
        self._on_press = on_press
        self._down_pos = None
        apply_background(self, CARD)
        self.bind(minimum_height=self.setter("height"))

        # Row 1: badge, name, and change tag.
        top = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(10))
        badge = Tag(display_name(symbol)[:3], fill=tint(ACCENT, 0.18), text_color=ACCENT,
                    font_size=sp(12), radius_dp=12, height_dp=40)
        badge.size_hint_x = None
        badge.width = dp(44)
        names = BoxLayout(orientation="vertical", size_hint_x=1)
        names.add_widget(make_label(coin_title(symbol), font_size=sp(16), bold=True,
                                    height_dp=22))
        names.add_widget(make_label(f"{pair_label(symbol)} · 4h bars",
                                    font_size=sp(11), color=MUTED, height_dp=16))
        self.change_tag = Tag("--", fill=CARD_HI, text_color=MUTED, height_dp=28,
                              font_size=sp(13), radius_dp=14)
        self.change_tag.size_hint_x = None
        self.change_tag.width = dp(104)
        self.change_tag.pos_hint = {"center_y": 0.5}
        top.add_widget(badge)
        top.add_widget(names)
        top.add_widget(self.change_tag)
        self.add_widget(top)

        # Row 2: big price.
        self.price_label = make_label("--", font_size=sp(26), bold=True, height_dp=34)
        self.add_widget(self.price_label)

        # Row 3: sparkline.
        self.sparkline = Sparkline()
        self.add_widget(self.sparkline)

        # Row 4: stat tiles.
        stats = BoxLayout(size_hint_y=None, height=dp(54), spacing=dp(8))
        self.target_tile = MetricTile("7-day target", height_dp=54)
        self.bar_tile = MetricTile("Last 4h bar", height_dp=54)
        stats.add_widget(self.target_tile)
        stats.add_widget(self.bar_tile)
        self.add_widget(stats)

        # Row 5: chance of up or down. Coloured only when the edge is clear.
        odds = BoxLayout(size_hint_y=None, height=dp(54), spacing=dp(8))
        self.odds_tiles = {}
        for horizon in HORIZONS:
            tile = MetricTile(HORIZON_LABELS[horizon], height_dp=54)
            self.odds_tiles[horizon] = tile
            odds.add_widget(tile)
        self.add_widget(odds)

        # Row 6: footer.
        self.footer = make_label("Loading...", font_size=sp(11), color=MUTED, height_dp=16)
        self.add_widget(self.footer)

    # -- data ---------------------------------------------------------------

    def update(self, forecast):
        if forecast is None:
            self.price_label.text = "--"
            self.change_tag.set_fill(CARD_HI, text_color=MUTED)
            self.change_tag.text = "No forecast"
            self.sparkline.clear()
            self.target_tile.set_value("--")
            self.bar_tile.set_value("--")
            for tile in self.odds_tiles.values():
                tile.set_value("--")
            self.footer.text = "Tap Refresh Forecast to load."
            self.footer.color = MUTED
            return

        a = forecast.attrs
        pct = a.get("pct_change_7d")
        colour = change_color(pct)
        self.price_label.text = fmt_price(a.get("last_price"))
        self.change_tag.text = f"7d {fmt_pct(pct)}"
        self.change_tag.set_fill(tint(colour, 0.16), text_color=colour)

        # The forecast may carry 30 days of history for the expanded chart;
        # the card sparkline shows only the last 7 days.
        recent = a["recent_series"]["close"].tolist()[-PREVIEW_HISTORY_BARS:]
        projection = forecast["predicted_close"].tolist()
        self.sparkline.set_values(recent, projection)

        self.target_tile.set_value(fmt_price(a.get("expected_price_7d")), colour)
        self.bar_tile.set_value(fmt_ts(a.get("last_timestamp"), short=True))

        direction = a.get("direction")
        for horizon, tile in self.odds_tiles.items():
            result = horizon_result(direction, horizon)
            call = odds_direction(result)
            tile.set_value(fmt_odds(result) if result else "n/a",
                           UP if call > 0 else DOWN if call < 0 else MUTED)

        warnings = a.get("warnings") or []
        source = a.get("data_source", "unknown")
        model = a.get("model_label")
        if warnings:
            self.footer.text = f"{source} · {warnings[0]}"
            self.footer.color = WARN
        else:
            self.footer.text = f"{model} · {source}" if model else f"Source: {source}"
            self.footer.color = MUTED

    # -- tap detection (drags never count as taps) -----------------------------

    def on_touch_down(self, touch):
        if self.collide_point(*touch.pos):
            self._down_pos = touch.pos
        return super().on_touch_down(touch)

    def on_touch_up(self, touch):
        down = self._down_pos
        self._down_pos = None
        if (down is not None and self._on_press is not None
                and self.collide_point(*touch.pos)
                and abs(touch.x - down[0]) < dp(TAP_SLOP_DP)
                and abs(touch.y - down[1]) < dp(TAP_SLOP_DP)):
            self._on_press(self.symbol)
            return True
        return super().on_touch_up(touch)
