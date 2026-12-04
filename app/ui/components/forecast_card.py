"""
Coin card for the dashboard and reusable stat tiles for the detail screen.

Card layout (top to bottom):
  badge + name + subtitle        7-day change tag
  big current price (counts up to its value)
  sparkline: recent closes (solid) and 7-day projection (dashed)
  verdict: one headline ("Leaning up this week") and how far to trust it
  up/down odds bar for the horizon the headline is about
  footer: the first warning, or a hint that the card opens the details

While data loads, the body is swapped for shimmering placeholders of the same
height, so nothing jumps when the numbers arrive. The full stat tiles and every
horizon's odds live on the detail screen.

Every child has an explicit height, and the card height is the sum of its
children, so nothing overlaps or clips.
"""

from kivy.animation import Animation
from kivy.graphics import Color, Line, Mesh
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.widget import Widget

from app.ui.components.forecast_chart import PREVIEW_HISTORY_BARS
from app.ui.components.odds_bar import BAR_HEIGHT_DP, OddsBar
from app.ui.motion import Shimmer, count_up
from app.ui.odds import horizon_result, verdict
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


VERDICT_HEIGHT_DP = 38
PRICE_HEIGHT_DP = 36
FOOTER_HEIGHT_DP = 16
BODY_SPACING_DP = 10
BUSY_OPACITY = 0.6


def _slot(slot_dp, height_dp, width_hint=1.0, radius_dp=8):
    """A fixed-height row holding one centred Shimmer. Returns (row, shimmer)."""
    shimmer = Shimmer(height_dp=height_dp, radius_dp=radius_dp, width_hint=width_hint)
    row = BoxLayout(orientation="vertical", size_hint_y=None, height=dp(slot_dp),
                    padding=[0, dp(max(slot_dp - height_dp, 0) / 2.0)])
    row.add_widget(shimmer)
    return row, shimmer


def _column(spacing_dp=BODY_SPACING_DP):
    box = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(spacing_dp))
    box.bind(minimum_height=box.setter("height"))
    return box


class ForecastCard(BoxLayout):
    def __init__(self, symbol, on_press=None, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            padding=dp(16),
            spacing=dp(12),
            **kwargs,
        )
        self.symbol = symbol
        self._on_press = on_press
        self._down_pos = None
        self._has_data = False
        self._loading = False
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

        # Body: real content or the loading skeleton, never both.
        self.holder = _column(0)
        self.add_widget(self.holder)
        self.content_box = self._build_content()
        self.skeleton_box, self._shimmers = self._build_skeleton()
        self.holder.add_widget(self.content_box)

    # -- construction ----------------------------------------------------------

    def _build_content(self):
        box = _column()
        self.price_label = make_label("--", font_size=sp(28), bold=True,
                                      height_dp=PRICE_HEIGHT_DP)
        box.add_widget(self.price_label)

        self.sparkline = Sparkline()
        box.add_widget(self.sparkline)

        verdict_box = BoxLayout(orientation="vertical", size_hint_y=None,
                                height=dp(VERDICT_HEIGHT_DP))
        self.verdict_label = make_label("No forecast yet", font_size=sp(15), bold=True,
                                        height_dp=22)
        self.verdict_detail = make_label("Tap Refresh to load.", font_size=sp(11),
                                         color=MUTED, height_dp=16)
        verdict_box.add_widget(self.verdict_label)
        verdict_box.add_widget(self.verdict_detail)
        box.add_widget(verdict_box)

        self.odds_bar = OddsBar()
        box.add_widget(self.odds_bar)

        self.footer = make_label("", font_size=sp(11), color=MUTED, height_dp=FOOTER_HEIGHT_DP)
        box.add_widget(self.footer)
        return box

    def _build_skeleton(self):
        """Placeholders with the same total height as the content."""
        box = _column()
        rows = [
            _slot(PRICE_HEIGHT_DP, 24, width_hint=0.45),
            _slot(SPARKLINE_HEIGHT_DP, SPARKLINE_HEIGHT_DP, radius_dp=10),
            _slot(VERDICT_HEIGHT_DP, 18, width_hint=0.7),
            _slot(BAR_HEIGHT_DP, 10, radius_dp=5),
            _slot(FOOTER_HEIGHT_DP, 8, width_hint=0.3, radius_dp=4),
        ]
        shimmers = []
        for row, shimmer in rows:
            box.add_widget(row)
            shimmers.append(shimmer)
        return box, shimmers

    # -- loading state ---------------------------------------------------------

    def set_loading(self, loading):
        """Skeleton while the first data loads; a gentle dim while a refresh replaces old data."""
        self._loading = bool(loading)
        if self._loading and not self._has_data:
            self._show(self.skeleton_box)
            for shimmer in self._shimmers:
                shimmer.start()
        else:
            self._stop_shimmer()
            self._show(self.content_box)
        dim = self._loading and self._has_data
        Animation.cancel_all(self, "opacity")
        Animation(opacity=BUSY_OPACITY if dim else 1.0, duration=0.2).start(self)

    def _stop_shimmer(self):
        for shimmer in self._shimmers:
            shimmer.stop()

    def _show(self, box):
        if self.holder.children and self.holder.children[0] is box:
            return
        self.holder.clear_widgets()
        self.holder.add_widget(box)

    # -- data ---------------------------------------------------------------

    def update(self, forecast):
        if forecast is None:
            self._has_data = False
            self.change_tag.set_fill(CARD_HI, text_color=MUTED)
            self.change_tag.text = "No forecast"
            count_up(self.price_label, None, fmt_price)
            self.sparkline.clear()
            self.verdict_label.text = "No forecast yet"
            self.verdict_label.color = MUTED
            self.verdict_detail.text = "Tap Refresh to load."
            self.odds_bar.set_odds(None, animate=False)
            self.footer.text = ""
            if not self._loading:
                self._stop_shimmer()
                self._show(self.content_box)
            return

        self._has_data = True
        self._stop_shimmer()
        self._show(self.content_box)

        a = forecast.attrs
        pct = a.get("pct_change_7d")
        colour = change_color(pct)
        count_up(self.price_label, a.get("last_price"), fmt_price)
        self.change_tag.text = f"7d {fmt_pct(pct)}"
        self.change_tag.set_fill(tint(colour, 0.16), text_color=colour)

        # The forecast may carry 30 days of history for the expanded chart;
        # the card sparkline shows only the last 7 days.
        recent = a["recent_series"]["close"].tolist()[-PREVIEW_HISTORY_BARS:]
        projection = forecast["predicted_close"].tolist()
        self.sparkline.set_values(recent, projection)

        direction = a.get("direction")
        call = verdict(direction)
        self.verdict_label.text = call["headline"]
        self.verdict_label.color = UP if call["tone"] > 0 else DOWN if call["tone"] < 0 else TEXT
        self.verdict_detail.text = call["detail"]
        shown = horizon_result(direction, call["horizon"]) if call["horizon"] else None
        self.odds_bar.set_odds(shown)

        warnings = a.get("warnings") or []
        if warnings:
            self.footer.text = warnings[0]
            self.footer.color = WARN
        else:
            self.footer.text = "Tap for details"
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
