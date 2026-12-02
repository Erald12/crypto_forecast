"""
Summary card for one asset: current price, 7-day target, projected % change,
and the last 4h bar timestamp, plus a source/warning footer.

Every child has an explicit height and the card height is the sum of its
children, so nothing overlaps or clips at any font scale.
"""

from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout

from app.ui.layout import (
    CARD,
    MUTED,
    TEXT,
    WARN,
    apply_background,
    change_color,
    display_name,
    fmt_pct,
    fmt_price,
    fmt_ts,
    make_label,
)

TILE_HEIGHT_DP = 48
TAP_SLOP_DP = 10


class MetricTile(BoxLayout):
    """Caption above value, both with explicit heights (48dp total)."""

    def __init__(self, caption, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            height=dp(TILE_HEIGHT_DP),
            **kwargs,
        )
        self.caption = make_label(caption, font_size=sp(12), color=MUTED, height_dp=18)
        self.value = make_label("--", font_size=sp(17), bold=True, height_dp=30)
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
            padding=dp(12),
            spacing=dp(6),
            **kwargs,
        )
        self.symbol = symbol
        self._on_press = on_press
        self._down_pos = None
        apply_background(self, CARD)
        self.bind(minimum_height=self.setter("height"))

        header = BoxLayout(size_hint_y=None, height=dp(24), spacing=dp(8))
        self.name_label = make_label(display_name(symbol), font_size=sp(17), bold=True,
                                     height_dp=24)
        self.name_label.size_hint_x = 0.6
        self.tag_label = make_label("Details  >", font_size=sp(12), color=MUTED,
                                    halign="right", height_dp=24)
        self.tag_label.size_hint_x = 0.4
        header.add_widget(self.name_label)
        header.add_widget(self.tag_label)
        self.add_widget(header)

        grid = GridLayout(cols=2, size_hint_y=None, spacing=dp(6))
        grid.bind(minimum_height=grid.setter("height"))
        self.price_tile = MetricTile("Current price")
        self.target_tile = MetricTile("7-day target")
        self.change_tile = MetricTile("Projected change")
        self.bar_tile = MetricTile("Last 4h bar")
        for tile in (self.price_tile, self.target_tile, self.change_tile, self.bar_tile):
            grid.add_widget(tile)
        self.add_widget(grid)

        self.footer = make_label("Loading...", font_size=sp(11), color=MUTED, height_dp=18)
        self.add_widget(self.footer)

    # -- data ---------------------------------------------------------------

    def update(self, forecast):
        if forecast is None:
            self.price_tile.set_value("--")
            self.target_tile.set_value("--")
            self.change_tile.set_value("--", MUTED)
            self.bar_tile.set_value("--")
            self.footer.text = "No forecast yet. Tap Refresh Forecast."
            self.footer.color = MUTED
            return

        a = forecast.attrs
        pct = a.get("pct_change_7d")
        self.price_tile.set_value(fmt_price(a.get("last_price")))
        self.target_tile.set_value(fmt_price(a.get("expected_price_7d")))
        self.change_tile.set_value(fmt_pct(pct), change_color(pct))
        self.bar_tile.set_value(fmt_ts(a.get("last_timestamp"), short=True))

        warnings = a.get("warnings") or []
        source = a.get("data_source", "unknown")
        if warnings:
            self.footer.text = f"{source} · {warnings[0]}"
            self.footer.color = WARN
        else:
            self.footer.text = f"Source: {source}"
            self.footer.color = MUTED

    # -- tap detection (ignores drags so scrolling never opens details) ------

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