"""
Segmented coin selector (BTC / ETH / BNB).

A rounded track holds one equal-width segment per coin. The active segment is
filled with the accent colour. Height is fixed at 46dp, and the segments fill
the track width.
"""

from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.widget import Widget

from app.ui.layout import (
    CARD_HI,
    CHIP_ACTIVE,
    MUTED,
    TEXT,
    RoundButton,
    apply_background,
    display_name,
)

TRACK_HEIGHT_DP = 46
TRACK_PADDING_DP = 4
SEGMENT_RADIUS_DP = 11


class AssetSelector(BoxLayout):
    def __init__(self, assets, on_select, selected=None, **kwargs):
        super().__init__(
            orientation="horizontal",
            size_hint_y=None,
            height=dp(TRACK_HEIGHT_DP),
            padding=dp(TRACK_PADDING_DP),
            spacing=dp(TRACK_PADDING_DP),
            **kwargs,
        )
        apply_background(self, CARD_HI, radius_dp=TRACK_HEIGHT_DP / 2)
        self._on_select = on_select
        self._segments = {}

        for symbol in assets:
            segment = RoundButton(
                text=display_name(symbol),
                on_release=lambda *_, s=symbol: self._pick(s),
                color=CARD_HI,
                text_color=MUTED,
                height_dp=TRACK_HEIGHT_DP - 2 * TRACK_PADDING_DP,
                font_size=None,
                radius_dp=SEGMENT_RADIUS_DP,
            )
            self._segments[symbol] = segment
            self.add_widget(segment)

        self.set_selected(selected or assets[0])

    def set_selected(self, symbol):
        for key, segment in self._segments.items():
            active = key == symbol
            segment.set_fill(CHIP_ACTIVE if active else CARD_HI,
                             text_color=TEXT if active else MUTED)

    def _pick(self, symbol):
        self.set_selected(symbol)
        self._on_select(symbol)