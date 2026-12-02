"""Coin selector: one equal-width chip per asset, fixed 48dp height."""

from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout

from app.ui.layout import CHIP, CHIP_ACTIVE, MUTED, TEXT, display_name, make_button


class AssetSelector(BoxLayout):
    def __init__(self, assets, on_select, selected=None, **kwargs):
        super().__init__(
            orientation="horizontal",
            size_hint_y=None,
            height=dp(48),
            spacing=dp(8),
            **kwargs,
        )
        self._on_select = on_select
        self._chips = {}

        for symbol in assets:
            chip = make_button(
                display_name(symbol),
                on_release=lambda *_, s=symbol: self._pick(s),
                color=CHIP,
                height_dp=48,
            )
            self._chips[symbol] = chip
            self.add_widget(chip)

        self.set_selected(selected or assets[0])

    def set_selected(self, symbol):
        for key, chip in self._chips.items():
            active = key == symbol
            chip.background_color = CHIP_ACTIVE if active else CHIP
            chip.color = TEXT if active else MUTED

    def _pick(self, symbol):
        self.set_selected(symbol)
        self._on_select(symbol)