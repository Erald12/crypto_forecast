"""
Design system: palette, rounded surfaces, buttons and tags, text helpers,
number formatting, and a scroll column.

Layout rules (Vivo Y27, Android 15, portrait):
  * Every label, button, tag and chart has an explicit dp height.
  * Vertical stacks are BoxLayouts whose minimum_height follows their children.
  * Anything taller than the screen lives in a ScrollView.
  * Single-line text shortens with an ellipsis instead of overflowing.
  * Status and gesture bar clearance is applied in main.py, not here.

Sizes are stored as plain numbers and converted with dp()/sp() at call time.
Calling dp() at import time can run before Kivy's metrics are ready.
"""

from kivy.graphics import Color, RoundedRectangle
from kivy.metrics import dp, sp
from kivy.uix.behaviors import ButtonBehavior
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput

# -- palette ----------------------------------------------------------------

BG = (0.035, 0.043, 0.063, 1)          # app background
CARD = (0.082, 0.094, 0.125, 1)        # card surface
CARD_HI = (0.118, 0.133, 0.176, 1)     # raised surface: chips, tiles, tracks
CHIP = CARD_HI
CHIP_ACTIVE = (0.22, 0.45, 0.95, 1)    # selected segment
BUTTON = (0.25, 0.52, 1.00, 1)         # primary action
BUTTON_BUSY = (0.20, 0.23, 0.30, 1)    # primary action while loading
TEXT = (0.95, 0.96, 0.98, 1)
MUTED = (0.58, 0.63, 0.72, 1)
ACCENT = (0.38, 0.66, 1.00, 1)         # actual price line
UP = (0.22, 0.87, 0.58, 1)             # gains and projection
DOWN = (1.00, 0.42, 0.45, 1)           # losses
WARN = (1.00, 0.78, 0.38, 1)
BAND = (0.38, 0.66, 1.00, 0.16)        # uncertainty band

# -- sizing (dp numbers, converted at runtime) -------------------------------

GUTTER_DP = 14
CARD_RADIUS_DP = 18
TILE_RADIUS_DP = 12
BUTTON_RADIUS_DP = 14
SECTION_GAP_DP = 14

COIN_TITLES = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "BNB": "BNB", "SOL": "Solana",
    "XRP": "XRP", "ADA": "Cardano", "DOGE": "Dogecoin", "TRX": "TRON",
    "LINK": "Chainlink", "AVAX": "Avalanche", "DOT": "Polkadot", "LTC": "Litecoin",
}
# Quote assets Binance pairs end with, tried longest first.
QUOTE_ASSETS = sorted(
    ("USDT", "USDC", "FDUSD", "TUSD", "BUSD", "USDP", "DAI", "EUR", "TRY", "BRL",
     "BTC", "ETH", "BNB", "USD"),
    key=len, reverse=True,
)


# -- formatting -------------------------------------------------------------

def split_symbol(symbol):
    """'BTCUSDT' -> ('BTC', 'USDT'). 'ETH-USD' -> ('ETH', 'USD'). Unknown quote -> (symbol, '')."""
    text = str(symbol).upper().replace("-", "").replace("/", "")
    for quote in QUOTE_ASSETS:
        if text.endswith(quote) and len(text) > len(quote):
            return text[:-len(quote)], quote
    return text, ""


def display_name(symbol):
    """'BTCUSDT' -> 'BTC'."""
    return split_symbol(symbol)[0]


def coin_title(symbol):
    return COIN_TITLES.get(display_name(symbol), display_name(symbol))


def pair_label(symbol):
    """'BTCUSDT' -> 'BTC / USDT'."""
    base, quote = split_symbol(symbol)
    return f"{base} / {quote or 'USD'}"


def fmt_price(value):
    if value is None:
        return "--"
    if abs(value) >= 1:
        return f"${value:,.2f}"
    if abs(value) >= 0.01:
        return f"${value:,.4f}"
    return f"${value:.8f}"


def fmt_pct(value):
    if value is None:
        return "--"
    return f"{value:+.2f}%"


def fmt_ts(ts, short=False):
    """Format a pandas/datetime timestamp as UTC text."""
    if ts is None:
        return "--"
    if short:
        return f"{ts:%m-%d %H:%M} UTC"
    return f"{ts:%Y-%m-%d %H:%M} UTC"


def change_color(pct):
    if pct is None:
        return MUTED
    return UP if pct >= 0 else DOWN


def tint(color, alpha):
    """Same colour with a new alpha, for tags and subtle fills."""
    return (color[0], color[1], color[2], alpha)


# -- surfaces ---------------------------------------------------------------

def _paint(widget, fill, radius_dp):
    widget.canvas.before.clear()
    with widget.canvas.before:
        Color(*fill)
        RoundedRectangle(pos=widget.pos, size=widget.size, radius=[dp(radius_dp)])


def apply_background(widget, color, radius_dp=CARD_RADIUS_DP):
    """Paint a rounded card behind a widget and keep it in sync with its size."""
    with widget.canvas.before:
        Color(*color)
        rect = RoundedRectangle(pos=widget.pos, size=widget.size,
                                radius=[dp(radius_dp)])

    def _sync(*_):
        rect.pos = widget.pos
        rect.size = widget.size

    widget.bind(pos=_sync, size=_sync)
    return rect


def _set_text_size(instance, size):
    instance.text_size = (size[0], size[1])


# -- text --------------------------------------------------------------------

def make_label(text="", font_size=None, color=TEXT, bold=False,
               halign="left", height_dp=24, markup=False):
    """Single-line label with an explicit height. Overflow is shortened, not clipped."""
    lbl = Label(
        text=text,
        font_size=font_size or sp(15),
        color=color,
        bold=bold,
        halign=halign,
        valign="middle",
        markup=markup,
        max_lines=1,
        shorten=True,
        shorten_from="right",
        size_hint_y=None,
        height=dp(height_dp),
    )
    lbl.bind(size=_set_text_size)
    return lbl


def make_paragraph(text, font_size=None, color=TEXT):
    """Multi-line label whose height follows its wrapped text."""
    lbl = Label(
        text=text,
        font_size=font_size or sp(14),
        color=color,
        halign="left",
        valign="top",
        size_hint_y=None,
    )
    lbl.bind(width=lambda inst, w: setattr(inst, "text_size", (w, None)))
    lbl.bind(texture_size=lambda inst, ts: setattr(inst, "height", ts[1] + dp(4)))
    return lbl


# -- tags and buttons --------------------------------------------------------

class Tag(Label):
    """Small rounded label, e.g. the change badge or a coin badge."""

    def __init__(self, text="", fill=CARD_HI, text_color=TEXT, font_size=None,
                 radius_dp=10, height_dp=24, **kwargs):
        super().__init__(
            text=text,
            font_size=font_size or sp(12),
            bold=True,
            color=text_color,
            halign="center",
            valign="middle",
            max_lines=1,
            shorten=True,
            shorten_from="right",
            size_hint_y=None,
            height=dp(height_dp),
            **kwargs,
        )
        self._fill = fill
        self._radius = radius_dp
        self.bind(size=self._on_size, pos=self._on_size)

    def set_fill(self, fill, text_color=None):
        self._fill = fill
        if text_color is not None:
            self.color = text_color
        _paint(self, self._fill, self._radius)

    def _on_size(self, *_):
        self.text_size = (self.width, self.height)
        _paint(self, self._fill, self._radius)


class RoundButton(ButtonBehavior, Label):
    """Pressable rounded button. Darkens while pressed and respects disabled."""

    def __init__(self, text="", on_release=None, color=BUTTON, text_color=TEXT,
                 height_dp=48, font_size=None, radius_dp=BUTTON_RADIUS_DP, **kwargs):
        super().__init__(
            text=text,
            font_size=font_size or sp(16),
            bold=True,
            color=text_color,
            halign="center",
            valign="middle",
            max_lines=1,
            shorten=True,
            shorten_from="right",
            size_hint_y=None,
            height=dp(height_dp),
            **kwargs,
        )
        self._fill = color
        self._radius = radius_dp
        self.bind(size=self._layout, pos=self._layout, state=self._layout)
        if on_release is not None:
            self.bind(on_release=on_release)
        self._layout()

    def set_fill(self, fill, text_color=None):
        self._fill = fill
        if text_color is not None:
            self.color = text_color
        self._layout()

    def _layout(self, *_):
        self.text_size = (self.width, self.height)
        fill = self._fill
        if self.state == "down":
            fill = (fill[0] * 0.82, fill[1] * 0.82, fill[2] * 0.82, fill[3])
        _paint(self, fill, self._radius)


def make_button(text, on_release, color=BUTTON, height_dp=48, font_size=None):
    """Primary-style rounded button. Same signature as before, so callers keep working."""
    return RoundButton(text=text, on_release=on_release, color=color,
                       height_dp=height_dp, font_size=font_size)


# -- text input --------------------------------------------------------------

def make_input(text="", hint="", height_dp=44, font_size=None):
    """Single-line text field in the app's dark style, with an explicit height."""
    return TextInput(
        text=text,
        hint_text=hint,
        multiline=False,
        write_tab=False,
        size_hint_y=None,
        height=dp(height_dp),
        font_size=font_size or sp(15),
        foreground_color=TEXT,
        hint_text_color=MUTED,
        cursor_color=ACCENT,
        selection_color=(0.25, 0.52, 1.00, 0.35),
        background_normal="",
        background_active="",
        background_disabled_normal="",
        background_color=CARD_HI,
        disabled_foreground_color=MUTED,
        padding=[dp(12), dp(12), dp(12), dp(0)],
    )


# -- scrolling ---------------------------------------------------------------

def scroll_column(spacing_dp=SECTION_GAP_DP):
    """
    Vertical ScrollView whose content column grows with its children.
    Returns (scroll_view, content_column). Add widgets to content_column.
    """
    scroll = ScrollView(do_scroll_x=False, bar_width=dp(3), size_hint=(1, 1))
    content = BoxLayout(
        orientation="vertical",
        size_hint_y=None,
        spacing=dp(spacing_dp),
        padding=[dp(GUTTER_DP), dp(8), dp(GUTTER_DP), dp(32)],
    )
    content.bind(minimum_height=content.setter("height"))
    scroll.add_widget(content)
    return scroll, content
