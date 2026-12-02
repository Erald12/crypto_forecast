"""
Shared theme, sizing, and widget helpers for the dashboard UI.

Layout rules used throughout the UI (Vivo Y27, Android 15, portrait):
  * Every label, button, chip, and chart has an explicit dp height.
  * Vertical stacks are BoxLayouts whose minimum_height is bound to height,
    so a stack is always exactly as tall as its children.
  * Anything that can exceed one screen lives in a ScrollView whose content
    height follows its children.
  * Single-line labels shorten with an ellipsis instead of clipping or wrapping
    into the next widget.
  * Status bar and gesture bar clearance is applied by main.py to the root
    container; screens only add horizontal gutters and a bottom spacer.

Sizes are stored as plain numbers and wrapped in dp()/sp() at call time.
Calling dp() at import time can run before Kivy's window metrics are ready,
which gives wrong sizes on high-density screens.
"""

from kivy.graphics import Color, RoundedRectangle
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView

# -- theme ------------------------------------------------------------------

BG = (0.05, 0.06, 0.08, 1)
CARD = (0.10, 0.11, 0.14, 1)
CHIP = (0.16, 0.18, 0.22, 1)
CHIP_ACTIVE = (0.22, 0.45, 0.85, 1)
BUTTON = (0.20, 0.50, 0.95, 1)
BUTTON_BUSY = (0.25, 0.28, 0.34, 1)
TEXT = (0.94, 0.95, 0.97, 1)
MUTED = (0.62, 0.66, 0.72, 1)
ACCENT = (0.36, 0.72, 1.0, 1)
UP = (0.27, 0.85, 0.55, 1)
DOWN = (1.0, 0.42, 0.42, 1)
WARN = (1.0, 0.78, 0.40, 1)
BAND = (0.36, 0.72, 1.0, 0.18)

# -- sizing (dp numbers, converted at runtime) ------------------------------

GUTTER_DP = 12
CARD_RADIUS_DP = 12
SECTION_GAP_DP = 12

COIN_NAMES = {"BTC-USD": "BTC", "ETH-USD": "ETH", "BNB-USD": "BNB"}


# -- formatting -------------------------------------------------------------

def display_name(symbol):
    """'BTC-USD' -> 'BTC'."""
    return COIN_NAMES.get(symbol, str(symbol).split("-")[0])


def fmt_price(value):
    if value is None:
        return "--"
    if abs(value) >= 1:
        return f"${value:,.2f}"
    return f"${value:,.4f}"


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


# -- drawing helpers --------------------------------------------------------

def apply_background(widget, color, radius_dp=CARD_RADIUS_DP):
    """Paint a rounded background behind a widget and keep it in sync."""
    with widget.canvas.before:
        Color(*color)
        rect = RoundedRectangle(pos=widget.pos, size=widget.size,
                                radius=[dp(radius_dp)])

    def _sync(*_):
        rect.pos = widget.pos
        rect.size = widget.size

    widget.bind(pos=_sync, size=_sync)
    return rect


# -- widget factories -------------------------------------------------------

def _set_text_size(instance, size):
    instance.text_size = (size[0], size[1])


def make_label(text="", font_size=None, color=TEXT, bold=False,
               halign="left", height_dp=24, markup=False):
    """Single-line label: explicit height, ellipsis instead of overflow."""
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
    """Multi-line label whose height grows with its wrapped text."""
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


def make_button(text, on_release, color=BUTTON, height_dp=48, font_size=None):
    btn = Button(
        text=text,
        font_size=font_size or sp(16),
        bold=True,
        color=TEXT,
        background_normal="",
        background_down="",
        background_color=color,
        size_hint_y=None,
        height=dp(height_dp),
    )
    btn.bind(on_release=on_release)
    return btn


def scroll_column(spacing_dp=SECTION_GAP_DP):
    """
    Vertical ScrollView with a content column that grows to fit its children.
    Returns (scroll_view, content_column). Add widgets to content_column.
    The bottom padding keeps the last card clear of the gesture bar.
    """
    scroll = ScrollView(do_scroll_x=False, bar_width=dp(4), size_hint=(1, 1))
    content = BoxLayout(
        orientation="vertical",
        size_hint_y=None,
        spacing=dp(spacing_dp),
        padding=[dp(GUTTER_DP), dp(8), dp(GUTTER_DP), dp(28)],
    )
    content.bind(minimum_height=content.setter("height"))
    scroll.add_widget(content)
    return scroll, content