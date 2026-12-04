"""
Up/down odds bar.

A rounded bar split into a green "Up" share and a red "Down" share, with a tick
at 50% so the edge over a coin flip is visible at a glance. Above it sit the two
percentages. The share animates from the middle to its value.

Colour is honest: only a clear edge (the model beat the base rate on unseen
data) gets a bright side. Otherwise both sides are dimmed, so a 52/48 split does
not look like a call.

Height is fixed at 32dp, so it can sit in any column without clipping.
"""

from kivy.animation import Animation
from kivy.graphics import Color, Rectangle, RoundedRectangle
from kivy.metrics import dp, sp
from kivy.properties import NumericProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.widget import Widget

from app.ui.layout import DOWN, MUTED, UP, make_label, tint
from app.ui.odds import odds_direction

LABEL_HEIGHT_DP = 18
TRACK_HEIGHT_DP = 10
GAP_DP = 4
BAR_HEIGHT_DP = LABEL_HEIGHT_DP + GAP_DP + TRACK_HEIGHT_DP

DIM_ALPHA = 0.30
MIN_SHARE = 0.03          # keeps both sides visible even at 99% / 1%
ANIMATION_SECONDS = 0.6


class _Track(Widget):
    """The two coloured segments and the 50% tick."""

    share = NumericProperty(0.5)      # up share, 0..1
    tone = NumericProperty(0)         # +1 clear up, -1 clear down, 0 no clear edge

    def __init__(self, **kwargs):
        super().__init__(size_hint_y=None, height=dp(TRACK_HEIGHT_DP), **kwargs)
        self.bind(pos=self._draw, size=self._draw, share=self._draw, tone=self._draw)

    def _draw(self, *_):
        self.canvas.clear()
        width, height = self.width, self.height
        if width <= 0 or height <= 0:
            return

        share = min(max(self.share, MIN_SHARE), 1.0 - MIN_SHARE)
        gap = dp(2)
        split = self.x + width * share
        left_w = max(split - self.x - gap / 2, 0)
        right_x = split + gap / 2
        right_w = max(self.right - right_x, 0)

        up_color = UP if self.tone > 0 else tint(UP, DIM_ALPHA)
        down_color = DOWN if self.tone < 0 else tint(DOWN, DIM_ALPHA)
        edge = dp(2)
        round_left = min(height / 2, left_w)
        round_right = min(height / 2, right_w)

        with self.canvas:
            if left_w > 0:
                Color(*up_color)
                RoundedRectangle(pos=(self.x, self.y), size=(left_w, height),
                                 radius=[round_left, edge, edge, round_left])
            if right_w > 0:
                Color(*down_color)
                RoundedRectangle(pos=(right_x, self.y), size=(right_w, height),
                                 radius=[edge, round_right, round_right, edge])
            # 50% marker.
            Color(1, 1, 1, 0.55)
            Rectangle(pos=(self.center_x - dp(0.75), self.y - dp(2)),
                      size=(dp(1.5), height + dp(4)))


class OddsBar(BoxLayout):
    """Percent labels over an animated split bar. Call set_odds() with one horizon result."""

    def __init__(self, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            height=dp(BAR_HEIGHT_DP),
            spacing=dp(GAP_DP),
            **kwargs,
        )
        labels = BoxLayout(size_hint_y=None, height=dp(LABEL_HEIGHT_DP))
        self.up_label = make_label("Up --", font_size=sp(12), bold=True, color=MUTED,
                                   height_dp=LABEL_HEIGHT_DP)
        self.down_label = make_label("Down --", font_size=sp(12), bold=True, color=MUTED,
                                     halign="right", height_dp=LABEL_HEIGHT_DP)
        labels.add_widget(self.up_label)
        labels.add_widget(self.down_label)
        self.add_widget(labels)

        self.track = _Track()
        self.add_widget(self.track)

    def set_odds(self, result, animate=True):
        """`result` is one horizon result from DirectionForecaster, or None."""
        if result is None:
            tone, share = 0, 0.5
            self.up_label.text = "Up --"
            self.down_label.text = "Down --"
        else:
            p_up = float(result["p_up"])
            tone, share = odds_direction(result), p_up
            self.up_label.text = f"Up {p_up * 100:.0f}%"
            self.down_label.text = f"Down {(1.0 - p_up) * 100:.0f}%"

        self.up_label.color = UP if tone > 0 else MUTED
        self.down_label.color = DOWN if tone < 0 else MUTED
        self.track.tone = tone

        Animation.cancel_all(self.track, "share")
        if animate:
            Animation(share=share, duration=ANIMATION_SECONDS, t="out_cubic").start(self.track)
        else:
            self.track.share = share
