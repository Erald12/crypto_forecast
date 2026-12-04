"""
Small motion helpers that make the app feel alive without getting in the way.

  Shimmer    pulsing rounded placeholder, shown while data is loading
  count_up   animates a price label from its last value to a new one
  fade_in    fades a widget in, optionally after a delay (for staggered entrances)

Everything here is cosmetic. If an animation is cancelled or a widget is removed
half way, the label or widget simply keeps its final state.
"""

from kivy.animation import Animation
from kivy.clock import Clock
from kivy.graphics import Color, RoundedRectangle
from kivy.metrics import dp
from kivy.properties import NumericProperty
from kivy.uix.widget import Widget

SHIMMER_RGB = (0.55, 0.62, 0.78)
SHIMMER_LOW = 0.12
SHIMMER_HIGH = 0.30
SHIMMER_SECONDS = 0.8
COUNT_FPS = 60.0


class Shimmer(Widget):
    """Rounded placeholder block whose opacity pulses while start() is active."""

    alpha = NumericProperty(SHIMMER_LOW)

    def __init__(self, height_dp=16, radius_dp=8, width_hint=1.0, **kwargs):
        super().__init__(size_hint=(width_hint, None), height=dp(height_dp), **kwargs)
        self._radius_dp = radius_dp
        self._anim = None
        self.bind(pos=self._draw, size=self._draw, alpha=self._draw)

    def start(self):
        if self._anim is not None:
            return
        anim = (Animation(alpha=SHIMMER_HIGH, duration=SHIMMER_SECONDS, t="in_out_sine")
                + Animation(alpha=SHIMMER_LOW, duration=SHIMMER_SECONDS, t="in_out_sine"))
        anim.repeat = True
        self._anim = anim
        anim.start(self)

    def stop(self):
        if self._anim is not None:
            self._anim.cancel(self)
            self._anim = None

    def _draw(self, *_):
        self.canvas.clear()
        with self.canvas:
            Color(*SHIMMER_RGB, self.alpha)
            RoundedRectangle(pos=self.pos, size=self.size,
                             radius=[dp(self._radius_dp)])


def count_up(label, target, fmt, duration=0.6):
    """
    Show `target` on `label` through fmt(value), counting up from the value the
    label showed last time (or from 8% below on the first run).

    fmt(None) is used when there is no value. A new call cancels a running one.
    """
    running = getattr(label, "_count_event", None)
    if running is not None:
        running.cancel()
        label._count_event = None

    if target is None:
        label._count_value = None
        label.text = fmt(None)
        return

    start = getattr(label, "_count_value", None)
    if start is None:
        start = target * 0.92
    label._count_value = target

    if start == target:
        label.text = fmt(target)
        return

    elapsed = [0.0]

    def tick(dt):
        elapsed[0] += dt
        t = min(elapsed[0] / duration, 1.0)
        eased = 1.0 - (1.0 - t) ** 3            # ease out
        label.text = fmt(start + (target - start) * eased)
        if t >= 1.0:
            label._count_event = None
            return False                        # stops the interval
        return True

    label.text = fmt(start)
    label._count_event = Clock.schedule_interval(tick, 1.0 / COUNT_FPS)


def fade_in(widget, delay=0.0, duration=0.35):
    """Fade `widget` from transparent to opaque after `delay` seconds."""
    Animation.cancel_all(widget, "opacity")
    widget.opacity = 0.0

    def go(_dt):
        Animation(opacity=1.0, duration=duration, t="out_quad").start(widget)

    Clock.schedule_once(go, max(delay, 0.0))
