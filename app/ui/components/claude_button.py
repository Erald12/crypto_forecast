"""
Claude logo button for the dashboard header.

The logo is drawn with Kivy graphics (a coral starburst), so no image file is
needed. To use an official logo image instead, put it at data/claude_logo.png.
A small green dot on the button shows that Claude features are switched on.
"""

import math

from kivy.graphics import Color, Ellipse, Line
from kivy.metrics import dp
from kivy.resources import resource_find
from kivy.uix.behaviors import ButtonBehavior
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.widget import Widget

from app.ui.layout import CARD_HI, UP, apply_background

CLAUDE_CORAL = (0.85, 0.47, 0.34, 1)
LOGO_FILE = "data/claude_logo.png"
SPOKES = (1.00, 0.78, 0.95, 0.70, 1.00, 0.82, 0.92, 0.72, 1.00, 0.80, 0.94, 0.74)
BUTTON_DP = 40
LOGO_DP = 24
DOT_DP = 9


class ClaudeLogo(Widget):
    """Starburst drawn with rounded line strokes. Redraws when resized."""

    def __init__(self, color=CLAUDE_CORAL, **kwargs):
        super().__init__(**kwargs)
        self._color = color
        self.bind(pos=self._draw, size=self._draw)
        self._draw()

    def _draw(self, *_):
        self.canvas.clear()
        cx, cy = self.center
        radius = min(self.size) / 2.0
        if radius <= 0:
            return
        width = max(dp(1.6), radius * 0.13)
        with self.canvas:
            Color(*self._color)
            for index, length in enumerate(SPOKES):
                angle = 2.0 * math.pi * index / len(SPOKES) + math.pi / 12.0
                inner, outer = radius * 0.16, radius * length
                Line(points=[cx + math.cos(angle) * inner, cy + math.sin(angle) * inner,
                             cx + math.cos(angle) * outer, cy + math.sin(angle) * outer],
                     width=width, cap="round")


class ClaudeButton(ButtonBehavior, FloatLayout):
    def __init__(self, **kwargs):
        super().__init__(size_hint=(None, None), size=(dp(BUTTON_DP), dp(BUTTON_DP)),
                         **kwargs)
        apply_background(self, CARD_HI, radius_dp=BUTTON_DP / 2.0)

        image_path = resource_find(LOGO_FILE)
        if image_path:
            logo = Image(source=image_path, size_hint=(None, None),
                         size=(dp(LOGO_DP), dp(LOGO_DP)), fit_mode="contain",
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        else:
            logo = ClaudeLogo(size_hint=(None, None), size=(dp(LOGO_DP), dp(LOGO_DP)),
                              pos_hint={"center_x": 0.5, "center_y": 0.5})
        self.add_widget(logo)

        self._dot = Widget(size_hint=(None, None), size=(dp(DOT_DP), dp(DOT_DP)),
                           pos_hint={"right": 0.98, "top": 0.98}, opacity=0)
        with self._dot.canvas:
            Color(*UP)
            self._dot_shape = Ellipse(pos=self._dot.pos, size=self._dot.size)
        self._dot.bind(pos=self._sync_dot, size=self._sync_dot)
        self.add_widget(self._dot)

        self.bind(state=lambda inst, value: setattr(inst, "opacity",
                                                    0.75 if value == "down" else 1.0))

    def _sync_dot(self, *_):
        self._dot_shape.pos = self._dot.pos
        self._dot_shape.size = self._dot.size

    def set_active(self, active):
        self._dot.opacity = 1 if active else 0
