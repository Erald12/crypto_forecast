"""
Claude window: opens when the Claude logo is tapped.

Here the user pastes an Anthropic API key, switches Claude features on or off,
asks Claude for feature recommendations, and re-runs the forecast with them.

The dialog only handles the screen. Everything else goes through the controller
(the app), which must provide:
  claude_state() -> {"has_key", "masked", "enabled", "specs", "busy", "outcome"}
  claude_save_key(text), claude_remove_key(), claude_set_enabled(bool)
  claude_request_suggestions(on_done)   on_done(error_text_or_None) runs on the UI thread
  claude_apply() -> bool                False when a refresh is already running
"""

from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.modalview import ModalView
from kivy.uix.scrollview import ScrollView

from app.ui.components.claude_button import ClaudeLogo
from app.ui.layout import (
    BUTTON,
    BUTTON_BUSY,
    CARD,
    CARD_HI,
    DOWN,
    MUTED,
    TEXT,
    UP,
    WARN,
    apply_background,
    make_button,
    make_input,
    make_label,
    make_paragraph,
)

INTRO = (
    "Optional. Claude suggests extra input features for the forecasting models. "
    "Only the ticker, feature names and model scores are sent to Anthropic, never "
    "prices. A suggestion is used only if it improves the model on held-out data."
)
KEY_NOTE = (
    "Your key is sent only to api.anthropic.com. It is stored unencrypted in the "
    "app's private storage, so use a key with a spend limit."
)


class ClaudeDialog(ModalView):
    def __init__(self, controller, **kwargs):
        super().__init__(size_hint=(0.94, 0.9), auto_dismiss=True,
                         background_color=(0, 0, 0, 0.7), **kwargs)
        self._controller = controller
        self._asking = False
        self._note = ""
        self._note_color = MUTED

        panel = BoxLayout(orientation="vertical", spacing=dp(10), padding=dp(16))
        apply_background(panel, CARD)

        header = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(10))
        header.add_widget(ClaudeLogo(size_hint=(None, None), size=(dp(28), dp(28))))
        header.add_widget(make_label("Claude feature assistant", font_size=sp(18),
                                     bold=True, height_dp=40))
        close = make_button("Close", on_release=lambda *_: self.dismiss(),
                            color=CARD_HI, height_dp=36, font_size=sp(14))
        close.size_hint_x = None
        close.width = dp(72)
        header.add_widget(close)
        panel.add_widget(header)

        panel.add_widget(make_paragraph(INTRO, font_size=sp(13), color=MUTED))

        self.key_input = make_input(hint="Paste Anthropic API key (sk-ant-...)", height_dp=46)
        self.key_input.password = True
        self.key_input.bind(on_text_validate=self._on_save)
        panel.add_widget(self.key_input)

        keys = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(8))
        self.save_btn = make_button("Save key", on_release=self._on_save, height_dp=44,
                                    font_size=sp(15))
        self.remove_btn = make_button("Remove key", on_release=self._on_remove,
                                      color=CARD_HI, height_dp=44, font_size=sp(15))
        keys.add_widget(self.save_btn)
        keys.add_widget(self.remove_btn)
        panel.add_widget(keys)
        panel.add_widget(make_paragraph(KEY_NOTE, font_size=sp(11), color=MUTED))

        self.toggle_btn = make_button("", on_release=self._on_toggle, color=CARD_HI,
                                      height_dp=44, font_size=sp(15))
        panel.add_widget(self.toggle_btn)

        self.ask_btn = make_button("Ask Claude for features", on_release=self._on_ask,
                                   height_dp=48)
        panel.add_widget(self.ask_btn)

        self.status = make_paragraph("", font_size=sp(13), color=MUTED)
        panel.add_widget(self.status)

        scroll = ScrollView(do_scroll_x=False, bar_width=dp(3), size_hint=(1, 1))
        self.details = make_paragraph("", font_size=sp(13))
        scroll.add_widget(self.details)
        panel.add_widget(scroll)

        self.apply_btn = make_button("Apply & Forecast", on_release=self._on_apply,
                                     height_dp=48)
        panel.add_widget(self.apply_btn)

        self.add_widget(panel)
        self._refresh()

    # -- actions -------------------------------------------------------------

    def _on_save(self, *_):
        text = self.key_input.text.strip()
        if not text:
            self._say("Paste your API key first.", WARN)
            return
        self._controller.claude_save_key(text)
        self.key_input.text = ""
        if text.startswith("sk-ant-"):
            self._say("Key saved. Tap Ask Claude for features.", UP)
        else:
            self._say("Key saved, but Anthropic keys usually start with sk-ant-. "
                      "Check it if Claude rejects it.", WARN)

    def _on_remove(self, *_):
        self._controller.claude_remove_key()
        self._say("Key removed. Claude features are off.", MUTED)

    def _on_toggle(self, *_):
        state = self._controller.claude_state()
        self._controller.claude_set_enabled(not state["enabled"])
        self._refresh()

    def _on_ask(self, *_):
        if self._asking:
            return
        self._asking = True
        self._say("Asking Claude...", MUTED)
        self._controller.claude_request_suggestions(self._on_asked)

    def _on_asked(self, error):
        self._asking = False
        if error:
            self._say(error, DOWN)
        else:
            self._say("Claude recommended the features below. Tap Apply & Forecast to "
                      "test them.", UP)

    def _on_apply(self, *_):
        if self._controller.claude_apply():
            self.dismiss()
        else:
            self._say("A forecast is already running. Try again when it finishes.", WARN)

    # -- display -------------------------------------------------------------

    def _say(self, text, color):
        self._note, self._note_color = text, color
        self._refresh()

    def _refresh(self):
        state = self._controller.claude_state()
        has_key = state["has_key"]

        self.key_input.hint_text = ("Saved: " + state["masked"] + "  (paste a new key to replace)"
                                    if has_key else "Paste Anthropic API key (sk-ant-...)")
        self.remove_btn.disabled = not has_key
        self.toggle_btn.disabled = not has_key
        self.toggle_btn.text = ("Use Claude features: ON" if state["enabled"]
                                else "Use Claude features: OFF")
        self.toggle_btn.set_fill(CARD_HI, text_color=UP if state["enabled"] else MUTED)

        can_ask = has_key and not self._asking
        self.ask_btn.disabled = not can_ask
        self.ask_btn.set_fill(BUTTON if can_ask else BUTTON_BUSY,
                              text_color=TEXT if can_ask else MUTED)
        can_apply = state["enabled"] and bool(state["specs"]) and not state["busy"]
        self.apply_btn.disabled = not can_apply
        self.apply_btn.set_fill(BUTTON if can_apply else BUTTON_BUSY,
                                text_color=TEXT if can_apply else MUTED)

        self.status.text = self._note
        self.status.color = self._note_color

        lines = []
        if state["specs"]:
            lines.append("Recommended features:")
            for spec in state["specs"]:
                reason = f" - {spec['why']}" if spec["why"] else ""
                lines.append(f"• {spec['kind']} ({spec['window']} bars){reason}")
        if state["outcome"]:
            lines.append(("\n" if lines else "") + "Last forecast:\n" + state["outcome"])
        self.details.text = "\n".join(lines)
