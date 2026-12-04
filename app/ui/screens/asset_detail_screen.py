"""
Per-asset detail screen.

Layout (top to bottom):
  header: back button and coin name
  hero card: current price, change tag, 7-day target
  projection chart (with Expand)
  metric grid: 2 columns of tiles
  up/down odds card: chance of up or down after 4h, 1 day and 7 days, how it was
  validated, and the typical move
  model-check card: chosen model, holdout skill for each model, data source
  warnings and disclaimer

Interface used by main.py:
  AssetDetailScreen(name, on_back, on_expand)
  show_asset(symbol, forecast_df_or_None)
"""

from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.screenmanager import Screen

from app.forecasting.direction import HORIZON_LABELS, HORIZONS
from app.forecasting.forecaster import MODEL_LABELS
from app.ui.components.forecast_card import MetricTile
from app.ui.components.forecast_chart import ChartPanel
from app.ui.odds import (
    check_lines,
    fmt_odds_pair,
    horizon_result,
    odds_direction,
    range_text,
    unavailable_reason,
)
from app.ui.layout import (
    CARD,
    CARD_HI,
    DOWN,
    GUTTER_DP,
    MUTED,
    TEXT,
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
    make_button,
    make_label,
    make_paragraph,
    scroll_column,
    tint,
)

DISCLAIMER = (
    "For information only, not financial advice. Forecasts are statistical "
    "estimates from past 4h bars and do not account for news, liquidity, or "
    "sudden market events."
)


def _fmt_skill(skill):
    if skill is None:
        return "n/a"
    return f"{skill * 100:+.1f}%"


def _skill_color(skill):
    if skill is None:
        return MUTED
    return change_color(skill)


class AssetDetailScreen(Screen):
    def __init__(self, on_back, on_expand=None, **kwargs):
        super().__init__(**kwargs)
        self._on_back = on_back
        self._on_expand = on_expand or (lambda symbol: None)
        self._symbol = None

        root = BoxLayout(
            orientation="vertical",
            spacing=dp(12),
            padding=[dp(GUTTER_DP), 0, dp(GUTTER_DP), 0],
        )

        header = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(10))
        back = make_button("Back", on_release=self._back, color=CARD_HI, height_dp=44)
        back.set_fill(CARD_HI, text_color=TEXT)
        back.size_hint_x = None
        back.width = dp(92)
        self.title_label = make_label("", font_size=sp(20), bold=True, height_dp=48)
        header.add_widget(back)
        header.add_widget(self.title_label)
        root.add_widget(header)

        scroll, self.content = scroll_column()
        root.add_widget(scroll)
        self.add_widget(root)

    # -- public --------------------------------------------------------------

    def show_asset(self, symbol, forecast):
        self._symbol = symbol
        name = display_name(symbol)
        self.title_label.text = coin_title(symbol)
        self.content.clear_widgets()

        if forecast is None:
            self.content.add_widget(make_paragraph(
                f"No forecast is available for {name} yet. "
                "Return to the dashboard and tap Refresh Forecast.",
                font_size=sp(15),
            ))
            return

        attrs = forecast.attrs
        self.content.add_widget(self._hero(pair_label(symbol), attrs))

        panel = ChartPanel(on_expand=lambda: self._expand())
        panel.show_forecast(f"{name} · 7-day projection (4h bars)", forecast)
        self.content.add_widget(panel)

        self.content.add_widget(make_label("Key metrics", font_size=sp(16), bold=True,
                                          height_dp=26))
        self.content.add_widget(self._metrics_grid(attrs))

        self.content.add_widget(self._odds_card(attrs.get("direction")))
        self.content.add_widget(self._model_card(attrs))

        for warning in attrs.get("warnings") or []:
            self.content.add_widget(make_paragraph(warning, font_size=sp(13), color=WARN))

        self.content.add_widget(make_paragraph(DISCLAIMER, font_size=sp(12), color=MUTED))

    # -- internals -----------------------------------------------------------

    def _back(self, *_):
        self._on_back()

    def _expand(self):
        self._on_expand(self._symbol)

    def _hero(self, name, attrs):
        pct = attrs.get("pct_change_7d")
        colour = change_color(pct)

        card = BoxLayout(orientation="vertical", size_hint_y=None,
                         padding=dp(16), spacing=dp(6))
        apply_background(card, CARD)
        card.bind(minimum_height=card.setter("height"))

        card.add_widget(make_label(f"{name} · last 4h bar {fmt_ts(attrs.get('last_timestamp'), short=True)}",
                                   font_size=sp(11), color=MUTED, height_dp=16))
        card.add_widget(make_label(fmt_price(attrs.get("last_price")), font_size=sp(32),
                                   bold=True, height_dp=42))

        row = BoxLayout(size_hint_y=None, height=dp(28), spacing=dp(10))
        tag = Tag(f"7d {fmt_pct(pct)}", fill=tint(colour, 0.16), text_color=colour,
                  font_size=sp(13), radius_dp=14, height_dp=28)
        tag.size_hint_x = None
        tag.width = dp(116)
        row.add_widget(tag)
        row.add_widget(make_label(f"7-day target {fmt_price(attrs.get('expected_price_7d'))}",
                                  font_size=sp(13), color=TEXT, height_dp=28))
        card.add_widget(row)
        return card

    def _metrics_grid(self, attrs):
        grid = GridLayout(cols=2, size_hint_y=None, spacing=dp(8))
        grid.bind(minimum_height=grid.setter("height"))

        pct = attrs.get("pct_change_7d")
        skill = attrs.get("skill")
        tiles = [
            ("Current price", fmt_price(attrs.get("last_price")), TEXT),
            ("7-day target", fmt_price(attrs.get("expected_price_7d")), change_color(pct)),
            ("Projected change", fmt_pct(pct), change_color(pct)),
            ("Last 4h bar", fmt_ts(attrs.get("last_timestamp")), TEXT),
            ("Holdout skill", f"{_fmt_skill(skill)} vs zero", _skill_color(skill)),
            ("Training bars", f"{attrs.get('trained_rows', '--')}", TEXT),
        ]
        for caption, value, colour in tiles:
            tile = MetricTile(caption, height_dp=56)
            tile.set_value(value, colour)
            grid.add_widget(tile)
        return grid

    def _odds_card(self, direction):
        card = BoxLayout(orientation="vertical", size_hint_y=None,
                         padding=dp(16), spacing=dp(8))
        apply_background(card, CARD)
        card.bind(minimum_height=card.setter("height"))

        card.add_widget(make_label("Up / down odds", font_size=sp(16), bold=True, height_dp=24))
        card.add_widget(make_paragraph(
            "Chance that the close is above the latest close after each period. "
            "Colour shows only odds that beat the base rate on holdout data.",
            font_size=sp(12), color=MUTED))

        for horizon in HORIZONS:
            result = horizon_result(direction, horizon)
            row = BoxLayout(size_hint_y=None, height=dp(30), spacing=dp(8))
            row.add_widget(make_label(HORIZON_LABELS[horizon], font_size=sp(14),
                                      color=MUTED, height_dp=30))
            call = odds_direction(result)
            colour = UP if call > 0 else DOWN if call < 0 else TEXT
            row.add_widget(make_label(fmt_odds_pair(result), font_size=sp(15), bold=True,
                                      color=colour, halign="right", height_dp=30))
            card.add_widget(row)
            if result is None:
                card.add_widget(make_paragraph(unavailable_reason(direction, horizon),
                                               font_size=sp(12), color=MUTED))
            else:
                card.add_widget(make_paragraph(result["verdict"], font_size=sp(12),
                                               color=TEXT if result["edge_clear"] else WARN))

        text = range_text(direction)
        if text:
            card.add_widget(make_paragraph(text, font_size=sp(13), color=MUTED))

        card.add_widget(make_label("How the odds were checked", font_size=sp(14), bold=True,
                                   height_dp=24))
        for horizon in HORIZONS:
            result = horizon_result(direction, horizon)
            if result is None:
                continue
            card.add_widget(make_label(HORIZON_LABELS[horizon], font_size=sp(13), bold=True,
                                       color=TEXT, height_dp=22))
            for line in check_lines(result):
                card.add_widget(make_paragraph(line, font_size=sp(12), color=MUTED))
        return card

    def _model_card(self, attrs):
        card = BoxLayout(orientation="vertical", size_hint_y=None,
                         padding=dp(16), spacing=dp(8))
        apply_background(card, CARD)
        card.bind(minimum_height=card.setter("height"))

        card.add_widget(make_label("Model check", font_size=sp(16), bold=True, height_dp=24))
        for text in self._model_check_lines(attrs):
            card.add_widget(make_paragraph(text, font_size=sp(13), color=MUTED))
        return card

    @staticmethod
    def _model_check_lines(attrs):
        lines = []
        chosen = attrs.get("model")
        if chosen:
            lines.append(f"Chosen model: {MODEL_LABELS.get(chosen, chosen)}, "
                         "the highest holdout skill.")

        skills = attrs.get("model_skills") or {}
        if skills:
            parts = [f"{MODEL_LABELS.get(name, name)} {_fmt_skill(skill)}"
                     for name, skill in skills.items()]
            lines.append("Holdout skill vs zero change: " + ", ".join(parts) + ".")

        mae = attrs.get("holdout_mae")
        naive = attrs.get("naive_mae")
        if mae is not None and naive is not None:
            lines.append(
                f"On the last 15% of history, the average error was "
                f"{mae * 100:.3f}% per 4h bar. A zero-change guess scored "
                f"{naive * 100:.3f}%."
            )
        else:
            lines.append("Not enough history to run a holdout check.")

        lines.append(
            f"Data source: {attrs.get('data_source', 'unknown')}. "
            f"Trained on {attrs.get('trained_rows', '--')} bars. "
            "Shaded area is an approximate 95% range from holdout errors."
        )
        lines.append("The price path above is a separate model from the up/down odds.")
        return lines
