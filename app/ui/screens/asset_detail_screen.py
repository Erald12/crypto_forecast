"""
Per-asset detail screen: chart, key metrics, and model-check notes.

Interface used by main.py:
  AssetDetailScreen(name, on_back)
  show_asset(symbol, forecast_df_or_None)
"""

from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.screenmanager import Screen

from app.ui.components.forecast_card import MetricTile
from app.ui.components.forecast_chart import ChartPanel
from app.ui.layout import (
    MUTED,
    WARN,
    GUTTER_DP,
    change_color,
    display_name,
    fmt_pct,
    fmt_price,
    fmt_ts,
    make_button,
    make_label,
    make_paragraph,
    scroll_column,
)

DISCLAIMER = (
    "For information only, not financial advice. Forecasts are statistical "
    "estimates from past 4h bars and do not account for news, liquidity, or "
    "sudden market events."
)


class AssetDetailScreen(Screen):
    def __init__(self, on_back, on_expand=None, **kwargs):
        super().__init__(**kwargs)
        self._on_back = on_back
        self._on_expand = on_expand or (lambda symbol: None)
        self._symbol = None

        root = BoxLayout(
            orientation="vertical",
            spacing=dp(8),
            padding=[dp(GUTTER_DP), 0, dp(GUTTER_DP), 0],
        )

        # Fixed header row: 48dp button plus title, both 48dp tall.
        header = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(8))
        back = make_button("Back", on_release=self._back, height_dp=48)
        back.size_hint_x = None
        back.width = dp(96)
        self.title_label = make_label("", font_size=sp(20), bold=True, height_dp=48)
        header.add_widget(back)
        header.add_widget(self.title_label)
        root.add_widget(header)

        scroll, self.content = scroll_column()
        root.add_widget(scroll)
        self.add_widget(root)

    # -- public --------------------------------------------------------------

    def show_asset(self, symbol, forecast):
        name = display_name(symbol)
        self.title_label.text = f"{name} forecast"
        self.content.clear_widgets()

        if forecast is None:
            self.content.add_widget(make_paragraph(
                f"No forecast is available for {name} yet. "
                "Return to the dashboard and tap Refresh Forecast.",
                font_size=sp(15),
            ))
            return

        attrs = forecast.attrs

        self._symbol = symbol
        panel = ChartPanel(on_expand=lambda: self._expand())
        panel.show_forecast(f"{name} · 7-day forecast (4h bars)", forecast)
        self.content.add_widget(panel)

        self.content.add_widget(make_label("Key metrics", font_size=sp(16), bold=True,
                                          height_dp=26))
        self.content.add_widget(self._metrics_grid(attrs))

        self.content.add_widget(make_label("Model check", font_size=sp(16), bold=True,
                                           height_dp=26))
        for text in self._model_check_lines(attrs):
            self.content.add_widget(make_paragraph(text, font_size=sp(13), color=MUTED))

        for warning in attrs.get("warnings") or []:
            self.content.add_widget(make_paragraph(warning, font_size=sp(13), color=WARN))

        self.content.add_widget(make_paragraph(DISCLAIMER, font_size=sp(12), color=MUTED))

    # -- internals -----------------------------------------------------------

    def _back(self, *_):
        self._on_back()

    def _expand(self):
        self._on_expand(self._symbol)

    def _metrics_grid(self, attrs):
        grid = GridLayout(cols=2, size_hint_y=None, spacing=dp(8))
        grid.bind(minimum_height=grid.setter("height"))

        pct = attrs.get("pct_change_7d")
        skill = attrs.get("skill")
        skill_text = "n/a" if skill is None else f"{skill * 100:+.1f}% vs zero"

        tiles = [
            ("Current price", fmt_price(attrs.get("last_price")), None),
            ("7-day target", fmt_price(attrs.get("expected_price_7d")), None),
            ("Projected change", fmt_pct(pct), change_color(pct)),
            ("Last 4h bar", fmt_ts(attrs.get("last_timestamp")), None),
            ("Holdout skill", skill_text, None),
            ("Training bars", f"{attrs.get('trained_rows', '--')}", None),
        ]
        for caption, value, color in tiles:
            tile = MetricTile(caption)
            tile.set_value(value, color) if color else tile.set_value(value)
            grid.add_widget(tile)
        return grid

    @staticmethod
    def _model_check_lines(attrs):
        lines = []
        mae = attrs.get("holdout_mae")
        naive = attrs.get("naive_mae")
        if mae is not None and naive is not None:
            lines.append(
                f"On the last 15% of history, the model's average error was "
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
        return lines