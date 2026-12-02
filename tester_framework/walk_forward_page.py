from __future__ import annotations

import math
from html import escape as html_escape
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd

from .cli import RunConfig
from .reports import table_assets
from .split import SELECT_BY
from .variant_text import describe_variants
from .walk_forward import WalkForwardCurve, WalkForwardWindow, walk_forward_curve


__all__ = ["write_walk_forward_html"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "walk_forward.html"
WINDOW_COLUMNS = ("Strategy", "Asset", "Window", "Training window", "Chosen variant", "Return", "Trades", "Max DD")
SCORE_COLUMNS = (
    "Strategy", "Asset", "Score", "Return", "Max DD", "Sharpe Ratio", "Return / DD", "Profit Factor", "Trades", "Open at a boundary",
)
CURVE_WIDTH = 640
CURVE_HEIGHT = 160
SIMPLIFICATIONS = (
    "Each walk-forward window takes the chosen variant's bar returns inside it, and the windows are compounded. "
    "A trade open at a window boundary is cut there, and a chosen variant that already has an open trade is joined midway; "
    "no handoff cost is charged. Position sizes are those of the variant's whole-period backtest. "
    "Open at a boundary counts the trades open at the start or end of a window they are traded in, "
    "once when the same variant keeps trading across the boundary. "
    "Profit factor counts each trade in the window it enters, with its full result."
)


def _dates(first: pd.Timestamp, last: pd.Timestamp) -> str:
    return f"{first:%Y-%m-%d} to {last:%Y-%m-%d}"


def _window_text(window: WalkForwardWindow) -> str:
    return _dates(window.start, window.last) + (" (partial)" if window.partial else "")


def _row(values: tuple[object, ...]) -> str:
    return "<tr>" + "".join(f"<td>{html_escape(str(value))}</td>" for value in values) + "</tr>"


def _shown(value: float, unit: str = "") -> str:
    return "N/A" if math.isnan(value) else f"{value:.2f}{unit}"


def _window_rows(
    config: RunConfig, strategy: str, asset: str, windows: tuple[WalkForwardWindow, ...], group: pd.DataFrame, labels: pd.Series,
    curve: WalkForwardCurve | None,
) -> list[str]:
    choices = curve.choices if curve is not None else [None] * len(windows)
    rows = []
    for number, (window, choice) in enumerate(zip(windows, choices, strict=True)):
        training = _dates(window.training_start, window.training_last)
        if choice is None:
            values = (f"no choice: no variant has {config.min_trades} training trades", "", 0, "")
        else:
            item = group["_walk_forward"].iloc[choice][number]
            values = (labels.loc[group.index[choice]], f"{item.traded_return:.2f}%", item.traded_trades, f"{item.traded_max_dd:.2f}%")
        rows.append(_row((strategy, asset, _window_text(window), training, *values)))
    return rows


def _score_row(config: RunConfig, strategy: str, asset: str, curve: WalkForwardCurve) -> str:
    scores = curve.scores
    return _row((
        strategy, asset, _shown(scores[SELECT_BY[config.select_by]]), _shown(scores["Return"], "%"), _shown(scores["Max DD"], "%"),
        _shown(scores["Sharpe Ratio"]), _shown(scores["Return / DD"]), _shown(scores["Profit Factor"]), curve.trades,
        curve.open_at_boundaries,
    ))


def _curve_figure(strategy: str, asset: str, curve: WalkForwardCurve) -> str:
    closes = (curve.market_session_closes - 1) * 100
    low, high = float(closes.min()), float(closes.max())
    low, high = (low - 0.5, high + 0.5) if low == high else (low, high)
    xs = np.linspace(0, CURVE_WIDTH, len(closes))
    ys = CURVE_HEIGHT - 20 - (closes - low) / (high - low) * (CURVE_HEIGHT - 30)
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    label = html_escape(f"{strategy} {asset}")
    return (
        f'<figure class="curve" aria-label="{label}"><svg viewBox="0 0 {CURVE_WIDTH} {CURVE_HEIGHT}" role="img">'
        f'<polyline class="line" points="{points}"></polyline>'
        f'<text x="0" y="{CURVE_HEIGHT - 4}">{low:.2f}%</text>'
        f'<text x="{CURVE_WIDTH}" y="{CURVE_HEIGHT - 4}" text-anchor="end">{high:.2f}%</text></svg>'
        f"<figcaption>{label}: walk-forward return at each market session close</figcaption></figure>"
    )


def write_walk_forward_html(
    folder: Path, config: RunConfig, months: tuple[int, int], table: pd.DataFrame, windows: dict[str, tuple[WalkForwardWindow, ...]]
) -> Path:
    labels = pd.Series([variant.labelled_text() for variant in describe_variants(table).variants], index=table.index, dtype=object)
    metric = SELECT_BY[config.select_by]
    rows, score_rows, figures = [], [], []
    for asset, asset_windows in windows.items():
        for strategy in config.strategies:
            group = table[(table["Strategy"] == strategy) & (table["Asset"] == asset)] if not table.empty else table
            curve = walk_forward_curve(list(group["_walk_forward"]), metric, config.min_trades) if len(group) else None
            rows += _window_rows(config, strategy, asset, asset_windows, group, labels, curve)
            if curve is not None:
                score_rows.append(_score_row(config, strategy, asset, curve))
                figures.append(_curve_figure(strategy, asset, curve))
    training_months, window_months = months
    basis = "Net" if config.with_costs else "Gross"
    html = Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        strategy=html_escape(", ".join(config.strategies)),
        table_styles=table_assets()["table_styles"],
        rule=html_escape(
            f"Training windows of {training_months} months, walk-forward windows of {window_months} months. Each window trades the variant "
            f"with the highest training {metric} among those with at least {config.min_trades} training trades."
        ),
        score_rule=html_escape(f"The score is the {metric} of the walk-forward curve, {basis}. {SIMPLIFICATIONS}"),
        score_columns="".join(f"<th>{html_escape(column)}</th>" for column in SCORE_COLUMNS),
        score_rows="\n".join(score_rows),
        curves="\n".join(figures),
        columns="".join(f"<th>{html_escape(column)}</th>" for column in WINDOW_COLUMNS),
        rows="\n".join(rows),
    )
    path = folder / "walk_forward.html"
    path.write_text(html, encoding="utf-8")
    return path
