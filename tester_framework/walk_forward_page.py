from __future__ import annotations

from html import escape as html_escape
from pathlib import Path
from string import Template

import pandas as pd

from .cli import RunConfig
from .reports import table_assets
from .split import SELECT_BY
from .variant_text import describe_variants
from .walk_forward import WalkForwardWindow, chosen_variants


__all__ = ["write_walk_forward_html"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "walk_forward.html"
WINDOW_COLUMNS = ("Strategy", "Asset", "Window", "Training window", "Chosen variant", "Return", "Trades", "Max DD")


def _dates(first: pd.Timestamp, last: pd.Timestamp) -> str:
    return f"{first:%Y-%m-%d} to {last:%Y-%m-%d}"


def _window_text(window: WalkForwardWindow) -> str:
    return _dates(window.start, window.last) + (" (partial)" if window.partial else "")


def _row(values: tuple[object, ...]) -> str:
    return "<tr>" + "".join(f"<td>{html_escape(str(value))}</td>" for value in values) + "</tr>"


def _window_rows(
    config: RunConfig, strategy: str, asset: str, windows: tuple[WalkForwardWindow, ...], group: pd.DataFrame, labels: pd.Series
) -> list[str]:
    slices = list(group["_walk_forward"]) if len(group) else []
    choices = chosen_variants(slices, SELECT_BY[config.select_by], config.min_trades) if slices else [None] * len(windows)
    rows = []
    for number, (window, choice) in enumerate(zip(windows, choices, strict=True)):
        training = _dates(window.training_start, window.training_last)
        if choice is None:
            values = (f"no choice: no variant has {config.min_trades} training trades", "", 0, "")
        else:
            item = slices[choice][number]
            values = (labels.loc[group.index[choice]], f"{item.traded_return:.2f}%", item.traded_trades, f"{item.traded_max_dd:.2f}%")
        rows.append(_row((strategy, asset, _window_text(window), training, *values)))
    return rows


def write_walk_forward_html(
    folder: Path, config: RunConfig, months: tuple[int, int], table: pd.DataFrame, windows: dict[str, tuple[WalkForwardWindow, ...]]
) -> Path:
    labels = pd.Series([variant.labelled_text() for variant in describe_variants(table).variants], index=table.index, dtype=object)
    rows = []
    for asset, asset_windows in windows.items():
        for strategy in config.strategies:
            group = table[(table["Strategy"] == strategy) & (table["Asset"] == asset)] if not table.empty else table
            rows += _window_rows(config, strategy, asset, asset_windows, group, labels)
    training, step = months
    html = Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        strategy=html_escape(", ".join(config.strategies)),
        table_styles=table_assets()["table_styles"],
        rule=html_escape(
            f"Training windows of {training} months, walk-forward windows of {step} months. Each window trades the variant "
            f"with the highest training {SELECT_BY[config.select_by]} among those with at least {config.min_trades} training trades."
        ),
        columns="".join(f"<th>{html_escape(column)}</th>" for column in WINDOW_COLUMNS),
        rows="\n".join(rows),
    )
    path = folder / "walk_forward.html"
    path.write_text(html, encoding="utf-8")
    return path
