from __future__ import annotations

from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from string import Template

import pandas as pd

from .reports import format_metric


BIAS_TEMPLATE = Path(__file__).resolve().parent / "templates" / "bias.html"
IDENTITY_COLUMNS = ("Strategy", "Asset", "High TF", "Low TF", "Session", "Params", "RR", "Exit Mode", "Stop Distance")
BIAS_COLUMNS = ("Method", "Bias TF", "Row", "Signals", "Trades", "Expectancy R", "Unavailable")


def _table_row(values: list[str], tag: str) -> str:
    return "<tr>" + "".join(f"<{tag}>{html_escape(value)}</{tag}>" for value in values) + "</tr>"


def write_bias_html(table: pd.DataFrame, columns: list[str], bundle_dir: Path) -> Path:
    identity = [column for column in IDENTITY_COLUMNS if column in columns]
    rows = [
        _table_row([*(str(variant[column]) for column in identity), *(format_metric(column, row[column]) for column in BIAS_COLUMNS)], "td")
        for _, variant in table.iterrows()
        for row in variant["_bias"]
    ]
    html = Template(BIAS_TEMPLATE.read_text(encoding="utf-8")).substitute(
        columns=_table_row([*identity, *BIAS_COLUMNS], "th"),
        rows="\n".join(rows),
        generated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    path = bundle_dir / "bias.html"
    path.write_text(html, encoding="utf-8")
    return path


__all__ = ["write_bias_html"]
