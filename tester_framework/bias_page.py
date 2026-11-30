from __future__ import annotations

from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from string import Template

import pandas as pd

from .bias_rows import BASELINE, BiasRelation, compare_with_baseline
from .bias_values import BIAS_TIMEFRAMES
from .reports import FILTER_ORDERS, FILTER_SPECS, filter_assets, filter_attrs, format_metric, render_filters


BIAS_TEMPLATE = Path(__file__).resolve().parent / "templates" / "bias.html"
IDENTITY_COLUMNS = ("Strategy", "Asset", "High TF", "Low TF", "Session", "Params", "RR", "Exit Mode", "Stop Distance")
BIAS_COLUMNS = (
    "Method", "Bias TF", "Row", "Signals", "Trades", "Win Rate", "Expectancy R", "Vs Baseline R", "Std Error", "Return", "Return / DD",
    "Long", "Long Expectancy R", "Short", "Short Expectancy R", "Unavailable",
)
PAGE_FILTER_SPECS = (*FILTER_SPECS, ("method", "Method", "_methods"), ("bias-timeframe", "Bias TF", "Bias TF"), ("row", "Row", "Row"))


def _positions(values) -> dict[str, int]:
    return {value: index for index, value in enumerate(dict.fromkeys(values))}


def _table_row(values: list[str], tag: str, attrs: str = "") -> str:
    return f"<tr{attrs}>" + "".join(f"<{tag}>{html_escape(value)}</{tag}>" for value in values) + "</tr>"


def _format_statistic(column: str, value) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.2f}R" if column == "Std Error" else format_metric(column, value)


def _methods(row: dict[str, object], variant_rows: list[dict[str, object]]) -> str:
    if row["Row"] != BASELINE:
        return row["Method"]
    group_methods = (other["Method"] for other in variant_rows if other["Bias TF"] == row["Bias TF"] and other["Row"] != BASELINE)
    return ",".join(dict.fromkeys(group_methods))


def _page_rows(table: pd.DataFrame) -> list[dict[str, object]]:
    variant_columns = [column for column in table if column in IDENTITY_COLUMNS or column == "_risk_pct"]
    return [
        {**variant[variant_columns], **row, "_methods": _methods(row, variant["_bias"])}
        for _, variant in table.iterrows()
        for row in compare_with_baseline(variant["_bias"])
    ]


def _pairs_compared(table: pd.DataFrame) -> str:
    counts = {
        len({(row["Method"], row["Bias TF"]) for row in variant["_bias"] if row["Row"] != BASELINE}) for _, variant in table.iterrows()
    } or {0}
    fewest, most = min(counts), max(counts)
    count = str(most) if fewest == most else f"{fewest} to {most}"
    return f"{count} method and bias timeframe {'pair' if most == 1 else 'pairs'} compared per variant"


def _filters(rows: list[dict[str, object]]) -> str:
    orders = FILTER_ORDERS | {
        "method": _positions(row["Method"] for row in rows if row["Row"] != BASELINE),
        "bias-timeframe": _positions(timeframe for pair in BIAS_TIMEFRAMES.values() for timeframe in pair),
        "row": _positions((BASELINE, *BiasRelation)),
    }
    return render_filters(pd.DataFrame(rows), PAGE_FILTER_SPECS, orders, "rows")


def write_bias_html(table: pd.DataFrame, columns: list[str], bundle_dir: Path) -> Path:
    identity = [column for column in IDENTITY_COLUMNS if column in columns]
    rows = _page_rows(table)
    html = Template(BIAS_TEMPLATE.read_text(encoding="utf-8")).substitute(
        pairs=_pairs_compared(table),
        filters=_filters(rows),
        **filter_assets(),
        columns=_table_row([*identity, *BIAS_COLUMNS], "th"),
        rows="\n".join(
            _table_row(
                [
                    *(format_metric(column, row[column]) for column in identity),
                    *(_format_statistic(column, row[column]) for column in BIAS_COLUMNS),
                ],
                "td",
                f" {filter_attrs(row, PAGE_FILTER_SPECS)}",
            )
            for row in rows
        ),
        generated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    path = bundle_dir / "bias.html"
    path.write_text(html, encoding="utf-8")
    return path


__all__ = ["write_bias_html"]
