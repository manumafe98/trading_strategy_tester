from __future__ import annotations

import math
from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from string import Template

import pandas as pd

from .bias_rows import BASELINE, BiasRelation, compare_with_baseline
from .bias_selection import TOO_FEW_TRADES, BiasSelection, beat_baseline_out_of_sample, has_too_few_trades, select_bias
from .bias_values import BIAS_TIMEFRAMES
from .reports import FILTER_ORDERS, FILTER_SPECS, add_param_filters, filter_assets, filter_attrs, format_metric, render_filters
from .variant_text import describe_variants


BIAS_TEMPLATE = Path(__file__).resolve().parent / "templates" / "bias.html"
SELECTION_TEMPLATE = BIAS_TEMPLATE.with_name("bias_selection.html")
IDENTITY_COLUMNS = ("Strategy", "Asset", "High TF", "Low TF", "Session", "Params", "RR", "Exit Mode", "Stop Distance")
BIAS_COLUMNS = (
    "Method", "Bias TF", "Row", "Signals", "Trades", "Win Rate", "Expectancy R", "Vs Baseline R", "Std Error", "Return", "Return / DD",
    "Long", "Long Expectancy R", "Short", "Short Expectancy R", "Unavailable",
)
SPLIT_PAGE_COLUMNS = ("Selection", "OOS Trades", "OOS Expectancy R", "OOS Return", "OOS Return / DD")
SELECTION_COLUMNS = ("Selected Bias", "Beat Baseline Out-of-sample")
SELECTED = "selected"
SELECTED_ROW_CLASS = ' class="selected-bias"'
EXPLORATORY_NOTE = "Exploratory: these are full-period results without a split, so no bias is selected."
ROW_FILTER_SPECS = (("method", "Method", "_methods"), ("bias-timeframe", "Bias TF", "Bias TF"), ("row", "Row", "Row"))


def _positions(values) -> dict[str, int]:
    return {value: index for index, value in enumerate(dict.fromkeys(values))}


def _table_row(values: list[str], tag: str, attrs: str = "") -> str:
    return f"<tr{attrs}>" + "".join(f"<{tag}>{html_escape(value)}</{tag}>" for value in values) + "</tr>"


def _format_statistic(column: str, value) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.2f}R" if column == "Std Error" else format_metric(column, value)


def _methods(row: dict[str, object], variant_rows: list[dict[str, object]]) -> tuple[str, ...]:
    if row["Row"] != BASELINE:
        return (row["Method"],)
    group_methods = (other["Method"] for other in variant_rows if other["Bias TF"] == row["Bias TF"] and other["Row"] != BASELINE)
    return tuple(dict.fromkeys(group_methods))


def _selection_mark(row: dict[str, object], selection: BiasSelection) -> str:
    if row is selection.row:
        return SELECTED
    return TOO_FEW_TRADES if has_too_few_trades(row) else ""


def _with_selection_marks(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    selection = select_bias(rows)
    unset = dict.fromkeys(SPLIT_PAGE_COLUMNS, math.nan)
    return [{**unset, **row, "Selection": _selection_mark(row, selection)} for row in rows]


def _page_rows(table: pd.DataFrame, split: bool, filter_columns: list[str]) -> list[dict[str, object]]:
    variant_columns = [column for column in table if column in IDENTITY_COLUMNS or column in filter_columns]
    page_rows = []
    for _, variant in table.iterrows():
        identity = variant[variant_columns].to_dict()
        rows = compare_with_baseline(_with_selection_marks(variant["_bias"]) if split else variant["_bias"])
        page_rows += [{**identity, **row, "_methods": _methods(row, variant["_bias"])} for row in rows]
    return page_rows


def _pairs_compared(table: pd.DataFrame) -> str:
    counts = {
        len({(row["Method"], row["Bias TF"]) for row in variant["_bias"] if row["Row"] != BASELINE}) for _, variant in table.iterrows()
    } or {0}
    fewest, most = min(counts), max(counts)
    count = str(most) if fewest == most else f"{fewest} to {most}"
    return f"{count} method and bias timeframe {'pair' if most == 1 else 'pairs'} compared per variant"


def _selected_bias(selection: BiasSelection) -> str:
    if selection.row is None:
        return f"none: {selection.reason}"
    return " ".join(selection.row[column] for column in ("Method", "Bias TF", "Row"))


def _beat_mark(selection: BiasSelection) -> str:
    if selection.row is None:
        return ""
    return "yes" if beat_baseline_out_of_sample(selection) else "no"


def _selection_section(table: pd.DataFrame, identity: list[str]) -> str:
    selections = [select_bias(variant["_bias"]) for _, variant in table.iterrows()]
    beats = [beat_baseline_out_of_sample(selection) for selection in selections if selection.row]
    variants = "variant" if len(beats) == 1 else "variants"
    return Template(SELECTION_TEMPLATE.read_text(encoding="utf-8")).substitute(
        count=f"{sum(beats)} of {len(beats)} {variants} with a selected bias",
        columns=_table_row([*identity, *SELECTION_COLUMNS], "th"),
        rows="".join(
            _table_row(
                [*(format_metric(column, variant[column]) for column in identity), _selected_bias(selection), _beat_mark(selection)], "td"
            )
            for (_, variant), selection in zip(table.iterrows(), selections)
        ),
    )


def _filters(rows: list[dict[str, object]], specs: tuple[tuple[str, str, str], ...]) -> str:
    orders = FILTER_ORDERS | {
        "method": _positions(row["Method"] for row in rows if row["Row"] != BASELINE),
        "bias-timeframe": _positions(timeframe for pair in BIAS_TIMEFRAMES.values() for timeframe in pair),
        "row": _positions((BASELINE, *BiasRelation)),
    }
    return render_filters(pd.DataFrame(rows), specs, orders, "rows")


def write_bias_html(table: pd.DataFrame, columns: list[str], bundle_dir: Path, split: bool = False) -> Path:
    identity = [column for column in IDENTITY_COLUMNS if column in columns]
    bias_columns = (*SPLIT_PAGE_COLUMNS[:1], *BIAS_COLUMNS, *SPLIT_PAGE_COLUMNS[1:]) if split else BIAS_COLUMNS
    table, param_specs = add_param_filters(table, describe_variants(table).variants)
    variant_specs = (*FILTER_SPECS, *param_specs)
    filter_specs = (*variant_specs, *ROW_FILTER_SPECS)
    rows = _page_rows(table, split, [column for _, _, column in variant_specs])
    html = Template(BIAS_TEMPLATE.read_text(encoding="utf-8")).substitute(
        pairs=_pairs_compared(table),
        selection=_selection_section(table, identity) if split else f'<p class="pairs">{EXPLORATORY_NOTE}</p>',
        filters=_filters(rows, filter_specs),
        **filter_assets(),
        columns=_table_row([*identity, *bias_columns], "th"),
        rows="\n".join(
            _table_row(
                [
                    *(format_metric(column, row[column]) for column in identity),
                    *(_format_statistic(column, row[column]) for column in bias_columns),
                ],
                "td",
                f"{SELECTED_ROW_CLASS if row.get('Selection') == SELECTED else ''} {filter_attrs(row, filter_specs)}",
            )
            for row in rows
        ),
        generated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    path = bundle_dir / "bias.html"
    path.write_text(html, encoding="utf-8")
    return path


__all__ = ["write_bias_html"]
