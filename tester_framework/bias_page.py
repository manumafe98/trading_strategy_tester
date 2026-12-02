from __future__ import annotations

import math
from datetime import datetime
from html import escape as html_escape
from itertools import islice
from pathlib import Path
from string import Template

import pandas as pd

from .bias_rows import BASELINE, BiasRelation, compare_with_baseline
from .bias_selection import TOO_FEW_TRADES, BiasSelection, beat_baseline_out_of_sample, has_too_few_trades, select_bias
from .bias_values import BIAS_TIMEFRAMES
from .reports import (
    COLUMNS_SWITCH, FILTER_ORDERS, FILTER_SPECS, UNDEFINED_RATIO_COLUMNS, add_param_filters, class_attribute, filter_assets, filter_attrs,
    format_metric, metric_class, render_filters, sort_header, table_assets,
)
from .variant_text import Variant, describe_variants


BIAS_TEMPLATE = Path(__file__).resolve().parent / "templates" / "bias.html"
SELECTION_TEMPLATE = BIAS_TEMPLATE.with_name("bias_selection.html")
PINNED_COLUMNS = ("Method", "Bias TF", "Row")
BIAS_COLUMNS = (
    "Signals", "Trades", "Win Rate", "Expectancy R", "Vs Baseline R", "Std Error", "Return", "Return / DD",
    "Long", "Long Expectancy R", "Short", "Short Expectancy R", "Unavailable",
)
OOS_COLUMNS = ("OOS Trades", "OOS Expectancy R", "OOS Return", "OOS Return / DD")
SPLIT_PAGE_COLUMNS = ("Selection", *OOS_COLUMNS)
EXTRA_COLUMNS = ("Signals", "Long", "Long Expectancy R", "Short", "Short Expectancy R", "Unavailable", "OOS Return / DD")
TEXT_COLUMNS = ("Method", "Row", "Selection")
STATISTIC_COUNTS = {
    **dict.fromkeys(("Win Rate", "Expectancy R", "Vs Baseline R", "Std Error", "Return", "Return / DD"), "Trades"),
    "Long Expectancy R": "Long",
    "Short Expectancy R": "Short",
    **dict.fromkeys(OOS_COLUMNS[1:], "OOS Trades"),
}
SELECTED = "selected"
SELECTED_ROW_CLASS = ' class="selected-bias"'
EXPLORATORY_NOTE = "Exploratory: these are full-period results without a split, so no bias is selected."
ROW_FILTER_SPECS = (("method", "Method", "_methods"), ("bias-timeframe", "Bias TF", "Bias TF"), ("row", "Row", "Row"))


def _positions(values) -> dict[str, int]:
    return {value: index for index, value in enumerate(dict.fromkeys(values))}


BIAS_TIMEFRAME_ORDER = _positions(timeframe for pair in BIAS_TIMEFRAMES.values() for timeframe in pair)


def _format_statistic(column: str, value) -> str:
    if value is None or (pd.isna(value) and column not in UNDEFINED_RATIO_COLUMNS):
        return ""
    return f"{value:.2f}R" if column == "Std Error" else format_metric(column, value)


def _sort_value(column: str, row: dict[str, object]) -> str:
    value = row[column]
    if column in TEXT_COLUMNS:
        return str(value)
    if column == "Bias TF":
        return str(BIAS_TIMEFRAME_ORDER[value])
    has_trades = row.get(STATISTIC_COUNTS.get(column)) != 0
    return str(float(value)) if value is not None and has_trades and math.isfinite(value) else ""


def _column_classes(column: str) -> tuple[str, str]:
    return "pinned" if column in PINNED_COLUMNS else "", "extra" if column in EXTRA_COLUMNS else ""


def _header(column: str, with_costs: bool) -> str:
    net = ' <span class="net-label">Net</span>' if with_costs and column in STATISTIC_COUNTS else ""
    sort_type = ' data-sort-type="text"' if column in TEXT_COLUMNS else ""
    return sort_header(html_escape(column) + net, class_attribute(*_column_classes(column)) + sort_type)


def _cell(column: str, row: dict[str, object]) -> str:
    value = row[column]
    tone = metric_class(column, value) if column in STATISTIC_COUNTS and value is not None else ""
    sort_value = html_escape(_sort_value(column, row), quote=True)
    text = html_escape(_format_statistic(column, value))
    return f'<td{class_attribute(*_column_classes(column), tone)} data-sort-value="{sort_value}">{text}</td>'


def _methods(row: dict[str, object], variant_rows: list[dict[str, object]]) -> tuple[str, ...]:
    if row["Row"] != BASELINE:
        return (row["Method"],)
    group_methods = (other["Method"] for other in variant_rows if other["Bias TF"] == row["Bias TF"] and other["Row"] != BASELINE)
    return tuple(dict.fromkeys(group_methods))


def _selection_mark(row: dict[str, object], selection: BiasSelection | None, min_trades: int) -> str:
    if selection is not None and row is selection.row:
        return SELECTED
    return TOO_FEW_TRADES if has_too_few_trades(row, min_trades) else ""


def _with_selection_marks(rows: list[dict[str, object]], selection: BiasSelection | None, min_trades: int | None) -> list[dict[str, object]]:
    if min_trades is None:
        return rows
    unset = dict.fromkeys(SPLIT_PAGE_COLUMNS)
    return [{**unset, **row, "Selection": _selection_mark(row, selection, min_trades)} for row in rows]


def _page_rows(
    table: pd.DataFrame, selections: list[BiasSelection | None], filter_columns: list[str], min_trades: int | None
) -> list[dict[str, object]]:
    variant_columns = [column for column in table if column in filter_columns]
    page_rows = []
    for (_, variant), selection in zip(table.iterrows(), selections, strict=True):
        identity = variant[variant_columns].to_dict()
        rows = compare_with_baseline(_with_selection_marks(variant["_bias"], selection, min_trades))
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


def _selection_row(variant: Variant, selection: BiasSelection) -> str:
    selected_bias = _selected_bias(selection)
    beat = "" if selection.row is None else str(int(beat_baseline_out_of_sample(selection)))
    return (
        f'<tr><td class="variant pinned" data-sort-value="{html_escape(variant.sort_text, quote=True)}">{variant.html()}</td>'
        f'<td data-sort-value="{html_escape(selected_bias if selection.row else "", quote=True)}">{html_escape(selected_bias)}</td>'
        f'<td data-sort-value="{beat}">{_beat_mark(selection)}</td></tr>'
    )


def _selection_section(variants: tuple[Variant, ...], selections: list[BiasSelection]) -> str:
    beats = [beat_baseline_out_of_sample(selection) for selection in selections if selection.row]
    noun = "variant" if len(beats) == 1 else "variants"
    return Template(SELECTION_TEMPLATE.read_text(encoding="utf-8")).substitute(
        count=f"{sum(beats)} of {len(beats)} {noun} with a selected bias",
        columns=sort_header("Variant", ' class="pinned" data-sort-type="text"')
        + sort_header("Selected Bias", ' data-sort-type="text"')
        + sort_header("Beat Baseline Out-of-sample"),
        rows="".join(_selection_row(variant, selection) for variant, selection in zip(variants, selections)),
    )


def _verdict(selection: BiasSelection) -> str:
    parts = [("Selected bias", _selected_bias(selection))]
    if selection.row:
        parts.append(("Beat baseline out-of-sample", _beat_mark(selection)))
    return '<span class="verdict">' + " | ".join(f"{label} <b>{html_escape(value)}</b>" for label, value in parts) + "</span>"


def _variant_body(
    heading: str, rows: list[dict[str, object]], columns: tuple[str, ...], filter_specs: tuple[tuple[str, str, str], ...]
) -> str:
    bias_rows = "\n".join(
        f"<tr{SELECTED_ROW_CLASS if row.get('Selection') == SELECTED else ''} {filter_attrs(row, filter_specs)}>"
        + "".join(_cell(column, row) for column in columns)
        + "</tr>"
        for row in rows
    )
    return (
        f'<tbody class="row-group"><tr class="group-heading"><th scope="rowgroup" colspan="{len(columns)}"><div>{heading}</div></th></tr>\n'
        f"{bias_rows}\n</tbody>"
    )


def _filters(rows: list[dict[str, object]], specs: tuple[tuple[str, str, str], ...]) -> str:
    orders = FILTER_ORDERS | {
        "method": _positions(row["Method"] for row in rows if row["Row"] != BASELINE),
        "bias-timeframe": BIAS_TIMEFRAME_ORDER,
        "row": _positions((BASELINE, *BiasRelation)),
    }
    return render_filters(pd.DataFrame(rows), specs, orders, "rows")


def write_bias_html(
    table: pd.DataFrame, bundle_dir: Path, *, split: bool = False, with_costs: bool = False, min_trades: int | None
) -> Path:
    if split and min_trades is None:
        raise ValueError("a split bias page needs a trade floor")
    selection_columns = SPLIT_PAGE_COLUMNS[:1] if min_trades is not None else ()
    columns = (*PINNED_COLUMNS, *selection_columns, *BIAS_COLUMNS, *(OOS_COLUMNS if split else ()))
    described = describe_variants(table)
    selections = [select_bias(variant["_bias"], min_trades) if split else None for _, variant in table.iterrows()]
    verdicts = [f" {_verdict(selection)}" if selection else "" for selection in selections]
    table, param_specs = add_param_filters(table, described.variants)
    variant_specs = (*FILTER_SPECS, *param_specs)
    filter_specs = (*variant_specs, *ROW_FILTER_SPECS)
    rows = _page_rows(table, selections, [column for _, _, column in variant_specs], min_trades)
    remaining = iter(rows)
    bodies = [
        _variant_body(variant.html() + verdict, list(islice(remaining, len(row["_bias"]))), columns, filter_specs)
        for variant, verdict, (_, row) in zip(described.variants, verdicts, table.iterrows())
    ]
    html = Template(BIAS_TEMPLATE.read_text(encoding="utf-8")).substitute(
        pairs=_pairs_compared(table),
        selection=_selection_section(described.variants, selections) if split else f'<p class="pairs">{EXPLORATORY_NOTE}</p>',
        filters=_filters(rows, filter_specs),
        **filter_assets(),
        **table_assets(),
        columns_switch=COLUMNS_SWITCH.read_text(encoding="utf-8"),
        shared_values=described.shared_html(),
        columns="".join(_header(column, with_costs) for column in columns),
        rows="\n".join(bodies),
        generated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    path = bundle_dir / "bias.html"
    path.write_text(html, encoding="utf-8")
    return path


__all__ = ["write_bias_html"]
