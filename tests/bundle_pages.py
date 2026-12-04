from __future__ import annotations

import re
from html import unescape

from tester_framework.bias_rows import BASELINE, BiasRelation

MAIN_TABLE_IDS = "results-table|bias-table"
VARIANT = {
    "Strategy": "ema50", "Asset": "MGC", "High TF": "1h", "Low TF": "5m", "Session": "ny", "RR": "2", "Exit Mode": "fixed",
    "Stop Distance": "", "Params": "", "Return": 1.0, "Max DD": 2.0, "Sharpe Ratio": 0.5, "Return / DD": 0.5, "Profit Factor": 1.5,
    "Sizing": "Risk 1%",
    "_analytics": {"trades": []}, "_strategy_metrics": {}, "_strategy_params": {}, "_param_defaults": {},
}
VARIANT_WITH_BIAS_ROWS = {"Strategy": "ema50", "Asset": "MNQ", "High TF": "5m", "Low TF": "1m", "RR": "1", "Exit Mode": "fixed", "Sizing": "Risk 1%"}


def bias_row(method, bias_timeframe, row, **values) -> dict:
    defaults = {
        "Method": method, "Bias TF": bias_timeframe, "Row": str(row), "Signals": 50, "Trades": 40, "Win Rate": 55.0,
        "Expectancy R": 0.1, "Std Error": 0.16, "Return": 4.0, "Return / DD": 1.5, "Long": 30, "Long Expectancy R": 0.2,
        "Short": 10, "Short Expectancy R": -0.2, "Unavailable": 3, "_expectancy": 0.1,
    }
    return defaults | values


def group(bias_timeframe, *methods, **values) -> list[dict]:
    rows = [bias_row(method, bias_timeframe, relation, **values) for method in methods for relation in BiasRelation]
    return [bias_row("", bias_timeframe, BASELINE, **values), *rows]


def variant(*groups, **identity) -> dict:
    return VARIANT_WITH_BIAS_ROWS | identity | {"_bias": [row for rows in groups for row in rows]}


def text_of(markup: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", "", markup)).split())


def attribute(markup: str, name: str) -> str | None:
    found = re.search(rf'\s{name}="([^"]*)"', markup.partition(">")[0])
    return unescape(found.group(1)) if found else None


def has_class(markup: str, name: str) -> bool:
    return name in (attribute(markup, "class") or "").split()


def table_markup(html: str, table_id: str = MAIN_TABLE_IDS) -> str:
    return re.search(rf'<table[^>]* id="(?:{table_id})".*?</table>', html, re.S).group(0)


def header_cells(html: str, table_id: str = MAIN_TABLE_IDS) -> dict[str, str]:
    head = re.search(r"<thead>.*?</thead>", table_markup(html, table_id), re.S).group(0)
    return {text_of(cell): cell for cell in re.findall(r"<th[ >].*?</th>", head, re.S)}


def _rows(html: str, table_id: str) -> list[tuple[str, str]]:
    return re.findall(r"<tr([^>]*)>(<td.*?)</tr>", table_markup(html, table_id), re.S)


def row_cells(html: str, table_id: str = MAIN_TABLE_IDS) -> list[dict[str, str]]:
    names = list(header_cells(html, table_id))
    return [dict(zip(names, re.findall(r"<td.*?</td>", cells, re.S), strict=True)) for _, cells in _rows(html, table_id)]


def table_rows(html: str, table_id: str = MAIN_TABLE_IDS) -> list[dict[str, str]]:
    tags = [tag for tag, _ in _rows(html, table_id)]
    return [
        {name: text_of(cell) for name, cell in cells.items()} | dict(re.findall(r'data-([\w-]+)="(.*?)"', tag))
        for tag, cells in zip(tags, row_cells(html, table_id), strict=True)
    ]


def sort_values(html: str, column: str, table_id: str = MAIN_TABLE_IDS) -> list[str]:
    return [attribute(cells[column], "data-sort-value") for cells in row_cells(html, table_id)]


def menu_options(html: str, key: str) -> list[str]:
    menu = re.search(rf'data-filter-menu="{key}".*?</details>', html, re.S)
    return re.findall(r'<input[^>]+value="([^"]+)"', menu.group(0)) if menu else []


def variant_groups(html: str) -> list[tuple[str, list[list[str]]]]:
    groups = []
    for body in re.findall(r"<tbody.*?</tbody>", table_markup(html), re.S):
        heading, *rows = re.findall(r"<tr.*?</tr>", body, re.S)
        groups.append((text_of(heading), [[text_of(cell) for cell in re.findall(r"<td.*?</td>", row, re.S)] for row in rows]))
    return groups
