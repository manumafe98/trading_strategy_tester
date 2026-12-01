from __future__ import annotations

import re
from html import unescape


def text_of(markup: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", "", markup)).split())


def attribute(markup: str, name: str) -> str | None:
    found = re.search(rf'\s{name}="([^"]*)"', markup.partition(">")[0])
    return unescape(found.group(1)) if found else None


def has_class(markup: str, name: str) -> bool:
    return name in (attribute(markup, "class") or "").split()


def table_markup(html: str, table_id: str) -> str:
    return re.search(rf'<table[^>]* id="{table_id}".*?</table>', html, re.S).group(0)


def header_cells(html: str, table_id: str = "bias-table") -> dict[str, str]:
    head = re.search(r"<thead>.*?</thead>", table_markup(html, table_id), re.S).group(0)
    return {text_of(cell): cell for cell in re.findall(r"<th[ >].*?</th>", head, re.S)}


def _rows(html: str, table_id: str) -> list[tuple[str, str]]:
    return re.findall(r"<tr([^>]*)>(<td.*?)</tr>", table_markup(html, table_id), re.S)


def row_cells(html: str, table_id: str = "bias-table") -> list[dict[str, str]]:
    names = list(header_cells(html, table_id))
    return [dict(zip(names, re.findall(r"<td.*?</td>", cells, re.S), strict=True)) for _, cells in _rows(html, table_id)]


def table_rows(html: str, table_id: str = "bias-table") -> list[dict[str, str]]:
    tags = [tag for tag, _ in _rows(html, table_id)]
    return [
        {name: text_of(cell) for name, cell in cells.items()} | dict(re.findall(r'data-([\w-]+)="(.*?)"', tag))
        for tag, cells in zip(tags, row_cells(html, table_id), strict=True)
    ]


def variant_groups(html: str) -> list[tuple[str, list[list[str]]]]:
    groups = []
    for body in re.findall(r"<tbody.*?</tbody>", table_markup(html, "bias-table"), re.S):
        heading, *rows = re.findall(r"<tr.*?</tr>", body, re.S)
        groups.append((text_of(heading), [[text_of(cell) for cell in re.findall(r"<td.*?</td>", row, re.S)] for row in rows]))
    return groups
