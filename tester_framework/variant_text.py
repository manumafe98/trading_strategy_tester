from __future__ import annotations

from dataclasses import dataclass
from html import escape as html_escape

import pandas as pd

from .settings import TIMEFRAMES
from .strategy_params import format_param_value


ASSET_COLORS = ["#f9c22e", "#ff922b", "#4c8bf5", "#5cc9c8", "#b197fc", "#69db7c"]
TIMEFRAME_COLUMNS = ("High TF", "Low TF")
TIMEFRAME_ORDER = {timeframe: index for index, timeframe in enumerate(TIMEFRAMES)}
FIELD_COLUMNS = (*TIMEFRAME_COLUMNS, "Session", "RR", "Exit Mode", "Stop Distance", "Sizing")


@dataclass(frozen=True)
class VariantField:
    name: str
    value: str
    differs: bool

    @property
    def text(self) -> str:
        return f"{self.value}R" if self.name == "RR" else self.value

    @property
    def sort_text(self) -> str:
        return str(TIMEFRAME_ORDER.get(self.value, self.value)) if self.name in TIMEFRAME_COLUMNS else self.text


@dataclass(frozen=True)
class VariantParam(VariantField):
    strategy: str
    is_default: bool

    @property
    def text(self) -> str:
        return f"{self.name}={self.value}"


@dataclass(frozen=True)
class Variant:
    asset: str
    asset_color: str
    strategy: str
    fields: tuple[VariantField, ...]
    params: tuple[VariantParam, ...]

    @property
    def sort_text(self) -> str:
        return " ".join([self.asset, self.strategy, *(item.sort_text for item in self._items if item.differs)])

    def html(self) -> str:
        return self._html([item.text for item in self._items if item.differs])

    def full_html(self) -> str:
        return self._html([item.text for item in self._items])

    def full_text(self) -> str:
        return " ".join([self.asset, self.strategy, *(item.text for item in self._items)])

    def labelled_text(self) -> str:
        fields = [f"{field.name} {field.text}" for field in self.fields if field.value]
        return " | ".join([*fields, *(param.text for param in self.params)])

    @property
    def _items(self) -> list[VariantField]:
        return [item for item in (*self.fields, *self.params) if item.text]

    def _html(self, texts: list[str]) -> str:
        asset = f'<span class="asset" style="color:{self.asset_color}">{html_escape(self.asset)}</span>'
        return " ".join([asset, *(f"<span>{html_escape(part)}</span>" for part in (self.strategy, *texts))])


@dataclass(frozen=True)
class RunVariants:
    variants: tuple[Variant, ...]
    shared: tuple[str, ...]

    def shared_html(self) -> str:
        if not self.shared:
            return ""
        values = " | ".join(f'<span class="shared-value">{html_escape(text)}</span>' for text in self.shared)
        return f'<p class="shared-values">Shared values: {values}</p>'


def _field_value(row: pd.Series, column: str) -> str:
    value = row.get(column)
    return "" if pd.isna(value) else str(value)


def _param_values(row: pd.Series, column: str) -> dict[str, str]:
    return {name: format_param_value(value) for name, value in row.get(column, {}).items()}


def _differing(value_sets: list[dict[str, str]]) -> set[str]:
    distinct: dict[str, set[str]] = {}
    for values in value_sets:
        for name, value in values.items():
            distinct.setdefault(name, set()).add(value)
    return {name for name, values in distinct.items() if len(values) > 1}


def _asset_colors(assets: list[str]) -> dict[str, str]:
    return {asset: ASSET_COLORS[index % len(ASSET_COLORS)] for index, asset in enumerate(dict.fromkeys(assets))}


def _shared_texts(variants: list[Variant]) -> tuple[str, ...]:
    several_strategies = len({variant.strategy for variant in variants}) > 1
    fields = [f"{field.name} {field.value}" for variant in variants for field in variant.fields if field.value and not field.differs]
    params = [
        f"{param.strategy} {param.name} {param.value}" if several_strategies else f"{param.name} {param.value}"
        for variant in variants
        for param in variant.params
        if not param.differs and not param.is_default
    ]
    return tuple(dict.fromkeys([*fields, *params]))


def describe_variants(table: pd.DataFrame) -> RunVariants:
    rows = [row for _, row in table.iterrows()]
    row_fields = [{column: _field_value(row, column) for column in FIELD_COLUMNS} for row in rows]
    row_params = [_param_values(row, "_strategy_params") for row in rows]
    differing_fields, differing_params = _differing(row_fields), _differing(row_params)
    colors = _asset_colors([str(row["Asset"]) for row in rows])
    variants = []
    for row, fields, params in zip(rows, row_fields, row_params):
        asset, strategy = str(row["Asset"]), str(row["Strategy"])
        defaults = _param_values(row, "_param_defaults")
        variants.append(
            Variant(
                asset,
                colors[asset],
                strategy,
                tuple(VariantField(name, value, name in differing_fields) for name, value in fields.items()),
                tuple(
                    VariantParam(name, value, name in differing_params, strategy, value == defaults.get(name))
                    for name, value in params.items()
                ),
            )
        )
    return RunVariants(tuple(variants), _shared_texts(variants))


__all__ = ["TIMEFRAME_ORDER", "RunVariants", "Variant", "VariantField", "VariantParam", "describe_variants"]
