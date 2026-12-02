from __future__ import annotations

import math
from html import escape as html_escape
from pathlib import Path

import pandas as pd

from .cli import RunConfig
from .in_sample_permutation import InSampleBars, permutation_p_value
from .permutation_page import histogram_html, period_text, score_name, scorecard_headers, scorecard_row, write_permutation_page
from .search import BestScore, BestScores, trade_floor
from .strategy_params import format_param_value
from .variant_text import FIELD_COLUMNS, TIMEFRAME_ORDER


__all__ = ["write_permutation_html"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "in_sample_permutation.html"
REAL_BEST_SCORE = "Real best score"
SCORECARD_COLUMNS = (
    "Strategy", "Asset", "Variants tried", REAL_BEST_SCORE, "p-value", "N", "Scheme", "Seed", "In-sample period", "Permuted TF",
)


def _no_p_value_reason(real: BestScore | None, config: RunConfig) -> str:
    if real is None:
        return f"no p-value: no variant has {trade_floor(config)} in-sample trades"
    return f"no p-value: the real best {score_name(config)} is undefined"


def _best_score(result: BestScore | None) -> float | None:
    return None if result is None else result.score


def _value_order(value: str) -> tuple[int, float, str]:
    try:
        number = float(value)
    except ValueError:
        number = math.inf
    return TIMEFRAME_ORDER.get(value, -1), number, value


def _covered_values(table: pd.DataFrame) -> list[tuple[str, list[str]]]:
    values: dict[str, set[str]] = {}
    for column in FIELD_COLUMNS:
        if column in table:
            values[column] = {str(value) for value in table[column].dropna() if str(value)}
    for params in table.get("_strategy_params", pd.Series(dtype=object)):
        for name, value in (params or {}).items():
            values.setdefault(name, set()).add(format_param_value(value))
    covered = [(name, sorted(items, key=_value_order)) for name, items in values.items() if items]
    return [(name, [f"{item}R" for item in items] if name == "RR" else items) for name, items in covered]


def _variants_covered_html(strategy: str, asset: str, table: pd.DataFrame) -> str:
    parts = " | ".join(f"{name} {', '.join(items)}" for name, items in _covered_values(table)) or "no variant ran"
    return f"<li>{html_escape(f'{strategy} {asset}: {parts}')}</li>"


def _notes_html(config: RunConfig) -> str:
    notes = ["Earlier searches are not included: a p-value covers only the variants of this run."]
    if config.bias:
        notes.append("The selected bias is not covered: permutations score every variant without a bias.")
    return "\n".join(f"<li>{html_escape(note)}</li>" for note in notes)


def write_permutation_html(
    folder: Path,
    config: RunConfig,
    in_sample: tuple[InSampleBars, ...],
    table: pd.DataFrame,
    scores: list[BestScores],
) -> Path:
    real, *permuted = scores
    rows = []
    histograms = []
    variants_covered = []
    for item in in_sample:
        for strategy in config.strategies:
            key = strategy, item.asset
            variants = table[(table["Strategy"] == strategy) & (table["Asset"] == item.asset)] if not table.empty else table
            permuted_scores = [result[key] for result in permuted]
            p_value = permutation_p_value(real[key], permuted_scores)
            values = (
                strategy, item.asset, len(variants),
                "" if p_value is None else f"{real[key].score:.4f}",
                _no_p_value_reason(real[key], config) if p_value is None else f"{p_value:.4f}",
                config.permutations, config.permutation_scheme, config.permutation_seed, period_text(item.start, item.end),
                item.permuted_timeframe,
            )
            rows.append(scorecard_row(values))
            variants_covered.append(_variants_covered_html(strategy, item.asset, variants))
            histograms.append(histogram_html(
                strategy, item.asset, _best_score(real[key]), [_best_score(result) for result in permuted_scores],
                f"best {score_name(config)}",
            ))
    return write_permutation_page(
        folder / "in_sample_permutation.html", TEMPLATE, config,
        columns=scorecard_headers(SCORECARD_COLUMNS, REAL_BEST_SCORE, f"Real best {score_name(config)}"),
        rows="\n".join(rows),
        histograms="\n".join(histograms),
        variants_covered="\n".join(variants_covered),
        notes=_notes_html(config),
    )
