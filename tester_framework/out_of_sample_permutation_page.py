from __future__ import annotations

from html import escape as html_escape
from pathlib import Path
from string import Template

import pandas as pd

from .cli import RunConfig
from .out_of_sample_permutation import OutOfSampleBars, OutOfSampleScore, OutOfSampleScores, out_of_sample_p_value, rank_one_variants
from .reports import table_assets
from .search import selection_metric, trade_floor
from .split import SELECT_BY
from .strategy_params import format_param_value
from .variant_text import FIELD_COLUMNS


__all__ = ["write_out_of_sample_permutation_html"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "out_of_sample_permutation.html"
REAL_SCORE = "Real score"
SCORECARD_COLUMNS = ("Strategy", "Asset", "Variant", "OOS Trades", REAL_SCORE, "p-value", "N", "Scheme", "Seed", "Out-of-sample period")


def _score_name(config: RunConfig) -> str:
    return SELECT_BY[selection_metric(config)]


def _no_p_value_reason(real: OutOfSampleScore | None, config: RunConfig) -> str:
    if real is None:
        return f"no p-value: no variant has {trade_floor(config)} in-sample trades"
    if real.trades == 0:
        return "no p-value: the variant has no out-of-sample trades"
    return f"no p-value: the real out-of-sample {_score_name(config)} is undefined"


def _variant_text(row: pd.Series) -> str:
    values = {column: row.get(column) for column in FIELD_COLUMNS}
    fields = [f"{column} {value}{'R' if column == 'RR' else ''}" for column, value in values.items() if not pd.isna(value) and value]
    params = [f"{name}={format_param_value(value)}" for name, value in (row.get("_strategy_params") or {}).items()]
    return " | ".join([*fields, *params])


def _period(item: OutOfSampleBars) -> str:
    return f"{item.start:%Y-%m-%d %H:%M} to {item.end:%Y-%m-%d %H:%M} UTC"


def _header(column: str, config: RunConfig) -> str:
    return f"Real {_score_name(config)}" if column == REAL_SCORE else column


def _cell(value: object) -> str:
    return f"<td>{html_escape(str(value))}</td>"


def write_out_of_sample_permutation_html(
    folder: Path,
    config: RunConfig,
    out_of_sample: tuple[OutOfSampleBars, ...],
    table: pd.DataFrame,
    scores: list[OutOfSampleScores],
) -> Path:
    real, *permuted = scores
    variants = rank_one_variants(table, trade_floor(config))
    rows = []
    for item in out_of_sample:
        for strategy in config.strategies:
            key = strategy, item.asset
            variant = variants[(variants["Strategy"] == strategy) & (variants["Asset"] == item.asset)] if not variants.empty else variants
            real_score = real.get(key)
            p_value = out_of_sample_p_value(real_score, [result.get(key) for result in permuted])
            values = (
                strategy, item.asset,
                _variant_text(variant.iloc[0]) if len(variant) else "",
                "" if real_score is None else real_score.trades,
                "" if p_value is None else f"{real_score.score:.4f}",
                _no_p_value_reason(real_score, config) if p_value is None else f"{p_value:.4f}",
                config.oos_permutations, config.permutation_scheme, config.permutation_seed, _period(item),
            )
            rows.append("<tr>" + "".join(_cell(value) for value in values) + "</tr>")
    headers = "".join(f"<th>{html_escape(_header(column, config))}</th>" for column in SCORECARD_COLUMNS)
    html = Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        strategy=html_escape(", ".join(config.strategies)),
        table_styles=table_assets()["table_styles"],
        columns=headers,
        rows="\n".join(rows),
    )
    path = folder / "out_of_sample_permutation.html"
    path.write_text(html, encoding="utf-8")
    return path
