from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

from .cli import RunConfig
from .out_of_sample_permutation import (
    OutOfSampleBars, OutOfSampleScore, OutOfSampleScores, out_of_sample_p_value, rank_one_variants, scored,
)
from .permutation_page import (
    drawn_score, histogram_html, no_p_value_reason, period_text, score_name, scorecard_headers, scorecard_row, write_permutation_page,
)
from .variant_text import describe_variants


__all__ = ["REAL_SCORE", "write_out_of_sample_permutation_html", "write_out_of_sample_scorecard_page"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "out_of_sample_permutation.html"
REAL_SCORE = "Real score"
TRADES = "OOS Trades"
SCORECARD_COLUMNS = ("Strategy", "Asset", "Variant", TRADES, REAL_SCORE, "p-value", "N", "Scheme", "Seed", "Out-of-sample period")


def _no_p_value_reason(real: OutOfSampleScore | None, config: RunConfig) -> str:
    if real is not None and real.trades == 0:
        return "no p-value: the variant has no out-of-sample trades"
    return no_p_value_reason(real, config, f"out-of-sample {score_name(config)}")


def _variant_text(variant: pd.DataFrame) -> str:
    return describe_variants(variant.iloc[:1]).variants[0].labelled_text() if len(variant) else ""


def write_out_of_sample_scorecard_page(
    path: Path,
    template: Path,
    config: RunConfig,
    out_of_sample: tuple[OutOfSampleBars, ...],
    scores: list[OutOfSampleScores],
    *,
    columns: tuple[str, ...],
    trades_column: str,
    permutations: int,
    no_p_value: Callable[[OutOfSampleScore | None, RunConfig], str],
    page_values: Callable[[str, str], Mapping[str, object]],
) -> Path:
    real, *permuted = scores
    rows = []
    histograms = []
    for item in out_of_sample:
        for strategy in config.strategies:
            key = strategy, item.asset
            real_score = real.get(key)
            permuted_scores = [result.get(key) for result in permuted]
            p_value = out_of_sample_p_value(real_score, permuted_scores)
            values = {
                "Strategy": strategy,
                "Asset": item.asset,
                trades_column: "" if real_score is None else real_score.trades,
                REAL_SCORE: "" if p_value is None else f"{real_score.score:.4f}",
                "p-value": no_p_value(real_score, config) if p_value is None else f"{p_value:.4f}",
                "N": permutations,
                "Scheme": config.permutation_scheme,
                "Seed": config.permutation_seed,
                "Out-of-sample period": period_text(item.start, item.end),
                **page_values(strategy, item.asset),
            }
            rows.append(scorecard_row(values[column] for column in columns))
            histograms.append(histogram_html(
                strategy, item.asset, None if p_value is None else real_score.score,
                [drawn_score(scored(result)) for result in permuted_scores], score_name(config),
            ))
    return write_permutation_page(
        path, template, config,
        columns=scorecard_headers(columns, REAL_SCORE, f"Real {score_name(config)}"),
        rows="\n".join(rows),
        histograms="\n".join(histograms),
    )


def write_out_of_sample_permutation_html(
    folder: Path,
    config: RunConfig,
    out_of_sample: tuple[OutOfSampleBars, ...],
    table: pd.DataFrame,
    scores: list[OutOfSampleScores],
) -> Path:
    variants = rank_one_variants(table, config)

    def page_values(strategy: str, asset: str) -> dict[str, object]:
        variant = variants[(variants["Strategy"] == strategy) & (variants["Asset"] == asset)] if not variants.empty else variants
        return {"Variant": _variant_text(variant)}

    return write_out_of_sample_scorecard_page(
        folder / "out_of_sample_permutation.html", TEMPLATE, config, out_of_sample, scores,
        columns=SCORECARD_COLUMNS, trades_column=TRADES, permutations=config.oos_permutations,
        no_p_value=_no_p_value_reason, page_values=page_values,
    )
