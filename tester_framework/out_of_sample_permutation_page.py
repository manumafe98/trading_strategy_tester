from __future__ import annotations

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


__all__ = ["write_out_of_sample_permutation_html"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "out_of_sample_permutation.html"
REAL_SCORE = "Real score"
SCORECARD_COLUMNS = ("Strategy", "Asset", "Variant", "OOS Trades", REAL_SCORE, "p-value", "N", "Scheme", "Seed", "Out-of-sample period")


def _no_p_value_reason(real: OutOfSampleScore | None, config: RunConfig) -> str:
    if real is not None and real.trades == 0:
        return "no p-value: the variant has no out-of-sample trades"
    return no_p_value_reason(real, config, f"out-of-sample {score_name(config)}")


def _variant_text(variant: pd.DataFrame) -> str:
    return describe_variants(variant.iloc[:1]).variants[0].labelled_text() if len(variant) else ""


def write_out_of_sample_permutation_html(
    folder: Path,
    config: RunConfig,
    out_of_sample: tuple[OutOfSampleBars, ...],
    table: pd.DataFrame,
    scores: list[OutOfSampleScores],
) -> Path:
    real, *permuted = scores
    variants = rank_one_variants(table, config)
    rows = []
    histograms = []
    for item in out_of_sample:
        for strategy in config.strategies:
            key = strategy, item.asset
            variant = variants[(variants["Strategy"] == strategy) & (variants["Asset"] == item.asset)] if not variants.empty else variants
            real_score = real.get(key)
            permuted_scores = [result.get(key) for result in permuted]
            p_value = out_of_sample_p_value(real_score, permuted_scores)
            values = (
                strategy, item.asset,
                _variant_text(variant),
                "" if real_score is None else real_score.trades,
                "" if p_value is None else f"{real_score.score:.4f}",
                _no_p_value_reason(real_score, config) if p_value is None else f"{p_value:.4f}",
                config.oos_permutations, config.permutation_scheme, config.permutation_seed,
                period_text(item.start, item.end),
            )
            rows.append(scorecard_row(values))
            histograms.append(histogram_html(
                strategy, item.asset, None if p_value is None else real_score.score,
                [drawn_score(scored(result)) for result in permuted_scores], score_name(config),
            ))
    return write_permutation_page(
        folder / "out_of_sample_permutation.html", TEMPLATE, config,
        columns=scorecard_headers(SCORECARD_COLUMNS, REAL_SCORE, f"Real {score_name(config)}"),
        rows="\n".join(rows),
        histograms="\n".join(histograms),
    )
