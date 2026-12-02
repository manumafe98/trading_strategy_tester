from __future__ import annotations

from pathlib import Path

from .cli import RunConfig
from .out_of_sample_permutation import OutOfSampleBars, OutOfSampleScore, OutOfSampleScores, out_of_sample_p_value, scored
from .permutation_page import (
    drawn_score, histogram_html, period_text, score_name, scorecard_headers, scorecard_row, write_permutation_page,
)


__all__ = ["write_walk_forward_permutation_html"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "walk_forward_permutation.html"
REAL_SCORE = "Real score"
SCORECARD_COLUMNS = (
    "Strategy", "Asset", "Walk-forward Trades", REAL_SCORE, "p-value", "N", "Scheme", "Seed", "Training and step",
    "Out-of-sample period",
)


def _no_p_value_reason(real: OutOfSampleScore | None, config: RunConfig) -> str:
    if real is None or real.trades == 0:
        return "no p-value: the walk-forward has no trades"
    return f"no p-value: the real walk-forward {score_name(config)} is undefined"


def write_walk_forward_permutation_html(
    folder: Path,
    config: RunConfig,
    months: tuple[int, int],
    out_of_sample: tuple[OutOfSampleBars, ...],
    scores: list[OutOfSampleScores],
) -> Path:
    real, *permuted = scores
    training, step = months
    rows = []
    histograms = []
    for item in out_of_sample:
        for strategy in config.strategies:
            key = strategy, item.asset
            real_score = real.get(key)
            permuted_scores = [result.get(key) for result in permuted]
            p_value = out_of_sample_p_value(real_score, permuted_scores)
            values = (
                strategy, item.asset,
                "" if real_score is None else real_score.trades,
                "" if p_value is None else f"{real_score.score:.4f}",
                _no_p_value_reason(real_score, config) if p_value is None else f"{p_value:.4f}",
                config.walk_forward_permutations, config.permutation_scheme, config.permutation_seed,
                f"{training} and {step} months",
                period_text(item.start, item.end),
            )
            rows.append(scorecard_row(values))
            histograms.append(histogram_html(
                strategy, item.asset, None if p_value is None else real_score.score,
                [drawn_score(scored(result)) for result in permuted_scores], score_name(config),
            ))
    return write_permutation_page(
        folder / "walk_forward_permutation.html", TEMPLATE, config,
        columns=scorecard_headers(SCORECARD_COLUMNS, REAL_SCORE, f"Real {score_name(config)}"),
        rows="\n".join(rows),
        histograms="\n".join(histograms),
    )
