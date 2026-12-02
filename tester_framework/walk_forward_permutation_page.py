from __future__ import annotations

from pathlib import Path

from .cli import RunConfig
from .out_of_sample_permutation import OutOfSampleBars, OutOfSampleScore, OutOfSampleScores
from .out_of_sample_permutation_page import REAL_SCORE, write_out_of_sample_scorecard_page
from .permutation_page import score_name


__all__ = ["write_walk_forward_permutation_html"]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "walk_forward_permutation.html"
TRADES = "Walk-forward Trades"
WINDOW_LENGTHS = "Training and walk-forward windows"
SCORECARD_COLUMNS = (
    "Strategy", "Asset", TRADES, REAL_SCORE, "p-value", "N", "Scheme", "Seed", WINDOW_LENGTHS, "Out-of-sample period",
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
    training_months, window_months = months
    return write_out_of_sample_scorecard_page(
        folder / "walk_forward_permutation.html", TEMPLATE, config, out_of_sample, scores,
        columns=SCORECARD_COLUMNS, trades_column=TRADES, permutations=config.walk_forward_permutations,
        no_p_value=_no_p_value_reason,
        page_values=lambda _strategy, _asset: {WINDOW_LENGTHS: f"{training_months} and {window_months} months"},
    )
