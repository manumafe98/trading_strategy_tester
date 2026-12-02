from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .cli import RunConfig
from .data import load_financing
from .in_sample_permutation import low_timeframe_bars, permutation_p_value
from .permutation import permuted_bars
from .runner import engine_frame, out_of_sample_results
from .search import BestScore, selection_metric
from .settings import load_assets
from .split import SELECT_BY
from .strategy_loader import load_strategy
from .types import OutOfSampleScore, VariantBatchTask


__all__ = [
    "OutOfSampleBars", "OutOfSamplePermutationJob", "OutOfSampleScore", "OutOfSampleScores", "out_of_sample_jobs",
    "out_of_sample_p_value", "out_of_sample_scores", "rank_one_variants",
]


@dataclass(frozen=True)
class OutOfSampleBars:
    asset: str
    permuted_timeframe: str
    path: str
    cutoff: int
    start: pd.Timestamp
    end: pd.Timestamp


OutOfSampleScores = dict[tuple[str, str], OutOfSampleScore]


@dataclass(frozen=True)
class OutOfSamplePermutationJob:
    config: RunConfig
    bars: tuple[OutOfSampleBars, ...]
    variants: tuple[VariantBatchTask, ...]
    number: int | None


def rank_one_variants(table: pd.DataFrame, min_trades: int) -> pd.DataFrame:
    if table.empty:
        return table
    return table[(table["IS Rank"] == 1) & (table["Trades"] >= min_trades)]


def out_of_sample_jobs(
    config: RunConfig, bars: tuple[OutOfSampleBars, ...], variants: tuple[VariantBatchTask, ...]
) -> list[OutOfSamplePermutationJob]:
    return [OutOfSamplePermutationJob(config, bars, variants, number) for number in (None, *range(1, config.oos_permutations + 1))]


def out_of_sample_scores(job: OutOfSamplePermutationJob) -> OutOfSampleScores:
    asset_configs = load_assets()
    metric = SELECT_BY[selection_metric(job.config)]
    scores: OutOfSampleScores = {}
    for item in job.bars:
        variants = [task for task in job.variants if task["asset"] == item.asset]
        if not variants:
            continue
        asset_cfg = asset_configs[item.asset]
        history = pd.read_pickle(item.path)
        if job.number is not None:
            history = permuted_bars(
                history, asset_cfg, start=item.cutoff - 1, end=len(history), scheme=job.config.permutation_scheme,
                seed=job.config.permutation_seed, asset=item.asset, number=job.number,
            )
        cutoff_time = history.index[item.cutoff]
        for task in variants:
            low_timeframe = task["low_timeframe"]
            data = engine_frame(low_timeframe_bars(history, item.permuted_timeframe, low_timeframe, asset_cfg))
            financing = load_financing(item.asset, asset_cfg, low_timeframe, data) if job.config.with_costs else None
            cutoff = int(data.index.searchsorted(cutoff_time))
            task = {**task, "asset_cfg": asset_cfg, "financing": financing, "oos_cutoff": cutoff}
            scores[task["strategy"], item.asset] = out_of_sample_results(task, load_strategy(task["strategy"]), data, metric)
    return scores


def _scored(result: OutOfSampleScore | None) -> BestScore | None:
    if result is None or result.trades == 0:
        return None
    return BestScore(result.score, math.isnan(result.score) and result.total_return > 0)


def out_of_sample_p_value(real: OutOfSampleScore | None, permuted: list[OutOfSampleScore | None]) -> float | None:
    return permutation_p_value(_scored(real), [_scored(result) for result in permuted])
