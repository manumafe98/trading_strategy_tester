from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from .cli import RunConfig
from .data import load_financing
from .financing import FinancingSchedule
from .in_sample_permutation import low_timeframe_bars, permutation_p_value
from .models import AssetConfig
from .permutation import permuted_bars
from .runner import engine_frame, out_of_sample_results
from .search import BestScore, selection_metric, trade_floor
from .settings import load_assets
from .split import SELECT_BY
from .strategy_loader import load_strategy
from .types import OutOfSampleScore, VariantBatchTask


__all__ = [
    "LowTimeframeBars", "OutOfSampleBars", "OutOfSamplePermutationJob", "OutOfSampleScore", "OutOfSampleScores", "attach_variant_tasks",
    "out_of_sample_jobs", "out_of_sample_p_value", "out_of_sample_scores", "rank_one_tasks", "rank_one_variants", "scored",
    "variants_with_bars", "whole_period", "whole_period_low_timeframe",
]

VARIANT_TASK = "_variant_task"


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


@dataclass(frozen=True)
class LowTimeframeBars:
    data: pd.DataFrame
    financing: FinancingSchedule | None
    cutoff: int


def attach_variant_tasks(tasks: list[VariantBatchTask], batches: list[list[dict[str, object]]]) -> None:
    for task, batch in zip(tasks, batches, strict=True):
        for variant, row in zip(task["variants"], batch, strict=True):
            row[VARIANT_TASK] = {**task, "variants": (variant,), "data_cache": None, "financing": None, "bias": {}}


def rank_one_variants(table: pd.DataFrame, config: RunConfig) -> pd.DataFrame:
    if table.empty:
        return table
    return table[(table["IS Rank"] == 1) & (table["Trades"] >= trade_floor(config))]


def rank_one_tasks(table: pd.DataFrame, config: RunConfig) -> tuple[VariantBatchTask, ...]:
    return tuple(rank_one_variants(table, config).get(VARIANT_TASK, ()))


def out_of_sample_jobs(
    config: RunConfig, bars: tuple[OutOfSampleBars, ...], variants: tuple[VariantBatchTask, ...]
) -> list[OutOfSamplePermutationJob]:
    return [OutOfSamplePermutationJob(config, bars, variants, number) for number in (None, *range(1, config.oos_permutations + 1))]


def whole_period(config: RunConfig, number: int | None, item: OutOfSampleBars, asset_cfg: AssetConfig) -> pd.DataFrame:
    history = pd.read_pickle(item.path)
    if number is None:
        return history
    anchored_on_last_in_sample_close = item.cutoff - 1
    return permuted_bars(
        history, asset_cfg, start=anchored_on_last_in_sample_close, end=len(history), scheme=config.permutation_scheme,
        seed=config.permutation_seed, asset=item.asset, number=number,
    )


def whole_period_low_timeframe(
    config: RunConfig, item: OutOfSampleBars, asset_cfg: AssetConfig, history: pd.DataFrame, low_timeframe: str
) -> LowTimeframeBars:
    data = engine_frame(low_timeframe_bars(history, item.permuted_timeframe, low_timeframe, asset_cfg))
    financing = load_financing(item.asset, asset_cfg, low_timeframe, data) if config.with_costs else None
    return LowTimeframeBars(data, financing, int(data.index.searchsorted(history.index[item.cutoff])))


def variants_with_bars(
    config: RunConfig, number: int | None, bars: tuple[OutOfSampleBars, ...], tasks: tuple[VariantBatchTask, ...]
) -> Iterator[tuple[VariantBatchTask, LowTimeframeBars]]:
    asset_configs = load_assets()
    for item in bars:
        asset_tasks = [task for task in tasks if task["asset"] == item.asset]
        if not asset_tasks:
            continue
        asset_cfg = asset_configs[item.asset]
        history = whole_period(config, number, item, asset_cfg)
        bars_by_low_timeframe: dict[str, LowTimeframeBars] = {}
        for task in asset_tasks:
            low_timeframe = task["low_timeframe"]
            if low_timeframe not in bars_by_low_timeframe:
                bars_by_low_timeframe[low_timeframe] = whole_period_low_timeframe(config, item, asset_cfg, history, low_timeframe)
            low_timeframe_bars = bars_by_low_timeframe[low_timeframe]
            yield (
                {**task, "asset_cfg": asset_cfg, "financing": low_timeframe_bars.financing, "oos_cutoff": low_timeframe_bars.cutoff},
                low_timeframe_bars,
            )


def out_of_sample_scores(job: OutOfSamplePermutationJob) -> OutOfSampleScores:
    metric = SELECT_BY[selection_metric(job.config)]
    scores: OutOfSampleScores = {}
    for task, bars in variants_with_bars(job.config, job.number, job.bars, job.variants):
        scores[task["strategy"], task["asset"]] = out_of_sample_results(task, load_strategy(task["strategy"]), bars.data, metric)
    return scores


def scored(result: OutOfSampleScore | None) -> BestScore | None:
    if result is None or result.trades == 0:
        return None
    return BestScore(result.score, math.isnan(result.score) and result.total_return > 0)


def out_of_sample_p_value(real: OutOfSampleScore | None, permuted: list[OutOfSampleScore | None]) -> float | None:
    return permutation_p_value(scored(real), [scored(result) for result in permuted])
