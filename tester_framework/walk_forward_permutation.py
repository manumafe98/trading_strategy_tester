from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .cli import RunConfig
from .out_of_sample_permutation import (
    LowTimeframeBars, OutOfSampleBars, OutOfSampleScore, OutOfSampleScores, whole_period, whole_period_low_timeframe,
)
from .runner import walk_forward_slices
from .settings import load_assets
from .split import SELECT_BY
from .strategy_loader import load_strategy
from .types import VariantBatchTask
from .walk_forward import WalkForwardWindow, WindowBars, WindowSlice, walk_forward_curve, window_bars


__all__ = ["WalkForwardPermutationJob", "permutation_tasks", "variant_order", "walk_forward_jobs", "walk_forward_scores"]

VariantOrder = dict[tuple[str, str], tuple[int, ...]]


@dataclass(frozen=True)
class WalkForwardPermutationJob:
    config: RunConfig
    bars: tuple[OutOfSampleBars, ...]
    windows: dict[str, tuple[WalkForwardWindow, ...]]
    tasks: tuple[VariantBatchTask, ...]
    order: VariantOrder
    number: int | None


def permutation_tasks(tasks: list[VariantBatchTask]) -> list[VariantBatchTask]:
    return [{**task, "data_cache": None, "financing": None, "bias": {}} for task in tasks]


def variant_order(table: pd.DataFrame) -> VariantOrder:
    if table.empty:
        return {}
    return {(strategy, asset): tuple(group.index) for (strategy, asset), group in table.groupby(["Strategy", "Asset"], sort=False)}


def walk_forward_jobs(
    config: RunConfig,
    bars: tuple[OutOfSampleBars, ...],
    windows: dict[str, tuple[WalkForwardWindow, ...]],
    tasks: tuple[VariantBatchTask, ...],
    order: VariantOrder,
) -> list[WalkForwardPermutationJob]:
    numbers = (None, *range(1, config.walk_forward_permutations + 1))
    return [WalkForwardPermutationJob(config, bars, windows, tasks, order, number) for number in numbers]


def _variant_slices(job: WalkForwardPermutationJob) -> list[tuple[WindowSlice, ...]]:
    asset_configs = load_assets()
    slices: list[tuple[WindowSlice, ...]] = []
    for item in job.bars:
        tasks = [task for task in job.tasks if task["asset"] == item.asset]
        if not tasks:
            continue
        asset_cfg = asset_configs[item.asset]
        history = whole_period(job.config, job.number, item, asset_cfg)
        bars_by_low_timeframe: dict[str, tuple[LowTimeframeBars, tuple[WindowBars, ...]]] = {}
        for task in tasks:
            low_timeframe = task["low_timeframe"]
            if low_timeframe not in bars_by_low_timeframe:
                bars = whole_period_low_timeframe(job.config, item, asset_cfg, history, low_timeframe)
                bars_by_low_timeframe[low_timeframe] = bars, window_bars(bars.data.index, asset_cfg, job.windows[item.asset])
            bars, windows = bars_by_low_timeframe[low_timeframe]
            task = {**task, "asset_cfg": asset_cfg, "financing": bars.financing, "oos_cutoff": bars.cutoff, "walk_forward": windows}
            slices += walk_forward_slices(task, load_strategy(task["strategy"]), bars.data)
    return slices


def walk_forward_scores(job: WalkForwardPermutationJob) -> OutOfSampleScores:
    slices = _variant_slices(job)
    metric = SELECT_BY[job.config.select_by]
    scores: OutOfSampleScores = {}
    for key, positions in job.order.items():
        curve = walk_forward_curve([slices[position] for position in positions], metric, job.config.min_trades)
        scores[key] = OutOfSampleScore(curve.trades, curve.scores[metric], curve.scores["Return"])
    return scores
