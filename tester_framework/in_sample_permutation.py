from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .cli import RunConfig
from .data import resample_data
from .models import AssetConfig
from .permutation import permuted_bars
from .search import BestScore, BestScores, best_scores
from .settings import TIMEFRAMES, load_assets


__all__ = [
    "COARSE_PERMUTATIONS", "InSampleBars", "PermutationJob", "low_timeframe_bars", "permutation_jobs", "permutation_p_value",
    "permutation_scores",
]

COARSE_PERMUTATIONS = 100


@dataclass(frozen=True)
class InSampleBars:
    asset: str
    permuted_timeframe: str
    low_timeframes: tuple[str, ...]
    path: str
    start: pd.Timestamp
    end: pd.Timestamp


@dataclass(frozen=True)
class PermutationJob:
    config: RunConfig
    in_sample: tuple[InSampleBars, ...]
    number: int | None


def low_timeframe_bars(bars: pd.DataFrame, permuted_timeframe: str, low_timeframe: str, asset_cfg: AssetConfig) -> pd.DataFrame:
    if low_timeframe == permuted_timeframe:
        return bars
    return resample_data(bars, TIMEFRAMES[low_timeframe], asset_cfg)


def permutation_jobs(config: RunConfig, in_sample: tuple[InSampleBars, ...]) -> list[PermutationJob]:
    return [PermutationJob(config, in_sample, number) for number in (None, *range(1, config.permutations + 1))]


def permutation_scores(job: PermutationJob) -> BestScores:
    asset_configs = load_assets()
    bars: dict[str, dict[str, pd.DataFrame]] = {}
    for item in job.in_sample:
        asset_cfg = asset_configs[item.asset]
        history = pd.read_pickle(item.path)
        if job.number is not None:
            history = permuted_bars(
                history, asset_cfg, start=0, end=len(history), scheme=job.config.permutation_scheme,
                seed=job.config.permutation_seed, asset=item.asset, number=job.number,
            )
        bars[item.asset] = {
            low_timeframe: low_timeframe_bars(history, item.permuted_timeframe, low_timeframe, asset_cfg)
            for low_timeframe in item.low_timeframes
        }
    return best_scores(job.config, bars)


def _reaches(permuted: BestScore | None, real_score: float) -> bool:
    return permuted is not None and (permuted.unscored_profit or permuted.score >= real_score)


def permutation_p_value(real: BestScore | None, permuted: list[BestScore | None]) -> float | None:
    if real is None or math.isnan(real.score):
        return None
    reached = sum(_reaches(scores, real.score) for scores in permuted)
    return (reached + 1) / (len(permuted) + 1)
