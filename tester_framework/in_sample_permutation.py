from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from html import escape as html_escape
from pathlib import Path
from string import Template

import pandas as pd

from .cli import RunConfig
from .data import BAR_DURATIONS, resample_data
from .models import AssetConfig
from .permutation import permuted_bars
from .reports import table_assets
from .search import BestScore, BestScores, best_scores
from .settings import DEFAULT_MIN_TRADES, DEFAULT_SELECT_BY, TIMEFRAMES, load_assets
from .split import SELECT_BY


__all__ = [
    "COARSE_PERMUTATIONS", "InSampleBars", "PermutationJob", "permutation_jobs", "permutation_p_value", "permutation_scores",
    "shuffled_timeframe", "write_permutation_html",
]

TEMPLATE = Path(__file__).resolve().parent / "templates" / "in_sample_permutation.html"
COARSE_PERMUTATIONS = 100
REAL_BEST_SCORE = "Real best score"
SCORECARD_COLUMNS = (
    "Strategy", "Asset", "Variants tried", REAL_BEST_SCORE, "p-value", "N", "Scheme", "Seed", "In-sample period", "Shuffled TF",
)


@dataclass(frozen=True)
class InSampleBars:
    asset: str
    shuffled_timeframe: str
    low_timeframes: tuple[str, ...]
    path: str
    start: pd.Timestamp
    end: pd.Timestamp


@dataclass(frozen=True)
class PermutationJob:
    config: RunConfig
    in_sample: tuple[InSampleBars, ...]
    number: int | None


def shuffled_timeframe(low_timeframes: Iterable[str]) -> str:
    durations = [BAR_DURATIONS[low_timeframe] for low_timeframe in low_timeframes]
    dividing = [timeframe for timeframe in TIMEFRAMES if not any(duration % BAR_DURATIONS[timeframe] for duration in durations)]
    return max(dividing, key=BAR_DURATIONS.__getitem__)


def _low_timeframe_bars(shuffled: pd.DataFrame, item: InSampleBars, low_timeframe: str, asset_cfg: AssetConfig) -> pd.DataFrame:
    if low_timeframe == item.shuffled_timeframe:
        return shuffled
    return resample_data(shuffled, TIMEFRAMES[low_timeframe], asset_cfg)


def permutation_jobs(config: RunConfig, in_sample: tuple[InSampleBars, ...]) -> list[PermutationJob]:
    return [PermutationJob(config, in_sample, number) for number in (None, *range(1, config.permutations + 1))]


def permutation_scores(job: PermutationJob) -> BestScores:
    asset_configs = load_assets()
    bars: dict[str, dict[str, pd.DataFrame]] = {}
    for item in job.in_sample:
        asset_cfg = asset_configs[item.asset]
        shuffled = pd.read_pickle(item.path)
        if job.number is not None:
            shuffled = permuted_bars(
                shuffled, asset_cfg, start=0, end=len(shuffled), scheme=job.config.permutation_scheme,
                seed=job.config.permutation_seed, asset=item.asset, number=job.number,
            )
        bars[item.asset] = {
            low_timeframe: _low_timeframe_bars(shuffled, item, low_timeframe, asset_cfg) for low_timeframe in item.low_timeframes
        }
    return best_scores(job.config, bars)


def _reaches(permuted: BestScore | None, real_score: float) -> bool:
    return permuted is not None and (permuted.unscored_profit or permuted.score >= real_score)


def permutation_p_value(real: BestScore | None, permuted: list[BestScore | None]) -> float | None:
    if real is None or math.isnan(real.score):
        return None
    reached = sum(_reaches(scores, real.score) for scores in permuted)
    return (reached + 1) / (len(permuted) + 1)


def _no_p_value_reason(real: BestScore | None, config: RunConfig) -> str:
    if real is None:
        min_trades = DEFAULT_MIN_TRADES if config.min_trades is None else config.min_trades
        return f"no p-value: no variant has {min_trades} in-sample trades"
    return f"no p-value: the real best {_score_name(config)} is undefined"


def _score_name(config: RunConfig) -> str:
    return SELECT_BY[DEFAULT_SELECT_BY if config.select_by is None else config.select_by]


def _period(item: InSampleBars) -> str:
    return f"{item.start:%Y-%m-%d %H:%M} to {item.end:%Y-%m-%d %H:%M} UTC"


def _header(column: str, config: RunConfig) -> str:
    return f"Real best {_score_name(config)}" if column == REAL_BEST_SCORE else column


def _cell(value: object) -> str:
    return f"<td>{html_escape(str(value))}</td>"


def write_permutation_html(
    folder: Path,
    config: RunConfig,
    in_sample: tuple[InSampleBars, ...],
    variants_tried: dict[tuple[str, str], int],
    scores: list[BestScores],
) -> Path:
    real, *permuted = scores
    rows = []
    for item in in_sample:
        for strategy in config.strategies:
            key = strategy, item.asset
            p_value = permutation_p_value(real[key], [result[key] for result in permuted])
            values = (
                strategy, item.asset, variants_tried.get(key, 0),
                "" if p_value is None else f"{real[key].score:.4f}",
                _no_p_value_reason(real[key], config) if p_value is None else f"{p_value:.4f}",
                config.permutations, config.permutation_scheme, config.permutation_seed, _period(item), item.shuffled_timeframe,
            )
            rows.append("<tr>" + "".join(_cell(value) for value in values) + "</tr>")
    headers = "".join(f"<th>{html_escape(_header(column, config))}</th>" for column in SCORECARD_COLUMNS)
    html = Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        strategy=html_escape(", ".join(config.strategies)),
        table_styles=table_assets()["table_styles"],
        columns=headers,
        rows="\n".join(rows),
    )
    path = folder / "in_sample_permutation.html"
    path.write_text(html, encoding="utf-8")
    return path
