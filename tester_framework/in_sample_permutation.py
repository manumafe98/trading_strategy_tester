from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from html import escape as html_escape
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd

from .cli import RunConfig
from .data import BAR_DURATIONS, resample_data
from .models import AssetConfig
from .permutation import permuted_bars
from .reports import table_assets
from .search import BestScore, BestScores, best_scores
from .settings import DEFAULT_MIN_TRADES, DEFAULT_SELECT_BY, TIMEFRAMES, load_assets
from .split import SELECT_BY
from .strategy_params import format_param_value
from .variant_text import FIELD_COLUMNS, TIMEFRAME_ORDER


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
HISTOGRAM_BINS = 20
HISTOGRAM_WIDTH = 640
HISTOGRAM_HEIGHT = 160
HISTOGRAM_BASELINE = 140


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


def _histogram_range(scores: np.ndarray, real_score: float | None) -> tuple[float, float]:
    values = scores if real_score is None else np.append(scores, real_score)
    low, high = (float(values.min()), float(values.max())) if len(values) else (0.0, 0.0)
    return (low - 0.5, high + 0.5) if low == high else (low, high)


def _x(value: float, low: float, high: float) -> float:
    return (value - low) / (high - low) * HISTOGRAM_WIDTH


def _histogram_svg(scores: np.ndarray, real_score: float | None, score_name: str) -> str:
    low, high = _histogram_range(scores, real_score)
    counts, edges = np.histogram(scores, bins=HISTOGRAM_BINS, range=(low, high))
    tallest = max(int(counts.max()), 1)
    bar_width = HISTOGRAM_WIDTH / HISTOGRAM_BINS
    parts = []
    for index, count in enumerate(counts):
        height = count / tallest * (HISTOGRAM_BASELINE - 10)
        noun = "permutation" if count == 1 else "permutations"
        parts.append(
            f'<rect class="bar" x="{index * bar_width + 1:.1f}" y="{HISTOGRAM_BASELINE - height:.1f}" width="{bar_width - 2:.1f}" '
            f'height="{height:.1f}"><title>{count} {noun} from {edges[index]:.4f} to {edges[index + 1]:.4f}</title></rect>'
        )
    if real_score is not None:
        x = _x(real_score, low, high)
        parts.append(
            f'<line class="real" x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{HISTOGRAM_BASELINE}">'
            f"<title>Real best {html_escape(score_name)} {real_score:.4f}</title></line>"
        )
    parts.append(f'<line class="axis" x1="0" y1="{HISTOGRAM_BASELINE}" x2="{HISTOGRAM_WIDTH}" y2="{HISTOGRAM_BASELINE}"></line>')
    parts.append(f'<text x="0" y="{HISTOGRAM_HEIGHT - 4}">{low:.4f}</text>')
    parts.append(f'<text x="{HISTOGRAM_WIDTH}" y="{HISTOGRAM_HEIGHT - 4}" text-anchor="end">{high:.4f}</text>')
    return (
        f'<svg viewBox="0 0 {HISTOGRAM_WIDTH} {HISTOGRAM_HEIGHT}" role="img">' + "".join(parts) + "</svg>"
    )


def _histogram_html(strategy: str, asset: str, real: BestScore | None, permuted: list[BestScore | None], score_name: str) -> str:
    scores = np.array([item.score for item in permuted if item is not None and not math.isnan(item.score)])
    real_score = None if real is None or math.isnan(real.score) else real.score
    label = html_escape(f"{strategy} {asset}")
    unscored = len(permuted) - len(scores)
    caption = f"{label}: {len(scores)} of {len(permuted)} permutations drawn, {unscored} without a score"
    if real_score is not None:
        caption += f"; the line marks the real best {html_escape(score_name)}"
    return (
        f'<figure class="histogram" aria-label="{label}">{_histogram_svg(scores, real_score, score_name)}'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def _value_order(value: str) -> tuple[int, float, str]:
    try:
        number = float(value)
    except ValueError:
        number = math.inf
    return TIMEFRAME_ORDER.get(value, -1), number, value


def _covered_values(table: pd.DataFrame) -> list[tuple[str, list[str]]]:
    values: dict[str, set[str]] = {}
    for column in FIELD_COLUMNS:
        if column in table:
            values[column] = {str(value) for value in table[column].dropna() if str(value)}
    for params in table.get("_strategy_params", pd.Series(dtype=object)):
        for name, value in (params or {}).items():
            values.setdefault(name, set()).add(format_param_value(value))
    covered = [(name, sorted(items, key=_value_order)) for name, items in values.items() if items]
    return [(name, [f"{item}R" for item in items] if name == "RR" else items) for name, items in covered]


def _variants_covered_html(strategy: str, asset: str, table: pd.DataFrame) -> str:
    parts = " | ".join(f"{name} {', '.join(items)}" for name, items in _covered_values(table)) or "no variant ran"
    return f"<li>{html_escape(f'{strategy} {asset}: {parts}')}</li>"


def _notes_html(config: RunConfig) -> str:
    notes = ["Earlier searches are not included: a p-value covers only the variants of this run."]
    if config.bias:
        notes.append("The selected bias is not covered: permutations score every variant without a bias.")
    return "\n".join(f"<li>{html_escape(note)}</li>" for note in notes)


def write_permutation_html(
    folder: Path,
    config: RunConfig,
    in_sample: tuple[InSampleBars, ...],
    table: pd.DataFrame,
    scores: list[BestScores],
) -> Path:
    real, *permuted = scores
    rows = []
    histograms = []
    variants_covered = []
    for item in in_sample:
        for strategy in config.strategies:
            key = strategy, item.asset
            variants = table[(table["Strategy"] == strategy) & (table["Asset"] == item.asset)] if not table.empty else table
            p_value = permutation_p_value(real[key], [result[key] for result in permuted])
            values = (
                strategy, item.asset, len(variants),
                "" if p_value is None else f"{real[key].score:.4f}",
                _no_p_value_reason(real[key], config) if p_value is None else f"{p_value:.4f}",
                config.permutations, config.permutation_scheme, config.permutation_seed, _period(item), item.shuffled_timeframe,
            )
            rows.append("<tr>" + "".join(_cell(value) for value in values) + "</tr>")
            variants_covered.append(_variants_covered_html(strategy, item.asset, variants))
            histograms.append(_histogram_html(strategy, item.asset, real[key], [result[key] for result in permuted], _score_name(config)))
    headers = "".join(f"<th>{html_escape(_header(column, config))}</th>" for column in SCORECARD_COLUMNS)
    html = Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        strategy=html_escape(", ".join(config.strategies)),
        table_styles=table_assets()["table_styles"],
        columns=headers,
        rows="\n".join(rows),
        histograms="\n".join(histograms),
        variants_covered="\n".join(variants_covered),
        notes=_notes_html(config),
    )
    path = folder / "in_sample_permutation.html"
    path.write_text(html, encoding="utf-8")
    return path
