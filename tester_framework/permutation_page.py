from __future__ import annotations

import math
from html import escape as html_escape
from pathlib import Path
from string import Template
from typing import Iterable

import numpy as np

from .cli import RunConfig
from .reports import table_assets
from .search import BestScore, selection_metric, trade_floor
from .split import SELECT_BY
from .types import OutOfSampleScore


__all__ = [
    "drawn_score", "histogram_html", "no_p_value_reason", "period_text", "score_name", "scorecard_headers", "scorecard_row",
    "write_permutation_page",
]

HISTOGRAM_STYLES = Path(__file__).resolve().parent / "templates" / "permutation_histogram.css"
HISTOGRAM_BINS = 20
HISTOGRAM_WIDTH = 640
HISTOGRAM_HEIGHT = 160
HISTOGRAM_BASELINE = 140


def score_name(config: RunConfig) -> str:
    return SELECT_BY[selection_metric(config)]


def no_p_value_reason(real: BestScore | OutOfSampleScore | None, config: RunConfig, real_score_name: str) -> str:
    if real is None:
        return f"no p-value: no variant has {trade_floor(config)} in-sample trades"
    return f"no p-value: the real {real_score_name} is undefined"


def drawn_score(result: BestScore | None) -> float | None:
    return None if result is None else result.score


def period_text(start: object, end: object) -> str:
    return f"{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC"


def scorecard_headers(columns: Iterable[str], real_column: str, real_header: str) -> str:
    return "".join(f"<th>{html_escape(real_header if column == real_column else column)}</th>" for column in columns)


def scorecard_row(values: Iterable[object]) -> str:
    return "<tr>" + "".join(f"<td>{html_escape(str(value))}</td>" for value in values) + "</tr>"


def _histogram_range(scores: np.ndarray, real_score: float | None) -> tuple[float, float]:
    values = scores if real_score is None else np.append(scores, real_score)
    low, high = (float(values.min()), float(values.max())) if len(values) else (0.0, 0.0)
    return (low - 0.5, high + 0.5) if low == high else (low, high)


def _horizontal_position(value: float, low: float, high: float) -> float:
    return (value - low) / (high - low) * HISTOGRAM_WIDTH


def _histogram_svg(scores: np.ndarray, real_score: float | None, real_name: str) -> str:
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
        x = _horizontal_position(real_score, low, high)
        parts.append(
            f'<line class="real" x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{HISTOGRAM_BASELINE}">'
            f"<title>Real {html_escape(real_name)} {real_score:.4f}</title></line>"
        )
    parts.append(f'<line class="axis" x1="0" y1="{HISTOGRAM_BASELINE}" x2="{HISTOGRAM_WIDTH}" y2="{HISTOGRAM_BASELINE}"></line>')
    parts.append(f'<text x="0" y="{HISTOGRAM_HEIGHT - 4}">{low:.4f}</text>')
    parts.append(f'<text x="{HISTOGRAM_WIDTH}" y="{HISTOGRAM_HEIGHT - 4}" text-anchor="end">{high:.4f}</text>')
    return (
        f'<svg viewBox="0 0 {HISTOGRAM_WIDTH} {HISTOGRAM_HEIGHT}" role="img">' + "".join(parts) + "</svg>"
    )


def histogram_html(strategy: str, asset: str, real_score: float | None, permuted: list[float | None], real_name: str) -> str:
    scores = np.array([score for score in permuted if score is not None and not math.isnan(score)])
    shown_real = None if real_score is None or math.isnan(real_score) else real_score
    label = html_escape(f"{strategy} {asset}")
    unscored = len(permuted) - len(scores)
    caption = f"{label}: {len(scores)} of {len(permuted)} permutations drawn, {unscored} without a score"
    if shown_real is not None:
        caption += f"; the line marks the real {html_escape(real_name)}"
    return (
        f'<figure class="histogram" aria-label="{label}">{_histogram_svg(scores, shown_real, real_name)}'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def write_permutation_page(path: Path, template: Path, config: RunConfig, **sections: str) -> Path:
    html = Template(template.read_text(encoding="utf-8")).substitute(
        strategy=html_escape(", ".join(config.strategies)),
        table_styles=table_assets()["table_styles"],
        histogram_styles=HISTOGRAM_STYLES.read_text(encoding="utf-8").rstrip("\n"),
        **sections,
    )
    path.write_text(html, encoding="utf-8")
    return path
