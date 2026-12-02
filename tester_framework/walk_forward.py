from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cli import RunConfig
from .data import session_labels
from .models import AssetConfig
from .split import ends_before


__all__ = [
    "MarketSessionCurve", "WalkForwardCurve", "WalkForwardWindow", "WindowBars", "WindowSlice", "chosen_variants",
    "market_session_curve", "walk_forward_curve", "walk_forward_months", "walk_forward_windows", "window_bars",
]

MALFORMED = "--walk_forward must be TRAIN,STEP: two positive whole numbers of months"


@dataclass(frozen=True)
class WalkForwardWindow:
    training_start: pd.Timestamp
    training_last: pd.Timestamp
    start: pd.Timestamp
    last: pd.Timestamp
    end: pd.Timestamp | None
    partial: bool


@dataclass(frozen=True)
class WindowBars:
    training_start: int
    start: int
    end: int


@dataclass(frozen=True, eq=False)
class MarketSessionCurve:
    start: np.ndarray
    end: np.ndarray
    high: np.ndarray
    low: np.ndarray
    drawdown: np.ndarray


@dataclass(frozen=True)
class WindowSlice:
    training_scores: dict[str, float]
    training_trades: int
    traded_return: float
    traded_max_dd: float
    traded_trades: int
    traded_curve: MarketSessionCurve
    traded_won: float
    traded_lost: float
    open_at_start: bool
    open_at_end: bool
    market_sessions_per_year: int


@dataclass(frozen=True, eq=False)
class WalkForwardCurve:
    choices: list[int | None]
    market_session_closes: np.ndarray
    scores: dict[str, float]
    trades: int
    open_at_boundaries: int


def walk_forward_months(config: RunConfig) -> tuple[int, int] | None:
    if config.walk_forward is None:
        return None
    if config.oos_start is None and config.oos_fraction is None:
        raise ValueError("--walk_forward needs --oos_start or --oos_fraction")
    parts = str(config.walk_forward).split(",")
    if len(parts) != 2 or not all(part.strip().isdigit() and int(part) > 0 for part in parts):
        raise ValueError(MALFORMED)
    training, step = (int(part) for part in parts)
    return training, step


def _first_on_or_after(market_sessions: pd.DatetimeIndex, day: pd.Timestamp) -> int:
    return int(market_sessions.searchsorted(day, side="left"))


def walk_forward_windows(
    index: pd.DatetimeIndex, asset_cfg: AssetConfig, cutoff: int, months: tuple[int, int]
) -> tuple[WalkForwardWindow, ...]:
    training, step = months
    if training < 1 or step < 1:
        raise ValueError(MALFORMED)
    labels = session_labels(index, asset_cfg.session_timezone, asset_cfg.session_start)
    market_sessions = labels.unique()
    first = labels[cutoff]
    if first - pd.DateOffset(months=training) < market_sessions[0]:
        raise ValueError(f"--walk_forward training length of {training} months is longer than the in-sample period")
    starts: list[int] = []
    number = 0
    while (position := _first_on_or_after(market_sessions, first + pd.DateOffset(months=number * step))) < len(market_sessions):
        if not starts or starts[-1] != position:
            starts.append(position)
        number += 1
    last_nominal_end = first + pd.DateOffset(months=number * step)
    windows = []
    for position, end in zip(starts, [*starts[1:], len(market_sessions)]):
        start = market_sessions[position]
        training_start = _first_on_or_after(market_sessions, start - pd.DateOffset(months=training))
        windows.append(WalkForwardWindow(
            training_start=market_sessions[training_start],
            training_last=market_sessions[position - 1],
            start=start,
            last=market_sessions[end - 1],
            end=market_sessions[end] if end < len(market_sessions) else None,
            partial=end == len(market_sessions) and ends_before(market_sessions, last_nominal_end - pd.Timedelta(days=1)),
        ))
    return tuple(windows)


def window_bars(index: pd.DatetimeIndex, asset_cfg: AssetConfig, windows: Sequence[WalkForwardWindow]) -> tuple[WindowBars, ...]:
    labels = session_labels(index, asset_cfg.session_timezone, asset_cfg.session_start)

    def bar(day: pd.Timestamp | None) -> int:
        return len(labels) if day is None else int(labels.searchsorted(day, side="left"))

    return tuple(WindowBars(bar(window.training_start), bar(window.start), bar(window.end)) for window in windows)


def _ranks_above(score: float, best: float) -> bool:
    return not math.isnan(score) and (math.isnan(best) or score > best)


def chosen_variants(slices: Sequence[Sequence[WindowSlice]], score: str, min_trades: int) -> list[int | None]:
    window_count = len(slices[0]) if slices else 0
    chosen: list[int | None] = []
    for window in range(window_count):
        best: int | None = None
        for position, variant in enumerate(slices):
            item = variant[window]
            if item.training_trades < min_trades:
                continue
            if best is None or _ranks_above(item.training_scores[score], slices[best][window].training_scores[score]):
                best = position
        chosen.append(best)
    return chosen


def market_session_curve(curve: np.ndarray, market_session_closes: np.ndarray, start: int, end: int) -> MarketSessionCurve:
    bounds = np.r_[start, market_session_closes[(market_session_closes > start) & (market_session_closes <= end)]]
    rows = []
    for first, last in zip(bounds[:-1], bounds[1:]):
        points = curve[first : last + 1]
        rows.append((points[0], points[-1], points.max(), points.min(), float((1 - points / np.maximum.accumulate(points)).max())))
    return MarketSessionCurve(*np.array(rows, dtype=float).reshape(-1, 5).T)


def _daily_sharpe(closes: np.ndarray, market_sessions_per_year: int) -> float:
    if len(closes) <= 2:
        return float("nan")
    returns = closes[1:] / closes[:-1] - 1
    std = float(returns.std(ddof=1))
    return math.sqrt(market_sessions_per_year) * float(returns.mean() / std) if math.isfinite(std) and std > 0 else float("nan")


def walk_forward_curve(slices: Sequence[Sequence[WindowSlice]], score: str, min_trades: int) -> WalkForwardCurve:
    choices = chosen_variants(slices, score, min_trades)
    equity = peak = lowest = 1.0
    max_dd = won = lost = 0.0
    closes = [equity]
    trades = open_at_boundaries = 0
    outgoing: tuple[int | None, bool] = (None, False)
    for number, choice in enumerate(choices):
        if choice is None:
            closes += [equity] * len(slices[0][number].traded_curve.end)
            open_at_boundaries += outgoing[1]
            outgoing = (None, False)
            continue
        item = slices[choice][number]
        open_at_boundaries += outgoing[1] + item.open_at_start - (outgoing == (choice, True) and item.open_at_start)
        outgoing = (choice, item.open_at_end)
        session = item.traded_curve
        if len(session.end):
            scale = equity / session.start[0]
            peaks = np.maximum.accumulate(np.r_[peak, session.high * scale])
            max_dd = max(max_dd, float(session.drawdown.max()), float((1 - session.low * scale / peaks[:-1]).max()))
            peak, lowest = float(peaks[-1]), min(lowest, float(session.low.min() * scale))
            closes += list(session.end * scale)
            equity = closes[-1]
        won, lost, trades = won + item.traded_won, lost + item.traded_lost, trades + item.traded_trades
    total_return = (equity - 1) * 100
    max_dd *= 100
    market_session_closes = np.array(closes)
    return WalkForwardCurve(
        choices=choices,
        market_session_closes=market_session_closes,
        scores={
            "Return": total_return,
            "Max DD": max_dd,
            "Sharpe Ratio": _daily_sharpe(market_session_closes, slices[0][0].market_sessions_per_year) if lowest > 0 else float("nan"),
            "Return / DD": total_return / max_dd if max_dd else float("nan"),
            "Profit Factor": won / lost if lost else float("nan"),
        },
        trades=trades,
        open_at_boundaries=open_at_boundaries,
    )
