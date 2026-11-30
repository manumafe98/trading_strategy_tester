from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from statistics import stdev

import numpy as np
import pandas as pd

from .analytics import trade_stats
from .backtest import normalize_signals
from .bias_methods import FLAT, LONG, SHORT
from .bias_values import bias_at, bias_available
from .models import Side


BASELINE = "Baseline"


class BiasRelation(StrEnum):
    WITH = "With"
    WITH_OR_FLAT = "With + flat"
    AGAINST = "Against"
    FLAT = "Flat"


@dataclass(frozen=True)
class BiasTimeframeSignals:
    bias_timeframe: str
    unavailable: int
    baseline: pd.DataFrame
    rows: list[tuple[str, BiasRelation, pd.DataFrame]]


def _traded_signals(signals: pd.DataFrame, operation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(signals)
    if "time" not in frame.columns:
        frame = frame.reset_index().rename(columns={frame.index.name or "index": "time"})
    frame = frame.reset_index(drop=True)
    normalized = normalize_signals(frame).sort_index()
    if operation != "all":
        normalized = normalized[normalized["side"] == operation.removesuffix("_only")]
    return frame.loc[normalized.index], normalized


def _own_bar_starts(times: pd.Series, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index[np.maximum(index.searchsorted(pd.DatetimeIndex(times), side="right") - 1, 0)]


def _rows_for(signals: pd.DataFrame, side_signs: np.ndarray, bias: np.ndarray) -> list[tuple[BiasRelation, pd.DataFrame]]:
    agreement = side_signs * bias
    masks = {
        BiasRelation.WITH: agreement > 0,
        BiasRelation.WITH_OR_FLAT: agreement >= 0,
        BiasRelation.AGAINST: agreement < 0,
        BiasRelation.FLAT: agreement == FLAT,
    }
    return [(relation, signals[mask]) for relation, mask in masks.items()]


def split_signals(
    signals: pd.DataFrame, operation: str, index: pd.DatetimeIndex, bias: dict[str, pd.DataFrame]
) -> list[BiasTimeframeSignals]:
    traded, normalized = _traded_signals(signals, operation)
    starts = _own_bar_starts(normalized["time"], index)
    side_signs = normalized["side"].map({Side.LONG: LONG, Side.SHORT: SHORT}).to_numpy(dtype=float, na_value=np.nan)
    groups = []
    for bias_timeframe, values in bias.items():
        available = bias_available(values, starts)
        rows = [
            (method, relation, row_signals)
            for method in values.columns
            for relation, row_signals in _rows_for(traded, side_signs, bias_at(values, method, starts))
        ]
        groups.append(BiasTimeframeSignals(bias_timeframe, int((~available).sum()), traded[available], rows))
    return groups


def _standard_error(values: list[float]) -> float:
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan


def _when_traded(stats: dict, column: str) -> float:
    return stats[column] if stats["Trades"] else math.nan


def bias_row(
    group: BiasTimeframeSignals, method: str, relation: str, signals: pd.DataFrame, metrics: dict, trades: list[dict], with_costs: bool
) -> dict[str, object]:
    value_key = "net_realized_r" if with_costs else "realized_r"
    stats = trade_stats(trades, value_key=value_key)
    long, short = (trade_stats([trade for trade in trades if trade["side"] == side], value_key=value_key) for side in (Side.LONG, Side.SHORT))
    return {
        "Method": method,
        "Bias TF": group.bias_timeframe,
        "Row": str(relation),
        "Signals": len(signals),
        "Trades": stats["Trades"],
        "Discarded": metrics["Discarded"],
        "Win Rate": _when_traded(stats, "Win Rate"),
        "Expectancy R": _when_traded(stats, "Expectancy R"),
        "Std Error": _standard_error([float(trade[value_key]) for trade in trades]),
        "Return": metrics["Return"],
        "Return / DD": metrics["Return / DD"],
        "Long": long["Trades"],
        "Long Expectancy R": _when_traded(long, "Expectancy R"),
        "Short": short["Trades"],
        "Short Expectancy R": _when_traded(short, "Expectancy R"),
        "Unavailable": group.unavailable,
    }


def compare_with_baseline(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    baselines = {row["Bias TF"]: row for row in rows if row["Row"] == BASELINE}
    return [{**row, "Vs Baseline R": round(row["Expectancy R"] - baselines[row["Bias TF"]]["Expectancy R"], 4)} for row in rows]


__all__ = ["BASELINE", "BiasRelation", "BiasTimeframeSignals", "bias_row", "compare_with_baseline", "split_signals"]
