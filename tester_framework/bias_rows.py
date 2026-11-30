from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from statistics import mean, stdev

import numpy as np
import pandas as pd

from .analytics import trade_stats
from .backtest import entries_in_calendar, normalize_signals, signal_entry_bars
from .bias_methods import FLAT, LONG, SHORT
from .bias_values import bias_at, bias_available
from .models import Side
from .split import entered_in_sample


BASELINE = "Baseline"


class BiasRelation(StrEnum):
    WITH = "With"
    WITH_OR_FLAT = "With + flat"
    AGAINST = "Against"
    FLAT = "Flat"


@dataclass(frozen=True)
class RowSignals:
    method: str
    name: str
    traded: pd.DataFrame
    kept: np.ndarray
    signal_count: int

    @property
    def signals(self) -> pd.DataFrame:
        return self.traded[self.kept]


@dataclass(frozen=True)
class BiasTimeframeSignals:
    bias_timeframe: str
    unavailable: int
    baseline: RowSignals
    rows: list[RowSignals]


def _traded_signals(signals: pd.DataFrame, operation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(signals)
    if frame.empty:
        frame = pd.DataFrame()
    if "time" not in frame.columns:
        frame = frame.reset_index().rename(columns={frame.index.name or "index": "time"})
    frame = frame.reset_index(drop=True)
    normalized = normalize_signals(frame).sort_index()
    if operation != "all":
        normalized = normalized[normalized["side"] == operation.removesuffix("_only")]
    return frame.loc[normalized.index], normalized


def _own_bar_starts(times: pd.Series, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index[np.maximum(index.searchsorted(pd.DatetimeIndex(times), side="right") - 1, 0)]


def _relation_masks(side_signs: np.ndarray, bias: np.ndarray) -> dict[BiasRelation, np.ndarray]:
    agreement = side_signs * bias
    return {
        BiasRelation.WITH: agreement > 0,
        BiasRelation.WITH_OR_FLAT: agreement >= 0,
        BiasRelation.AGAINST: agreement < 0,
        BiasRelation.FLAT: agreement == FLAT,
    }


def split_signals(
    signals: pd.DataFrame,
    operation: str,
    index: pd.DatetimeIndex,
    bias: dict[str, pd.DataFrame],
    days: tuple[int, ...] = (),
    months: tuple[int, ...] = (),
    oos_cutoff: int | None = None,
) -> list[BiasTimeframeSignals]:
    traded, normalized = _traded_signals(signals, operation)
    starts = _own_bar_starts(normalized["time"], index)
    side_signs = normalized["side"].map({Side.LONG: LONG, Side.SHORT: SHORT}).to_numpy(dtype=float, na_value=np.nan)
    entry_bars = signal_entry_bars(normalized, index)
    countable = entries_in_calendar(entry_bars, index, days, months)
    if oos_cutoff is not None:
        countable &= entry_bars < oos_cutoff

    def row_signals(method: str, name: str, kept: np.ndarray) -> RowSignals:
        return RowSignals(method, name, traded, kept, int((kept & countable).sum()))

    groups = []
    for bias_timeframe, values in bias.items():
        available = bias_available(values, starts)
        rows = [
            row_signals(method, str(relation), mask)
            for method in values.columns
            for relation, mask in _relation_masks(side_signs, bias_at(values, method, starts)).items()
        ]
        groups.append(
            BiasTimeframeSignals(bias_timeframe, int((~available & countable).sum()), row_signals("", BASELINE, available), rows)
        )
    return groups


def _standard_error(values: list[float]) -> float:
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan


def _expectancy(values: list[float]) -> float:
    return mean(values) if values else math.nan


def _value_key(with_costs: bool) -> str:
    return "net_realized_r" if with_costs else "realized_r"


def _when_traded(stats: dict, column: str) -> float:
    return stats[column] if stats["Trades"] else math.nan


def row_statistics(metrics: dict, trades: list[dict], with_costs: bool, oos_cutoff: int | None = None) -> dict[str, object]:
    value_key = _value_key(with_costs)
    if oos_cutoff is not None:
        trades = [trade for trade in trades if entered_in_sample(trade, oos_cutoff)]
    values = [float(trade[value_key]) for trade in trades]
    stats = trade_stats(trades, value_key=value_key)
    long, short = (trade_stats([trade for trade in trades if trade["side"] == side], value_key=value_key) for side in (Side.LONG, Side.SHORT))
    return {
        "Trades": stats["Trades"],
        "Win Rate": _when_traded(stats, "Win Rate"),
        "Expectancy R": _when_traded(stats, "Expectancy R"),
        "Std Error": _standard_error(values),
        "Return": metrics["Return"],
        "Return / DD": metrics["Return / DD"],
        "Long": long["Trades"],
        "Long Expectancy R": _when_traded(long, "Expectancy R"),
        "Short": short["Trades"],
        "Short Expectancy R": _when_traded(short, "Expectancy R"),
        "_expectancy": _expectancy(values),
    }


def bias_row(group: BiasTimeframeSignals, row: RowSignals, statistics: dict[str, object]) -> dict[str, object]:
    return {
        "Method": row.method,
        "Bias TF": group.bias_timeframe,
        "Row": row.name,
        "Signals": row.signal_count,
        **statistics,
        "Unavailable": group.unavailable,
    }


def out_of_sample_values(metrics: dict, trades: list[dict], with_costs: bool, oos_cutoff: int) -> dict[str, object]:
    value_key = _value_key(with_costs)
    expectancy = _expectancy([float(trade[value_key]) for trade in trades if not entered_in_sample(trade, oos_cutoff)])
    return {
        "OOS Trades": metrics["OOS Trades"],
        "OOS Expectancy R": round(expectancy, 4),
        "OOS Return": metrics["OOS Return"],
        "OOS Return / DD": metrics["OOS Return / DD"],
        "_oos_expectancy": expectancy,
    }


def baselines_by_bias_timeframe(rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {row["Bias TF"]: row for row in rows if row["Row"] == BASELINE}


def gain(row: dict[str, object], baselines: dict[str, dict[str, object]]) -> float:
    return row["_expectancy"] - baselines[row["Bias TF"]]["_expectancy"]


def compare_with_baseline(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    baselines = baselines_by_bias_timeframe(rows)
    return [{**row, "Vs Baseline R": round(gain(row, baselines), 4)} for row in rows]


__all__ = [
    "BASELINE", "BiasRelation", "BiasTimeframeSignals", "RowSignals", "baselines_by_bias_timeframe", "bias_row", "compare_with_baseline",
    "gain", "out_of_sample_values", "row_statistics", "split_signals",
]
