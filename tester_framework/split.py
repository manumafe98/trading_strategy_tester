from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .data import session_labels
from .models import AssetConfig
from .settings import OOS_FINANCIAL_COLUMNS
from .utils import net_value


__all__ = [
    "IN_SAMPLE",
    "OUT_OF_SAMPLE",
    "SELECT_BY",
    "WHOLE_PERIOD",
    "Split",
    "ends_before",
    "entered_in_sample",
    "oos_cutoff",
    "out_of_sample_quarters",
    "rank_variants",
    "ranking_tags",
    "selection_summary",
    "selection_tags",
    "split_tags",
    "trades_by_period",
    "validate_min_trades",
    "validate_selection_args",
    "validate_split_args",
    "walk_forward_efficiency",
]

IN_SAMPLE = "In-sample"
OUT_OF_SAMPLE = "Out-of-sample"
WHOLE_PERIOD = "Whole period"
SELECT_BY = {"return_dd": "Return / DD", "sharpe": "Sharpe Ratio", "return": "Return", "profit_factor": "Profit Factor"}


@dataclass(frozen=True)
class Split:
    asset: str
    low_timeframe: str
    cutoff: int
    bar_count: int
    in_sample: tuple[pd.Timestamp, pd.Timestamp]
    out_of_sample: tuple[pd.Timestamp, pd.Timestamp]

    @classmethod
    def from_index(cls, asset: str, low_timeframe: str, index: pd.DatetimeIndex, cutoff: int) -> Split:
        return cls(asset, low_timeframe, cutoff, len(index), (index[0], index[cutoff - 1]), (index[cutoff], index[-1]))


def validate_split_args(oos_start: str | None, oos_fraction: float | None) -> None:
    if oos_start is not None and oos_fraction is not None:
        raise ValueError("Use --oos_start or --oos_fraction, not both")
    if oos_start is not None:
        try:
            date.fromisoformat(oos_start)
        except (TypeError, ValueError):
            raise ValueError(f"--oos_start must be a YYYY-MM-DD date, got: {oos_start}") from None
    if oos_fraction is not None and not (
        isinstance(oos_fraction, (int, float)) and not isinstance(oos_fraction, bool) and 0 < oos_fraction < 1
    ):
        raise ValueError(f"--oos_fraction must be between 0 and 1 (exclusive), got: {oos_fraction}")


def oos_cutoff(
    index: pd.DatetimeIndex,
    asset_cfg: AssetConfig,
    *,
    oos_start: str | None = None,
    oos_fraction: float | None = None,
) -> int:
    if oos_start is None and oos_fraction is None:
        raise ValueError("A split needs --oos_start or --oos_fraction")
    validate_split_args(oos_start, oos_fraction)
    labels = session_labels(index, asset_cfg.session_timezone, asset_cfg.session_start)
    if oos_start is not None:
        cutoff = int(labels.searchsorted(pd.Timestamp(oos_start), side="left"))
    else:
        cutoff = math.ceil((1 - oos_fraction) * len(index))
        if 0 < cutoff < len(index) and labels[cutoff] == labels[cutoff - 1]:
            cutoff = int(labels.searchsorted(labels[cutoff], side="right"))
    if cutoff <= 0:
        raise ValueError("Split cutoff leaves the in-sample period with no bars")
    if cutoff >= len(index):
        raise ValueError("Split cutoff leaves the out-of-sample period with no bars")
    return cutoff


def entered_in_sample(trade: dict, cutoff: int) -> bool:
    return trade["entry_i"] < cutoff


def ends_before(market_sessions: pd.DatetimeIndex, last_day: pd.Timestamp) -> bool:
    last = market_sessions[-1]
    market_session_weekdays = set(market_sessions.dayofweek)
    return any(day.dayofweek in market_session_weekdays for day in pd.date_range(last + pd.Timedelta(days=1), last_day))


def _ends_before_quarter_end(market_sessions: pd.DatetimeIndex) -> bool:
    return ends_before(market_sessions, market_sessions[-1] + pd.offsets.QuarterEnd(0))


def out_of_sample_quarters(
    equity_curve: np.ndarray, trades: list[dict], labels: pd.DatetimeIndex, cutoff: int, realized_key: str
) -> list[dict[str, object]]:
    session_starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    starts = np.r_[cutoff, session_starts[session_starts > cutoff]]
    quarters = labels[starts].to_period("Q")
    starts, quarters = starts[np.r_[True, quarters[1:] != quarters[:-1]]], quarters.unique()
    ends = np.r_[starts[1:], len(labels)]
    rows = []
    for quarter, start, end in zip(quarters, starts, ends):
        results = [trade[realized_key] for trade in trades if start <= trade["entry_i"] < end]
        rows.append({
            "Quarter": f"{quarter.year} Q{quarter.quarter}",
            "Partial": False,
            "Return": float((equity_curve[end] / equity_curve[start] - 1) * 100),
            "Trades": len(results),
            "Expectancy R": float(np.mean(results)) if results else float("nan"),
        })
    rows[0]["Partial"] = labels[cutoff - 1].to_period("Q") == quarters[0]
    rows[-1]["Partial"] = rows[-1]["Partial"] or _ends_before_quarter_end(labels[session_starts])
    return rows


def trades_by_period(trades: list[dict], cutoff: int | None) -> dict[str, list[dict]]:
    if cutoff is None:
        return {WHOLE_PERIOD: trades}
    return {
        IN_SAMPLE: [trade for trade in trades if entered_in_sample(trade, cutoff)],
        OUT_OF_SAMPLE: [trade for trade in trades if not entered_in_sample(trade, cutoff)],
    }


def split_tags(split: Split) -> tuple[str, str]:
    def period(name: str, bounds: tuple[pd.Timestamp, pd.Timestamp]) -> str:
        start, end = (pd.Timestamp(value).strftime("%Y-%m-%d %H:%M") for value in bounds)
        return f"{split.asset} {split.low_timeframe} {name} {start} to {end} UTC"

    return period("in-sample", split.in_sample), period("out-of-sample", split.out_of_sample)


def _is_positive_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def validate_selection_args(select_by: str, select_top: int) -> None:
    if select_by not in SELECT_BY:
        raise ValueError(f"--select_by must be one of {', '.join(SELECT_BY)}, got: {select_by}")
    if not _is_positive_integer(select_top):
        raise ValueError("--select_top must be a positive integer")


def validate_min_trades(min_trades: int) -> None:
    if not _is_positive_integer(min_trades):
        raise ValueError("--min_trades must be a positive integer")


def walk_forward_efficiency(curve: np.ndarray, cutoff: int, bars_per_year: int) -> float:
    curve = np.asarray(curve, dtype="float64")
    bar_count = len(curve) - 1
    if not 0 < cutoff < bar_count:
        raise ValueError(f"WFE cutoff must be between 1 and {bar_count - 1}, got: {cutoff}")
    if not (curve[0] > 0 and curve[cutoff] > 0):
        return float("nan")

    def annualized(start: float, end: float, bars: int) -> float:
        return (end / start) ** (bars_per_year / bars) - 1

    in_sample = annualized(curve[0], curve[cutoff], cutoff)
    if not in_sample > 0:
        return float("nan")
    return annualized(curve[cutoff], curve[-1], len(curve) - 1 - cutoff) / in_sample * 100


def rank_variants(table: pd.DataFrame, select_by: str, select_top: int, min_trades: int) -> pd.DataFrame:
    validate_selection_args(select_by, select_top)
    validate_min_trades(min_trades)
    column = SELECT_BY[select_by]
    oos_column = next(oos for oos, source in OOS_FINANCIAL_COLUMNS.items() if source == column)
    table = table.copy()
    groups = ["Strategy", "Asset"]
    eligible = table["Trades"] >= min_trades

    def best_first(source: str) -> pd.Index:
        values = table["_scores"].map(lambda scores: float(scores[source]))
        return values.sort_values(ascending=False, na_position="last", kind="stable").index

    def rank(ordered: pd.Index) -> pd.Series:
        return table.loc[ordered].groupby(groups, sort=False).cumcount().add(1).reindex(table.index)

    eligible_first = eligible.loc[best_first(column)].sort_values(ascending=False, kind="stable").index
    table["IS Rank"] = rank(eligible_first)
    table["OOS Rank"] = rank(best_first(oos_column))
    table["Selected"] = eligible & (table["IS Rank"] <= select_top)
    group_order = table.groupby(groups, sort=False).ngroup()
    return table.assign(_group=group_order).sort_values(["_group", "IS Rank"], kind="stable").drop(columns="_group")


def ranking_tags(select_by: str, select_top: int, min_trades: int) -> list[str]:
    return [
        f"ranked by in-sample {SELECT_BY[select_by]}",
        f"top {select_top} selected per strategy and asset",
        f"trade floor {min_trades} in-sample trades",
    ]


def selection_summary(table: pd.DataFrame) -> list[dict]:
    returns = table["OOS Return"].map(lambda value: float(net_value(value))).where(table["OOS Trades"] > 0, 0.0)
    return [
        {
            "Strategy": strategy,
            "Asset": asset,
            "Tried": len(group),
            "OOS profitable": int((group > 0).sum()),
            "Equal-weight OOS": float(group.mean()),
        }
        for (strategy, asset), group in returns.groupby([table["Strategy"], table["Asset"]], sort=False)
    ]


def selection_tags(table: pd.DataFrame) -> list[str]:
    return [
        f"{group['Strategy']} {group['Asset']}: Tried {group['Tried']}, "
        f"OOS profitable {group['OOS profitable']}/{group['Tried']} ({group['OOS profitable'] / group['Tried'] * 100:.1f}%), "
        f"Equal-weight OOS {group['Equal-weight OOS']:+.2f}%"
        for group in selection_summary(table)
    ]
