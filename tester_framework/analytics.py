from __future__ import annotations

import math
import pickle
from statistics import mean, median
import zlib

import numpy as np
import pandas as pd

from .models import ExitReason, Side


BREAKEVEN_TOLERANCE = 1e-9
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def encode_analytics(value: dict) -> bytes:
    return zlib.compress(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL), level=1)


def decode_analytics(value: dict | bytes) -> dict:
    return pickle.loads(zlib.decompress(value)) if isinstance(value, bytes) else value


def classify_outcome(realized_r: float) -> str:
    if realized_r > BREAKEVEN_TOLERANCE:
        return "win"
    if realized_r < -BREAKEVEN_TOLERANCE:
        return "loss"
    return "breakeven"


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if seconds or not parts:
        parts.append(f"{seconds}s")
    return " ".join(parts[:2])


def trade_stats(trades: list[dict], label: str = "All", value_key: str = "realized_r") -> dict:
    values = [float(trade[value_key]) for trade in trades]
    outcomes = [classify_outcome(value) for value in values]
    durations = [pd.Timedelta(trade["holding_duration"]).total_seconds() for trade in trades]
    wins = [value for value, outcome in zip(values, outcomes) if outcome == "win"]
    losses = [value for value, outcome in zip(values, outcomes) if outcome == "loss"]
    losing_streak = max_losing_streak = 0
    for outcome in outcomes:
        losing_streak = losing_streak + 1 if outcome == "loss" else 0
        max_losing_streak = max(max_losing_streak, losing_streak)
    count = len(trades)
    return {
        "Group": label,
        "Trades": count,
        "Wins": outcomes.count("win"),
        "BE": outcomes.count("breakeven"),
        "Losses": outcomes.count("loss"),
        "Win Rate": round(outcomes.count("win") / count * 100, 2) if count else 0.0,
        "Avg Win R": round(mean(wins), 4) if wins else 0.0,
        "Avg Loss R": round(mean(losses), 4) if losses else 0.0,
        "Expectancy R": round(mean(values), 4) if values else 0.0,
        "Max Losing Streak": max_losing_streak,
        "Avg Duration": format_duration(mean(durations)) if durations else "0s",
        "Median Duration": format_duration(median(durations)) if durations else "0s",
    }


def break_even_cost_multiplier(trades: list[dict], scales_spread: bool) -> float:
    if not trades:
        return math.nan
    scaled_costs = ("spread", "slippage") if scales_spread else ("slippage",)
    mean_scaled_r = mean(
        sum(trade[cost] for cost in scaled_costs) / (trade["initial_risk"] * trade["qty"] * trade["point_value"]) for trade in trades
    )
    if mean_scaled_r == 0:
        return math.nan
    return 1 + mean(trade["net_realized_r"] for trade in trades) / mean_scaled_r


def estimated_ask_trades(trades: list[dict], ask_estimated: np.ndarray) -> int:
    return sum(
        any(ask_estimated[bar] for bar in (trade["entry_i"], *(fill["exit_i"] for fill in trade["exits"]))) for trade in trades
    )


def period_stats(trades: list[dict], period: str, value_key: str = "realized_r") -> list[dict]:
    labels = WEEKDAYS if period == "weekday" else MONTHS if period == "month" else ()
    if period not in {"weekday", "month", "year"}:
        raise ValueError(f"Unknown calendar period: {period}")
    grouped: dict[str, list[dict]] = {}
    for trade in trades:
        timestamp = pd.Timestamp(trade["entry_time"])
        timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
        key = labels[timestamp.weekday()] if period == "weekday" else labels[timestamp.month - 1] if period == "month" else str(timestamp.year)
        grouped.setdefault(key, []).append(trade)
    rows = []
    for key in sorted(grouped) if period == "year" else labels:
        if key not in grouped:
            continue
        stats = trade_stats(grouped[key], value_key=value_key)
        rows.append({"Period": key, **{name: stats[name] for name in ("Trades", "Wins", "BE", "Losses", "Win Rate")}})
    return rows


def analyze_trades(trades: list[dict], exit_mode: str, value_key: str = "realized_r") -> dict:
    sides = [("All", trades), *((side.title(), [trade for trade in trades if trade["side"] == side]) for side in (Side.LONG, Side.SHORT))]
    managed_trades = trades if exit_mode in {"trailing", "partial"} else []

    def average(key: str) -> float:
        return round(mean(float(trade[key]) for trade in managed_trades), 4) if managed_trades else 0.0

    return {
        "outcomes": [
            {**trade_stats(items, label, value_key), "Gross Expectancy R": trade_stats(items)["Expectancy R"]} for label, items in sides
        ],
        "weekday": period_stats(trades, "weekday", value_key),
        "month": period_stats(trades, "month", value_key),
        "year": period_stats(trades, "year", value_key),
        "Gap Exits": sum(fill["gap_exit"] for trade in trades for fill in trade["exits"]),
        "managed": {
            **{
                f"{reason.title()} Completions": sum(trade["exit_reason"] == reason for trade in managed_trades)
                for reason in ExitReason
            },
            "Avg Realized R": average(value_key),
            "Avg MFE R": average("mfe_r"),
            "Avg Giveback R": average("giveback_r"),
        },
    }


def daily_sharpe(closes: np.ndarray, market_sessions_per_year: int) -> float:
    if len(closes) <= 2:
        return float("nan")
    returns = closes[1:] / closes[:-1] - 1
    std = float(returns.std(ddof=1))
    return math.sqrt(market_sessions_per_year) * float(returns.mean() / std) if math.isfinite(std) and std > 0 else float("nan")


def profit_factor(won: float, lost: float) -> float:
    return won / lost if lost else float("nan")


def return_over_drawdown(total_return: float, max_dd: float) -> float:
    return total_return / max_dd if max_dd else float("nan")


def strategy_metrics(strategy, data, signals, trades, asset: str, timeframe: str, params: dict) -> dict:
    hook = getattr(strategy, "calculate_metrics", None)
    if not callable(hook):
        return {}
    metrics = hook(data, signals, trades, asset, timeframe, params)
    if not isinstance(metrics, dict):
        raise ValueError("calculate_metrics must return a flat dict of scalar values")
    if any(not isinstance(name, str) or not name or not pd.api.types.is_scalar(value) for name, value in metrics.items()):
        raise ValueError("calculate_metrics must return a flat dict of scalar values with non-empty string names")
    return metrics


__all__ = [
    "analyze_trades", "break_even_cost_multiplier", "classify_outcome", "daily_sharpe", "estimated_ask_trades", "format_duration",
    "period_stats", "profit_factor", "return_over_drawdown", "strategy_metrics", "trade_stats",
]
