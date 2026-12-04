from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from .analytics import break_even_cost_multiplier, encode_analytics, estimated_ask_trades, strategy_metrics
from .backtest import add_trade_counts, run_backtest
from .bias_rows import BiasTimeframeSignals, RowSignals, bias_row, out_of_sample_values, row_statistics, split_signals
from .bias_selection import select_bias
from .data import ASK_COLUMNS, ASK_ESTIMATED
from .models import StopDistanceLimits
from .reports import write_trade_html
from .sessions import filter_signals, session_label
from .settings import BREAK_EVEN_COLUMN, ESTIMATED_ASK_COLUMN, FINANCIAL_COLUMNS, OOS_FINANCIAL_COLUMNS
from .split import entered_in_sample
from .strategy_loader import load_strategy
from .types import OutOfSampleScore, VariantBatchTask
from .utils import variant_parts
from .walk_forward import WindowSlice

CHARTS_PER_PLOTLY_GC = 100
ENGINE_ONLY_COLUMNS = [*ASK_COLUMNS, ASK_ESTIMATED]


def strategy_columns(columns) -> list[str]:
    return [column for column in columns if column not in ENGINE_ONLY_COLUMNS]


def _engine_columns(data: pd.DataFrame) -> pd.DataFrame:
    if "contract" in data:
        data = data.assign(contract=pd.factorize(data["contract"])[0])
    columns = strategy_columns(data.columns) + [column for column in data.columns if column in ENGINE_ONLY_COLUMNS]
    if columns != list(data.columns):
        data = data[columns]
    return data


def engine_frame(data: pd.DataFrame) -> pd.DataFrame:
    data = _engine_columns(data)
    index = pd.DatetimeIndex(data.index.to_numpy(dtype="datetime64[ns]"), name="time")
    return pd.DataFrame(data.to_numpy(dtype="float64"), index=index, columns=data.columns)


def cache_data(data: pd.DataFrame, cache_dir: str, cache_id: int) -> tuple[str, str, tuple[str, ...]]:
    data = _engine_columns(data)
    values_path = Path(cache_dir) / f"{cache_id}_values.npy"
    index_path = Path(cache_dir) / f"{cache_id}_index.npy"
    values = np.lib.format.open_memmap(values_path, mode="w+", dtype="float64", shape=data.shape)
    values[:] = data.to_numpy(dtype="float64", copy=False)
    values.flush()
    del values
    np.save(index_path, data.index.to_numpy(dtype="datetime64[ns]", copy=False), allow_pickle=False)
    return str(values_path), str(index_path), tuple(data.columns)


def batch_label(task: VariantBatchTask) -> str:
    return " ".join(
        variant_parts(
            task["strategy"], task["asset"], task["timeframe"], task["low_timeframe"],
            session_label(task["session"]), task["params_label"],
        )
    )


def strategy_hook_params(task: VariantBatchTask) -> dict[str, object]:
    return {
        **task["strategy_params"],
        "tick_size": task["asset_cfg"].tick_size,
        "pip_size": task["asset_cfg"].pip_size,
        "session": task["session"],
    }


def _backtest(
    task: VariantBatchTask,
    data: pd.DataFrame,
    signals: pd.DataFrame,
    risk_reward_ratio: float,
    exit_mode: str,
    stop_distance_limits: StopDistanceLimits | None,
    *,
    with_quarters: bool = False,
    with_walk_forward: bool = False,
) -> tuple[dict, list[dict]]:
    return run_backtest(
        data,
        signals,
        asset=task["asset"],
        timeframe=task["timeframe"],
        strategy=task["strategy"],
        risk_reward_ratio=risk_reward_ratio,
        exit_mode=exit_mode,
        operation=task["operation"],
        sizing=task["sizing"],
        capital=task["capital"],
        with_costs=task["with_costs"],
        asset_cfg=task["asset_cfg"],
        low_timeframe=task["low_timeframe"],
        max_trades=task["max_trades"],
        days=task["days"],
        months=task["months"],
        session_exit=task["session"] if task["session_exit"] else None,
        oos_cutoff=task["oos_cutoff"],
        target_fill=task["target_fill"],
        intrabar=task["intrabar"],
        stop_distance_limits=stop_distance_limits,
        financing=task["financing"],
        with_quarters=with_quarters,
        walk_forward=task.get("walk_forward", ()) if with_walk_forward else (),
    )


def _bias_rows(
    task: VariantBatchTask,
    data: pd.DataFrame,
    groups: list[BiasTimeframeSignals],
    settings: tuple[float, str, StopDistanceLimits | None],
    normal_result: tuple[dict, list[dict]],
) -> list[dict[str, object]]:
    oos_cutoff = task["oos_cutoff"]

    def measure(row: RowSignals) -> tuple[dict[str, object], dict[str, object]]:
        metrics, trades = normal_result if row.kept.all() else _backtest(task, data, row.signals, *settings)
        statistics = row_statistics(metrics, trades, task["with_costs"], oos_cutoff)
        return statistics, {} if oos_cutoff is None else out_of_sample_values(metrics, trades, task["with_costs"], oos_cutoff)

    measured = {}
    rows, out_of_sample = [], []
    for group in groups:
        for row in (group.baseline, *group.rows):
            kept = row.kept.tobytes()
            if kept not in measured:
                measured[kept] = measure(row)
            statistics, out_of_sample_statistics = measured[kept]
            rows.append(bias_row(group, row, statistics))
            out_of_sample.append(out_of_sample_statistics)
    if oos_cutoff is None:
        return rows
    selection = select_bias(rows, task["min_trades"])
    return [row | values if row is selection.row or row is selection.baseline else row for row, values in zip(rows, out_of_sample)]


def _run_variant(
    task: VariantBatchTask,
    data: pd.DataFrame,
    strategy_data: pd.DataFrame,
    strategy,
    signals: pd.DataFrame,
    bias_groups: list[BiasTimeframeSignals],
    risk_reward_ratio: float,
    exit_mode: str,
    stop_distance_limits: StopDistanceLimits | None,
    hook_params: dict[str, object],
) -> dict[str, object]:
    session = session_label(task["session"])
    metrics, trades = _backtest(
        task, data, signals, risk_reward_ratio, exit_mode, stop_distance_limits, with_quarters=True, with_walk_forward=True
    )
    params = {
        **hook_params,
        "risk_reward_ratio": risk_reward_ratio,
        "exit_mode": exit_mode,
        "operation": task["operation"],
        **task["sizing"].hook_params(),
        "capital": task["capital"],
        "with_costs": task["with_costs"],
        "time_period": task["time_period"],
    }
    custom_metrics = strategy_metrics(strategy, strategy_data, signals, trades, task["asset"], task["timeframe"], params)
    charted = 0
    try:
        for chart_number, trade in enumerate(trades, 1):
            trade["low_timeframe"] = task["low_timeframe"]
            trade["params_label"] = task["params_label"]
            if stop_distance_limits is not None:
                trade["stop_distance_limits"] = str(stop_distance_limits)
            if session:
                trade["session"] = session
            if task["trade_html"] is None or chart_number <= task["trade_html"]:
                charted += 1
                trade["chart_path"] = write_trade_html(strategy_data, trade, strategy, task["strategy_params"])
                if charted % CHARTS_PER_PLOTLY_GC == 0:
                    gc.collect()
            else:
                trade["chart_path"] = None
    finally:
        if charted % CHARTS_PER_PLOTLY_GC:
            gc.collect()
    counted = trades if task["oos_cutoff"] is None else [trade for trade in trades if entered_in_sample(trade, task["oos_cutoff"])]
    row = add_trade_counts(metrics, counted, task["operation"], task["with_costs"])
    if task["with_costs"]:
        uses_bid_ask = task["asset_cfg"].costs.uses_bid_ask
        row[BREAK_EVEN_COLUMN] = break_even_cost_multiplier(counted, scales_spread=not uses_bid_ask)
        if uses_bid_ask and ASK_ESTIMATED in data:
            row[ESTIMATED_ASK_COLUMN] = estimated_ask_trades(counted, data[ASK_ESTIMATED].to_numpy())
        for column in FINANCIAL_COLUMNS:
            row[column] = (metrics["Gross"][column], metrics["Net"][column])
        if task["oos_cutoff"] is not None:
            for column, source in OOS_FINANCIAL_COLUMNS.items():
                row[column] = (metrics["OOS Gross"][source], metrics["OOS Net"][source])
    row["Low TF"] = task["low_timeframe"]
    row["RR"] = f"{risk_reward_ratio:g}"
    row["Exit Mode"] = exit_mode
    row["Stop Distance"] = "" if stop_distance_limits is None else str(stop_distance_limits)
    if session:
        row["Session"] = session
    row["Params"] = task["params_label"]
    row["Sizing"] = str(task["sizing"])
    basis = _basis(task)
    row["_scores"] = dict(row.pop("Scores")[basis])
    row["_sort_return"] = row["_scores"]["Return"]
    row["_wiped_out"] = row.pop("Wiped Out")
    row["_undersized"] = row.pop("Undersized")
    row["_over_margin"] = row.pop("Over Margin")
    if task["oos_cutoff"] is not None:
        row["_oos_cutoff"] = task["oos_cutoff"]
        row["_oos_quarters"] = row.pop("OOS Quarters")
        oos_scores = row.pop("OOS Scores")[basis]
        row["_scores"].update({column: oos_scores[source] for column, source in OOS_FINANCIAL_COLUMNS.items()})
    if "Walk-forward" in row:
        row["_walk_forward"] = row.pop("Walk-forward")
    row["_analytics"] = encode_analytics({"trades": trades})
    row["_strategy_metrics"] = custom_metrics
    row["_strategy_params"] = task["strategy_params"]
    row["_param_defaults"] = getattr(strategy, "PARAMS", {})
    if bias_groups:
        settings = (risk_reward_ratio, exit_mode, stop_distance_limits)
        row["_bias"] = _bias_rows(task, data, bias_groups, settings, (metrics, trades))
    return row


def _basis(task: VariantBatchTask) -> str:
    return "Net" if task["with_costs"] else "Gross"


def _signals(task: VariantBatchTask, strategy, strategy_data: pd.DataFrame, hook_params: dict[str, object]) -> pd.DataFrame:
    signals = strategy.generate_signals(strategy_data, asset=task["asset"], timeframe=task["timeframe"], params=hook_params)
    return filter_signals(signals, task["session"])


def search_variants(task: VariantBatchTask, strategy, data: pd.DataFrame, score: str) -> list[tuple[int, float, float]]:
    strategy_data = data.iloc[:, : len(strategy_columns(data.columns))]
    signals = _signals(task, strategy, strategy_data, strategy_hook_params(task))
    basis = _basis(task)
    results = []
    for risk_reward_ratio, exit_mode, stop_distance_limits in task["variants"]:
        metrics, trades = _backtest(task, data, signals, risk_reward_ratio, exit_mode, stop_distance_limits)
        scores = metrics["Scores"][basis]
        results.append((len(trades), scores[score], scores["Return"]))
    return results


def out_of_sample_results(task: VariantBatchTask, strategy, data: pd.DataFrame, score: str) -> OutOfSampleScore:
    strategy_data = data.iloc[:, : len(strategy_columns(data.columns))]
    signals = _signals(task, strategy, strategy_data, strategy_hook_params(task))
    (variant,) = task["variants"]
    metrics, trades = _backtest(task, data, signals, *variant)
    scores = metrics["OOS Scores"][_basis(task)]
    trade_count = sum(not entered_in_sample(trade, task["oos_cutoff"]) for trade in trades)
    return OutOfSampleScore(trade_count, scores[score], scores["Return"])


def walk_forward_slices(task: VariantBatchTask, strategy, data: pd.DataFrame) -> list[tuple[WindowSlice, ...]]:
    strategy_data = data.iloc[:, : len(strategy_columns(data.columns))]
    signals = _signals(task, strategy, strategy_data, strategy_hook_params(task))
    return [
        _backtest(task, data, signals, *variant, with_walk_forward=True)[0]["Walk-forward"] for variant in task["variants"]
    ]


def run_variants(task: VariantBatchTask) -> list[dict[str, object]]:
    values = index_values = data = strategy_data = signals = bias_groups = None
    label = batch_label(task)
    hook_params = strategy_hook_params(task)
    try:
        try:
            values_path, index_path, columns = task["data_cache"]
            values = np.load(values_path, mmap_mode="r", allow_pickle=False)
            index_values = np.load(index_path, mmap_mode="r", allow_pickle=False)
            index = pd.DatetimeIndex(index_values, copy=False, name="time")
            data = pd.DataFrame(values, index=index, columns=columns, copy=False)
            strategy_data = data.iloc[:, : len(strategy_columns(columns))]
            strategy = load_strategy(task["strategy"])
            signals = _signals(task, strategy, strategy_data, hook_params)
            bias = task.get("bias")
            bias_groups = (
                split_signals(signals, task["operation"], data.index, bias, task["days"], task["months"], task["oos_cutoff"])
                if bias
                else []
            )
        except MemoryError as exc:
            raise RuntimeError(f"{label}: insufficient memory; retry with fewer --workers") from exc
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            detail = str(exc) or type(exc).__name__
            raise RuntimeError(f"{label}: {detail}") from exc
        rows = []
        for risk_reward_ratio, exit_mode, stop_distance_limits in task["variants"]:
            limits = "" if stop_distance_limits is None else f" {stop_distance_limits}"
            variant = f"{label} {risk_reward_ratio:g}R {exit_mode}{limits} {task['sizing']}"
            try:
                rows.append(
                    _run_variant(
                        task, data, strategy_data, strategy, signals, bias_groups, risk_reward_ratio, exit_mode, stop_distance_limits,
                        hook_params,
                    )
                )
            except MemoryError as exc:
                raise RuntimeError(f"{variant}: insufficient memory; retry with fewer --workers") from exc
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                detail = str(exc) or type(exc).__name__
                raise RuntimeError(f"{variant}: {detail}") from exc
        return rows
    finally:
        values = index_values = data = strategy_data = signals = bias_groups = None


__all__ = ["batch_label", "cache_data", "engine_frame", "out_of_sample_results", "run_variants", "search_variants", "walk_forward_slices"]
