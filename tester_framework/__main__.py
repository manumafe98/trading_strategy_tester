from __future__ import annotations

import argparse
import itertools
import os
import sys
from concurrent.futures import FIRST_COMPLETED, Executor, ProcessPoolExecutor, wait
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Callable, TypeVar

import pandas as pd

from .analytics import format_duration
from .backtest import INTRABAR_RULES, TARGET_FILLS, result_columns
from .bias_methods import BIAS_METHODS
from .bias_page import write_bias_html
from .bias_values import BIAS_TIMEFRAMES, bias_values, methods_with_rows
from .cli import RunConfig, days_arg, months_arg
from .data import (
    bar_closes, load_data, load_financing, load_history, read_local_csv, require_ask_columns, session_labels, time_period_args,
)
from .in_sample_permutation import COARSE_PERMUTATIONS, InSampleBars, permutation_jobs, permutation_scores
from .in_sample_permutation_page import write_permutation_html
from .models import OPERATIONS, AssetConfig, IntrabarRule, TargetFill
from .out_of_sample_permutation import (
    OutOfSampleBars, OutOfSampleScores, attach_variant_tasks, out_of_sample_jobs, out_of_sample_scores, rank_one_tasks,
)
from .out_of_sample_permutation_page import write_out_of_sample_permutation_html
from .permutation import PERMUTATION_SCHEMES
from .reports import fill_rule_tags, format_metric, reset_output_dirs, size_warnings, write_results_html
from .runner import batch_label, cache_data, run_variants
from .search import BestScores, permuted_timeframe, plan_sweep, sweep_tasks
from .split import SELECT_BY, Split, oos_cutoff, rank_variants, ranking_tags, selection_tags, split_tags
from .settings import (
    DEFAULT_MAX_VARIANTS, DEFAULT_MIN_TRADES, DEFAULT_PERMUTATION_SCHEME, DEFAULT_PERMUTATION_SEED, DEFAULT_SELECT_BY,
    DEFAULT_SELECT_TOP, ESTIMATED_ASK_COLUMN, load_assets,
)
from .strategy_loader import load_strategy
from .types import VariantBatchTask
from .utils import csv_items, variant_count
from .walk_forward import WalkForwardWindow, walk_forward_windows, window_bars
from .walk_forward_page import write_walk_forward_html
from .walk_forward_permutation import permutation_tasks, variant_order, walk_forward_jobs, walk_forward_scores
from .walk_forward_permutation_page import write_walk_forward_permutation_html

__all__ = ["main", "parser", "run"]


WorkerState = tuple[str, float] | None
Job = TypeVar("Job")
Scores = TypeVar("Scores")


def variant_label(task: VariantBatchTask) -> str:
    return f'{batch_label(task)} {variant_count(len(task["variants"]))}'


def status_lines(
    phase: str,
    detail: str,
    completed: int,
    total: int,
    started: float,
    workers: list[WorkerState],
    now: float | None = None,
) -> list[str]:
    now = perf_counter() if now is None else now
    header = f"{phase} | {completed}/{total} complete | elapsed {format_duration(now - started)}"
    if completed >= total:
        idle = "done"
    elif phase == "Backtesting":
        idle = "idle waiting"
    else:
        idle = "waiting"
    lines = [header, detail]
    for index, worker in enumerate(workers, 1):
        if worker is None:
            lines.append(f"worker {index}: {idle}")
            continue
        label, worker_started = worker
        lines.append(f"worker {index}: {label} | {format_duration(now - worker_started)}")
    return lines


class StatusDisplay:
    def __init__(self, workers: int, started: float) -> None:
        self.started = started
        self.phase = "Starting"
        self.detail = ""
        self.completed = 0
        self.total = 0
        self.workers: list[WorkerState] = [None] * workers
        self._stream = sys.stderr
        self._enabled = self._stream.isatty()
        self._line_count = 0
        self._lock = Lock()
        self._stop = Event()
        self._ticker: Thread | None = None

    def update(
        self,
        *,
        phase: str | None = None,
        detail: str | None = None,
        completed: int | None = None,
        total: int | None = None,
    ) -> None:
        with self._lock:
            if phase is not None:
                self.phase = phase
            if detail is not None:
                self.detail = detail
            if completed is not None:
                self.completed = completed
            if total is not None:
                self.total = total

    def set_worker(self, slot: int, label: str | None, started: float | None = None) -> None:
        with self._lock:
            self.workers[slot] = None if label is None or started is None else (label, started)

    def clear_workers(self) -> None:
        with self._lock:
            self.workers = [None] * len(self.workers)

    def start(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._ticker is not None:
                return
            self._stop = Event()
            self._ticker = Thread(target=self._tick, daemon=True)
            self._ticker.start()
        self.render()

    def pause(self) -> None:
        with self._lock:
            ticker = self._ticker
            if ticker is None:
                return
            self._stop.set()
            self._ticker = None
        ticker.join()

    def close(self) -> None:
        self.pause()
        if not self._enabled:
            return
        with self._lock:
            if not self._line_count:
                return
            self._stream.write(f"\x1b[{self._line_count}F")
            self._stream.write("".join("\x1b[2K\n" for _ in range(self._line_count)))
            self._stream.write(f"\x1b[{self._line_count}F")
            self._stream.flush()
            self._line_count = 0

    def render(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            lines = status_lines(
                self.phase,
                self.detail,
                self.completed,
                self.total,
                self.started,
                self.workers,
            )
            if self._line_count:
                self._stream.write(f"\x1b[{self._line_count}F")
            self._stream.write("".join(f"\x1b[2K{line}\n" for line in lines))
            self._stream.flush()
            self._line_count = len(lines)

    def _tick(self) -> None:
        stop = self._stop
        while not stop.wait(1):
            self.render()


def worker_count(requested: int | None, task_count: int) -> int:
    cpus = os.cpu_count() or 1
    return min(requested or cpus, cpus, task_count)


def trade_html_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("--trade_html must be a non-negative integer") from None
    if count < 0:
        raise argparse.ArgumentTypeError("--trade_html must be a non-negative integer")
    return count


def time_period_value(value: str) -> str:
    try:
        time_period_args(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return str(value).strip().lower()


def load_bias(
    asset: str, asset_cfg: AssetConfig, methods: tuple[str, ...], timeframes: list[str], low_timeframe: str, data: pd.DataFrame
) -> dict[str, dict[str, pd.DataFrame]]:
    end = bar_closes(data.index[-1:], low_timeframe, asset_cfg)[0]
    history = load_history(asset, asset_cfg)
    history = history[history.index < end]
    bias_timeframes = dict.fromkeys(itertools.chain.from_iterable(BIAS_TIMEFRAMES[timeframe] for timeframe in timeframes))
    values = {bias_timeframe: bias_values(history, bias_timeframe, methods, asset_cfg, end) for bias_timeframe in bias_timeframes}
    return {
        timeframe: {
            bias_timeframe: values[bias_timeframe][with_rows]
            for bias_timeframe in BIAS_TIMEFRAMES[timeframe]
            if (with_rows := methods_with_rows(methods, timeframe, bias_timeframe))
        }
        for timeframe in timeframes
    }


def split_cutoff(index: pd.DatetimeIndex, asset: str, asset_cfg: AssetConfig, timeframe: str, split_point: dict[str, object]) -> int:
    try:
        return oos_cutoff(index, asset_cfg, **split_point)
    except ValueError as exc:
        raise ValueError(f"{asset} {timeframe}: {exc}") from None


def cutoff_session(index: pd.DatetimeIndex, cutoff: int, asset_cfg: AssetConfig) -> dict[str, object]:
    label = session_labels(index[cutoff : cutoff + 1], asset_cfg.session_timezone, asset_cfg.session_start)[0]
    return {"oos_start": f"{label:%Y-%m-%d}", "oos_fraction": None}


def keep_in_sample(
    data: pd.DataFrame, cutoff: int | None, asset: str, timeframe: str, low_timeframes: tuple[str, ...], cache_dir: str
) -> InSampleBars:
    bars = data if cutoff is None else data.iloc[:cutoff]
    path = os.path.join(cache_dir, f"{asset}_{timeframe}_in_sample.pkl")
    bars.to_pickle(path)
    return InSampleBars(asset, timeframe, low_timeframes, path, bars.index[0], bars.index[-1])


def keep_out_of_sample(data: pd.DataFrame, cutoff: int, asset: str, timeframe: str, cache_dir: str) -> OutOfSampleBars:
    path = os.path.join(cache_dir, f"{asset}_{timeframe}_whole_period.pkl")
    data.to_pickle(path)
    return OutOfSampleBars(asset, timeframe, path, cutoff, data.index[cutoff], data.index[-1])


def run_permutation_jobs(
    executor: Executor, score: Callable[[Job], Scores], jobs: list[Job], status: StatusDisplay
) -> list[Scores]:
    futures = {executor.submit(score, job): position for position, job in enumerate(jobs)}
    results: dict[int, Scores] = {}
    pending = set(futures)
    try:
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                results[futures[future]] = future.result()
            status.update(completed=len(jobs) - len(pending))
    except BaseException:
        for future in pending:
            future.cancel()
        raise
    return [results[position] for position in range(len(jobs))]


def results_table(rows: list[dict[str, object]], config: RunConfig, strategies, assets: list[str], split_mode: bool) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    strategy_order = {name: i for i, name in enumerate(strategies)}
    order = {asset: i for i, asset in enumerate(assets)}
    table["_strategy_order"] = table["Strategy"].map(strategy_order)
    table["_asset_order"] = table["Asset"].map(order)
    table = table.sort_values(["_strategy_order", "_asset_order", "_sort_return"], ascending=[True, True, False]).drop(columns=["_strategy_order", "_asset_order"])
    if split_mode:
        table = rank_variants(table, config.select_by, config.select_top, config.min_trades)
    return table


def run(config: RunConfig) -> None:
    started = perf_counter()
    asset_configs = load_assets()
    sweep = plan_sweep(config, asset_configs, load_strategy)
    config = sweep.config
    strategies, session_specs, assets, timeframes = sweep.strategies, sweep.session_specs, sweep.assets, sweep.timeframes
    split_mode, bias_methods, task_count = sweep.split_mode, sweep.bias_methods, sweep.task_count
    permutations = config.permutations or 0
    oos_permutations = config.oos_permutations or 0
    walk_forward = sweep.walk_forward
    walk_forward_permutations = config.walk_forward_permutations or 0
    windows: dict[str, tuple[WalkForwardWindow, ...]] = {}
    workers = worker_count(
        config.workers, max(sweep.batch_count, permutations + 1, oos_permutations + 1, walk_forward_permutations + 1)
    )
    print(variant_count(task_count), file=sys.stderr)
    if permutations:
        backtests = task_count * (permutations + 1)
        print(f"in-sample permutation test: {permutations} permutations, {backtests} more backtests", file=sys.stderr)
        if permutations < COARSE_PERMUTATIONS:
            print(f"warning: fewer than {COARSE_PERMUTATIONS} permutations give a coarse p-value", file=sys.stderr)
    if oos_permutations:
        backtests = len(strategies) * len(assets) * (oos_permutations + 1)
        print(f"out-of-sample permutation test: {oos_permutations} permutations, up to {backtests} more backtests", file=sys.stderr)
        if oos_permutations < COARSE_PERMUTATIONS:
            print(f"warning: fewer than {COARSE_PERMUTATIONS} out-of-sample permutations give a coarse p-value", file=sys.stderr)
    if walk_forward_permutations:
        backtests = task_count * (walk_forward_permutations + 1)
        print(f"walk-forward permutation test: {walk_forward_permutations} permutations, {backtests} more backtests", file=sys.stderr)
        if walk_forward_permutations < COARSE_PERMUTATIONS:
            print(f"warning: fewer than {COARSE_PERMUTATIONS} walk-forward permutations give a coarse p-value", file=sys.stderr)
    in_sample: list[InSampleBars] = []
    out_of_sample: list[OutOfSampleBars] = []
    permutation_results: list[BestScores] = []
    out_of_sample_results: list[OutOfSampleScores] = []
    walk_forward_tasks: list[VariantBatchTask] = []
    walk_forward_results: list[OutOfSampleScores] = []
    rows = []
    splits: list[Split] = []
    outputs_reset = False
    status = StatusDisplay(workers, started)
    strategy_label = ", ".join(strategies)
    status.update(phase="Preparing", detail=f"{strategy_label} | {variant_count(task_count)}", completed=0, total=task_count)
    status.start()

    try:
        with TemporaryDirectory(prefix="tester_framework_") as cache_dir, ProcessPoolExecutor(max_workers=workers) as executor:
            cache_id = 0
            for asset in assets:
                tasks: list[VariantBatchTask] = []
                asset_cfg = asset_configs[asset]
                split_point: dict[str, object] = {"oos_start": config.oos_start, "oos_fraction": config.oos_fraction}
                if permutations or oos_permutations or walk_forward:
                    low_timeframes = tuple(sweep.strategies_by_low_timeframe())
                    timeframe = permuted_timeframe(low_timeframes)
                    status.update(phase="Loading data", detail=f"{asset} {timeframe}", total=task_count)
                    bars = load_data(asset, asset_cfg, timeframe, config.time_period)
                    bars_cutoff = split_cutoff(bars.index, asset, asset_cfg, timeframe, split_point) if split_mode else None
                    if permutations:
                        in_sample.append(keep_in_sample(bars, bars_cutoff, asset, timeframe, low_timeframes, cache_dir))
                    if oos_permutations or walk_forward_permutations:
                        out_of_sample.append(keep_out_of_sample(bars, bars_cutoff, asset, timeframe, cache_dir))
                    if walk_forward:
                        windows[asset] = walk_forward_windows(bars.index, asset_cfg, bars_cutoff, walk_forward)
                    if bars_cutoff is not None:
                        split_point = cutoff_session(bars.index, bars_cutoff, asset_cfg)
                    del bars
                for data_timeframe in sweep.strategies_by_low_timeframe():
                    status.update(phase="Loading data", detail=f"{asset} {data_timeframe}", total=task_count)
                    data = load_data(asset, asset_cfg, data_timeframe, config.time_period)
                    if config.with_costs and asset_cfg.costs.uses_bid_ask:
                        require_ask_columns(data, f"{asset} {data_timeframe}")
                    financing = load_financing(asset, asset_cfg, data_timeframe, data) if config.with_costs else None
                    cutoff = None
                    if split_mode:
                        cutoff = split_cutoff(data.index, asset, asset_cfg, data_timeframe, split_point)
                        splits.append(Split.from_index(asset, data_timeframe, data.index, cutoff))
                    bias = load_bias(asset, asset_cfg, bias_methods, timeframes, data_timeframe, data) if bias_methods else {}
                    if not outputs_reset:
                        reset_output_dirs()
                        outputs_reset = True
                    data_cache = cache_data(data, cache_dir, cache_id)
                    cache_id += 1
                    tasks += sweep_tasks(
                        sweep, asset, asset_cfg, data_timeframe, data_cache=data_cache, financing=financing, cutoff=cutoff, bias=bias,
                        walk_forward=window_bars(data.index, asset_cfg, windows[asset]) if walk_forward else (),
                    )
                    del data

                read_local_csv.cache_clear()
                status.update(phase="Backtesting", detail=f"{workers} workers | {asset}", total=task_count)
                pending_tasks = enumerate(tasks)
                active: dict[object, tuple[int, int]] = {}
                batches: list[list[dict[str, object]]] = [[] for _ in tasks]
                finished = len(rows)

                def submit(slot: int) -> None:
                    try:
                        task_number, task = next(pending_tasks)
                    except StopIteration:
                        status.set_worker(slot, None)
                        return
                    started_at = perf_counter()
                    future = executor.submit(run_variants, task)
                    active[future] = slot, task_number
                    status.set_worker(slot, variant_label(task), started_at)

                for slot in range(workers):
                    submit(slot)
                try:
                    while active:
                        done, _ = wait(tuple(active), return_when=FIRST_COMPLETED)
                        for future in done:
                            slot, task_number = active.pop(future)
                            batches[task_number] = future.result()
                            finished += len(batches[task_number])
                            status.update(completed=finished)
                            submit(slot)
                except BaseException:
                    for future in active:
                        future.cancel()
                    raise
                if oos_permutations:
                    attach_variant_tasks(tasks, batches)
                if walk_forward_permutations:
                    walk_forward_tasks += permutation_tasks(tasks)
                rows.extend(row for batch in batches for row in batch)

            if permutations:
                status.clear_workers()
                detail = f"{workers} workers | {permutations} permutations"
                status.update(phase="Permuting", detail=detail, completed=0, total=permutations + 1)
                permutation_results = run_permutation_jobs(executor, permutation_scores, permutation_jobs(config, tuple(in_sample)), status)

            table = results_table(rows, config, strategies, assets, split_mode)
            if oos_permutations:
                status.clear_workers()
                detail = f"{workers} workers | {oos_permutations} out-of-sample permutations"
                status.update(phase="Permuting", detail=detail, completed=0, total=oos_permutations + 1)
                jobs = out_of_sample_jobs(config, tuple(out_of_sample), rank_one_tasks(table, config))
                out_of_sample_results = run_permutation_jobs(executor, out_of_sample_scores, jobs, status)
            if walk_forward_permutations:
                status.clear_workers()
                detail = f"{workers} workers | {walk_forward_permutations} walk-forward permutations"
                status.update(phase="Permuting", detail=detail, completed=0, total=walk_forward_permutations + 1)
                jobs = walk_forward_jobs(config, tuple(out_of_sample), windows, tuple(walk_forward_tasks), variant_order(table))
                walk_forward_results = run_permutation_jobs(executor, walk_forward_scores, jobs, status)

        status.clear_workers()
        status.update(phase="Writing results", detail="console + html", completed=len(rows), total=task_count)
        status.start()

        include_params = "Params" in table and bool(table["Params"].astype(bool).any())
        include_stop_distance = "Stop Distance" in table and bool(table["Stop Distance"].astype(bool).any())
        columns = result_columns(
            config.operation,
            include_session=bool(session_specs),
            split=split_mode,
            include_params=include_params,
            include_stop_distance=include_stop_distance,
            with_costs=config.with_costs,
            include_estimated_ask=ESTIMATED_ASK_COLUMN in table,
        )
        console = table.reindex(columns=columns).copy()
        for column in console.columns:
            console[column] = console[column].map(lambda value, column=column: format_metric(column, value))
        result_path = write_results_html(table, config, columns, splits)
        if bias_methods:
            write_bias_html(table, result_path.parent, split=split_mode, with_costs=config.with_costs, min_trades=config.min_trades)
        if permutations:
            write_permutation_html(result_path.parent, config, tuple(in_sample), table, permutation_results)
        if oos_permutations:
            write_out_of_sample_permutation_html(result_path.parent, config, tuple(out_of_sample), table, out_of_sample_results)
        if walk_forward:
            write_walk_forward_html(result_path.parent, config, walk_forward, table, windows)
        if walk_forward_permutations:
            write_walk_forward_permutation_html(result_path.parent, config, walk_forward, tuple(out_of_sample), walk_forward_results)
    finally:
        status.close()

    fill_rules = fill_rule_tags(config)
    if fill_rules:
        print(" | ".join(fill_rules))
    for split in splits:
        print(" | ".join(split_tags(split)))
    if splits:
        print(" | ".join(ranking_tags(config.select_by, config.select_top, config.min_trades)))
    if splits and not table.empty:
        for tag in selection_tags(table):
            print(tag)
    print(console.to_string(index=False))
    for warning in size_warnings(table, asset_configs, config.sizing_flag()[0]):
        print(warning, file=sys.stderr)
    print(f"results: {result_path}")
    elapsed = perf_counter() - started
    print(f"elapsed: {format_duration(elapsed)} ({elapsed:.2f}s)")


class RemovedTimeframeFlag(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error("--timeframe was renamed to --high_timeframe")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--strategies", help="comma list of strategy/<name>.py to run")
    p.add_argument(
        "--strategy_params",
        metavar="NAME=VALUE;...",
        help="semicolon list of parameter values the strategies declare in PARAMS; comma lists run every combination, e.g. swing_length=10,20;entry_mode=break",
    )
    p.add_argument(
        "--max_variants",
        type=int,
        default=DEFAULT_MAX_VARIANTS,
        metavar="N",
        help=f"refuse a run of more than N variants (default {DEFAULT_MAX_VARIANTS})",
    )
    p.add_argument("--asset", help="comma list, default all configured assets")
    p.add_argument("--high_timeframe", help="comma list, default configured list")
    p.add_argument("--low_timeframe", help="comma list; only for strategies that declare LOW_TIMEFRAME, which is the default")
    p.add_argument("--timeframe", nargs="?", action=RemovedTimeframeFlag, help=argparse.SUPPRESS)
    p.add_argument("--sessions", help="comma list of sydney, asia, london, ny, ny_bank, full, no_break, regions, none, or custom ranges like ny=09:30-12:00")
    p.add_argument(
        "--time_period",
        type=time_period_value,
        default="60d",
        help="rolling period, calendar year, or inclusive year range such as 2020-2021",
    )
    p.add_argument("--days", type=days_arg, default=(), help="comma list of weekdays, e.g. monday,wed")
    p.add_argument("--months", type=months_arg, default=(), help="comma list of months, e.g. january,sep")
    p.add_argument("--operation", default="all", choices=OPERATIONS)
    p.add_argument("--risk_reward_ratio", default="1", help="comma list of positive numeric RR targets, e.g. 1,2,3")
    p.add_argument("--exit_mode", default="fixed", help="comma list of fixed, trailing, partial; use all to run every mode")
    p.add_argument("--risk", help="size by risk: global percent or map, e.g. 1 or MGC=1,MNQ=0.5")
    p.add_argument("--leverage", help="size by leverage, the default at 1: global multiple of equity or map, e.g. 2 or MNQ=1,EURUSD=10")
    p.add_argument("--quantity", help="size by fixed quantity in each asset's unit: global quantity or map, e.g. MNQ=1,EURUSD=10000")
    p.add_argument(
        "--stop_distance",
        metavar="RANGE,...",
        help="comma list of stop distance limits, each its own variant, optionally tagged ASSET=, e.g. 0.1-0.5%%,EURUSD=5-20pips or 0.2%%+; default no limits",
    )
    p.add_argument(
        "--bias",
        metavar="METHOD,...",
        help=f"also backtest each variant on the signals in each relation to a bias: comma list of {', '.join(BIAS_METHODS)}, or all",
    )
    p.add_argument("--capital", type=float, default=10000)
    p.add_argument("--with_costs", action="store_true")
    p.add_argument(
        "--session_exit",
        action="store_true",
        help="close open trades at the close of the last bar inside their session window; requires --sessions",
    )
    p.add_argument(
        "--target_fill",
        default=TargetFill.TICK_THROUGH.value,
        choices=TARGET_FILLS,
        help="tick_through: a target fills when price trades one tick beyond it; touch: when price reaches it",
    )
    p.add_argument(
        "--intrabar",
        default=IntrabarRule.PATH.value,
        choices=INTRABAR_RULES,
        help="path: TradingView's open-high-low-close order; stop_first: a bar reaching stop and target exits at the stop",
    )
    p.add_argument("--workers", type=int, help="parallel variant workers, capped at logical CPU count")
    p.add_argument("--max_trades", type=int, default=None, help="diagnostic cap on first N closed trades per variant")
    p.add_argument(
        "--oos_start",
        metavar="YYYY-MM-DD",
        help="split the period: the out-of-sample period starts at the first market session starting on or after this date",
    )
    p.add_argument(
        "--oos_fraction",
        type=float,
        metavar="F",
        help="split the period: hold back the latest fraction F (0-1) of bars as the out-of-sample period",
    )
    p.add_argument(
        "--select_by",
        choices=tuple(SELECT_BY),
        help=(
            "split mode: in-sample metric that ranks variants per strategy and asset; --permutations: the test's score "
            f"(default {DEFAULT_SELECT_BY})"
        ),
    )
    p.add_argument(
        "--select_top",
        type=int,
        metavar="N",
        help=f"split mode: mark the top N in-sample variants per strategy and asset as selected (default {DEFAULT_SELECT_TOP})",
    )
    p.add_argument(
        "--min_trades",
        type=int,
        metavar="N",
        help=(
            "split mode, --bias or --permutations: in-sample trades a variant needs to rank with the others, be selected "
            f"and count in the permutation test, and a bias row needs to be selected (default {DEFAULT_MIN_TRADES})"
        ),
    )
    p.add_argument(
        "--permutations",
        type=int,
        metavar="N",
        help="run an in-sample permutation test: N permutations of the in-sample period each repeat the whole sweep (off by default)",
    )
    p.add_argument(
        "--oos_permutations",
        type=int,
        metavar="N",
        help=(
            "run an out-of-sample permutation test: N permutations of the out-of-sample period each backtest the IS Rank 1 "
            "variant; needs --oos_start or --oos_fraction (off by default)"
        ),
    )
    p.add_argument(
        "--permutation_scheme",
        choices=tuple(PERMUTATION_SCHEMES),
        help=f"--permutations, --oos_permutations or --walk_forward_permutations: which bars a permutation may swap (default {DEFAULT_PERMUTATION_SCHEME})",
    )
    p.add_argument(
        "--permutation_seed",
        type=int,
        metavar="SEED",
        help=f"--permutations, --oos_permutations or --walk_forward_permutations: seed that makes the permutations repeatable (default {DEFAULT_PERMUTATION_SEED})",
    )
    p.add_argument(
        "--walk_forward",
        metavar="TRAIN,STEP",
        help=(
            "repeat the choice of variant through the out-of-sample period: choose on the TRAIN months before each "
            "walk-forward window of STEP months; needs --oos_start or --oos_fraction (off by default)"
        ),
    )
    p.add_argument(
        "--walk_forward_permutations",
        type=int,
        metavar="N",
        help=(
            "run a walk-forward permutation test: N permutations of the out-of-sample period each repeat the whole "
            "walk-forward; needs --walk_forward (off by default)"
        ),
    )
    p.add_argument(
        "--trade_html",
        type=trade_html_count,
        metavar="N",
        help="trade charts per variant; 0 disables them, omitted writes all",
    )
    return p


def main() -> None:
    args = parser().parse_args()
    try:
        strategies = tuple(dict.fromkeys(csv_items(args.strategies)))
        if not strategies:
            raise ValueError("--strategies is required")
        config = RunConfig(
            strategies=strategies,
            asset=args.asset,
            high_timeframe=args.high_timeframe,
            sessions=args.sessions,
            time_period=args.time_period,
            operation=args.operation,
            risk_reward_ratio=args.risk_reward_ratio,
            exit_mode=args.exit_mode,
            risk=args.risk,
            capital=args.capital,
            with_costs=args.with_costs,
            workers=args.workers,
            max_trades=args.max_trades,
            trade_html=args.trade_html,
            days=args.days,
            months=args.months,
            session_exit=args.session_exit,
            oos_start=args.oos_start,
            oos_fraction=args.oos_fraction,
            select_by=args.select_by,
            select_top=args.select_top,
            min_trades=args.min_trades,
            target_fill=TargetFill(args.target_fill),
            intrabar=IntrabarRule(args.intrabar),
            strategy_params=args.strategy_params,
            low_timeframe=args.low_timeframe,
            max_variants=args.max_variants,
            stop_distance=args.stop_distance,
            bias=args.bias,
            permutations=args.permutations,
            permutation_scheme=args.permutation_scheme,
            permutation_seed=args.permutation_seed,
            oos_permutations=args.oos_permutations,
            walk_forward=args.walk_forward,
            walk_forward_permutations=args.walk_forward_permutations,
            leverage=args.leverage,
            quantity=args.quantity,
        )
        run(config)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
