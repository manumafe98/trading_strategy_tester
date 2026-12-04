from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

import pandas as pd

from .backtest import INTRABAR_RULES, TARGET_FILLS, risk_reward_ratios, sizing_value_for, validate_calendar_filters, validate_quantity
from .bias_methods import parse_bias_methods
from .cli import RunConfig
from .data import BAR_DURATIONS, load_financing, time_period_args
from .financing import FinancingSchedule
from .models import DEFAULT_SIZING_VALUE, OPERATIONS, AssetConfig, Sizing, SizingMode, StopDistanceLimits
from .permutation import PERMUTATION_SCHEMES
from .runner import engine_frame, search_variants
from .sessions import SessionSpec, parse_sessions
from .settings import (
    DEFAULT_MIN_TRADES, DEFAULT_PERMUTATION_SCHEME, DEFAULT_PERMUTATION_SEED, DEFAULT_SELECT_BY, DEFAULT_SELECT_TOP,
    DEFAULT_TIMEFRAMES, TIMEFRAMES, load_assets,
)
from .split import SELECT_BY, validate_min_trades, validate_selection_args, validate_split_args
from .strategy_loader import load_strategy
from .strategy_params import combination_count, expand_strategy_params, params_label, strategy_param_values
from .types import VariantBatchTask
from .utils import csv_items
from .walk_forward import WindowBars, walk_forward_months


__all__ = [
    "EXIT_MODES", "BestScore", "BestScores", "Sweep", "best_scores", "exit_mode_variants", "permuted_timeframe", "plan_sweep",
    "selection_metric", "stop_distance_limits_by_asset", "sweep_tasks", "trade_floor", "validate_permutation_args",
]


EXIT_MODES = ("fixed", "trailing", "partial")


@dataclass(frozen=True)
class Sweep:
    config: RunConfig
    strategies: dict[str, object]
    session_specs: list[SessionSpec]
    assets: list[str]
    timeframes: list[str]
    strategy_high_low_timeframes: list[tuple[str, object, str, str]]
    strategy_params: dict[str, list[dict[str, object]]]
    asset_variants: dict[str, tuple[tuple[float, str, StopDistanceLimits | None], ...]]
    sizings: dict[str, Sizing]
    split_mode: bool
    bias_methods: tuple[str, ...]
    batch_count: int
    task_count: int
    walk_forward: tuple[int, int] | None = None

    @property
    def session_variants(self) -> list[SessionSpec | None]:
        return self.session_specs or [None]

    def strategies_by_low_timeframe(self) -> dict[str, list[tuple[str, object, str]]]:
        groups: dict[str, list[tuple[str, object, str]]] = {}
        for strategy_name, strategy, timeframe, low_timeframe in self.strategy_high_low_timeframes:
            groups.setdefault(low_timeframe, []).append((strategy_name, strategy, timeframe))
        return groups


def exit_mode_variants(value: str | None, risk_reward_ratio: float) -> list[str]:
    modes = []
    for mode in csv_items(value) or ["fixed"]:
        expanded = EXIT_MODES if mode == "all" else (mode,)
        for item in expanded:
            if item not in EXIT_MODES:
                raise ValueError(f"--exit_mode must use fixed, trailing, partial, or all; got: {item}")
            if item not in modes:
                modes.append(item)
    if risk_reward_ratio < 2:
        modes = [mode for mode in modes if mode != "partial"]
    if risk_reward_ratio <= 1:
        modes = [mode for mode in modes if mode != "trailing"]
    return modes


def stop_distance_limits_by_asset(value: str | None, assets: list[str]) -> dict[str, tuple[StopDistanceLimits | None, ...]]:
    untagged: dict[StopDistanceLimits, None] = {}
    tagged: dict[str, dict[StopDistanceLimits, None]] = {}
    for item in csv_items(value):
        asset, separator, text = item.rpartition("=")
        limits = StopDistanceLimits.parse(text)
        if not separator:
            untagged[limits] = None
            continue
        asset = asset.strip().upper()
        if asset not in assets:
            raise ValueError(f"--stop_distance tag for unknown asset: {asset or '(empty)'}")
        tagged.setdefault(asset, {})[limits] = None
    return {asset: tuple(tagged.get(asset, untagged)) or (None,) for asset in assets}


def validate_required_flags(strategies: dict[str, object], sessions: list[SessionSpec]) -> None:
    errors = []
    available = {"sessions": sessions}
    for name, strategy in strategies.items():
        required = getattr(strategy, "REQUIRED_FLAGS", {})
        if not required:
            continue
        if not isinstance(required, dict):
            raise ValueError(f"{name} REQUIRED_FLAGS must be a dict of flag -> message")
        for flag, message in required.items():
            if flag not in available:
                raise ValueError(f"{name} declares unknown required flag: {flag}")
            if not available[flag]:
                errors.append(f"{name}: {message}")
    if errors:
        raise ValueError("\n".join(errors))


def validate_workers(requested: int | None) -> None:
    if requested is not None and requested < 1:
        raise ValueError("--workers must be at least 1")


def _is_whole_number(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_permutation_args(config: RunConfig) -> RunConfig:
    counts = (
        ("--permutations", config.permutations), ("--oos_permutations", config.oos_permutations),
        ("--walk_forward_permutations", config.walk_forward_permutations),
    )
    for flag, count in counts:
        if count is not None and (not _is_whole_number(count) or count < 1):
            raise ValueError(f"{flag} must be a positive integer")
    if config.oos_permutations is not None and config.oos_start is None and config.oos_fraction is None:
        raise ValueError("--oos_permutations needs --oos_start or --oos_fraction")
    if config.walk_forward_permutations is not None and config.walk_forward is None:
        raise ValueError("--walk_forward_permutations needs --walk_forward")
    if all(count is None for _flag, count in counts):
        if config.permutation_scheme is not None or config.permutation_seed is not None:
            raise ValueError(
                "--permutation_scheme and --permutation_seed need --permutations, --oos_permutations or --walk_forward_permutations"
            )
        return config
    scheme = DEFAULT_PERMUTATION_SCHEME if config.permutation_scheme is None else config.permutation_scheme
    if scheme not in PERMUTATION_SCHEMES:
        raise ValueError(f"--permutation_scheme must be one of {', '.join(PERMUTATION_SCHEMES)}, got: {scheme}")
    seed = DEFAULT_PERMUTATION_SEED if config.permutation_seed is None else config.permutation_seed
    if not _is_whole_number(seed) or seed < 0:
        raise ValueError("--permutation_seed must be a non-negative integer")
    return replace(config, permutation_scheme=scheme, permutation_seed=seed)


def selection_metric(config: RunConfig) -> str:
    return DEFAULT_SELECT_BY if config.select_by is None else config.select_by


def trade_floor(config: RunConfig) -> int:
    return DEFAULT_MIN_TRADES if config.min_trades is None else config.min_trades


def permuted_timeframe(low_timeframes: Iterable[str]) -> str:
    durations = [BAR_DURATIONS[low_timeframe] for low_timeframe in low_timeframes]
    dividing = [timeframe for timeframe in TIMEFRAMES if not any(duration % BAR_DURATIONS[timeframe] for duration in durations)]
    return max(dividing, key=BAR_DURATIONS.__getitem__)


def plan_sweep(config: RunConfig, asset_configs: dict[str, AssetConfig], load: Callable[[str], object]) -> Sweep:
    if not config.strategies:
        raise ValueError("--strategies is required")
    time_period_args(config.time_period)
    if config.operation not in OPERATIONS:
        raise ValueError(f"--operation must be one of {', '.join(OPERATIONS)}; got: {config.operation}")
    if config.target_fill not in TARGET_FILLS:
        raise ValueError(f"--target_fill must be one of {', '.join(TARGET_FILLS)}; got: {config.target_fill}")
    if config.intrabar not in INTRABAR_RULES:
        raise ValueError(f"--intrabar must be one of {', '.join(INTRABAR_RULES)}; got: {config.intrabar}")
    validate_calendar_filters(config.days, config.months)
    strategies = {name: load(name) for name in config.strategies}
    session_specs = parse_sessions(config.sessions)
    if config.session_exit and not session_specs:
        raise ValueError("--session_exit requires --sessions with a session window")
    validate_required_flags(strategies, session_specs)
    param_values = strategy_param_values(strategies, config.strategy_params)
    assets = list(dict.fromkeys(x.upper() for x in (csv_items(config.asset) or asset_configs.keys())))
    timeframes = list(dict.fromkeys(csv_items(config.high_timeframe) or DEFAULT_TIMEFRAMES))
    ratios = list(dict.fromkeys(risk_reward_ratios(config.risk_reward_ratio)))
    variants = {ratio: exit_mode_variants(config.exit_mode, ratio) for ratio in ratios}
    if not any(variants.values()):
        raise ValueError("No exit modes are compatible with the requested risk/reward ratios")
    variant_pairs = tuple((ratio, mode) for ratio in ratios for mode in variants[ratio])
    if not math.isfinite(config.capital) or config.capital <= 0:
        raise ValueError("--capital must be finite and positive")
    if config.max_trades is not None and config.max_trades < 1:
        raise ValueError("--max_trades must be a positive integer")
    validate_split_args(config.oos_start, config.oos_fraction)
    split_mode = config.oos_start is not None or config.oos_fraction is not None
    if split_mode and config.max_trades is not None:
        raise ValueError("--max_trades cannot be combined with a split")
    config = validate_permutation_args(config)
    walk_forward = walk_forward_months(config)
    permutation_test = config.permutations is not None
    if not split_mode and config.select_top is not None:
        raise ValueError("--select_top needs --oos_start or --oos_fraction")
    if not split_mode and not permutation_test and config.select_by is not None:
        raise ValueError("--select_by needs --oos_start, --oos_fraction or --permutations")
    if not split_mode and config.select_by is not None:
        validate_selection_args(config.select_by, DEFAULT_SELECT_TOP)
    if split_mode:
        config = replace(
            config,
            select_by=selection_metric(config),
            select_top=DEFAULT_SELECT_TOP if config.select_top is None else config.select_top,
        )
        validate_selection_args(config.select_by, config.select_top)
    bias_methods = parse_bias_methods(config.bias)
    if config.min_trades is not None:
        if not split_mode and not bias_methods and not permutation_test:
            raise ValueError("--min_trades needs --oos_start, --oos_fraction, --bias or --permutations")
        validate_min_trades(config.min_trades)
    elif split_mode:
        config = replace(config, min_trades=trade_floor(config))
    if config.trade_html is not None and (
        isinstance(config.trade_html, bool) or not isinstance(config.trade_html, int) or config.trade_html < 0
    ):
        raise ValueError("--trade_html must be a non-negative integer")
    for asset in assets:
        if asset not in asset_configs:
            raise ValueError(f"Unknown asset {asset}. Add it to config/assets.json")
    stop_distance_limits = stop_distance_limits_by_asset(config.stop_distance, assets)
    asset_variants = {
        asset: tuple((ratio, mode, limits) for ratio, mode in variant_pairs for limits in stop_distance_limits[asset]) for asset in assets
    }
    for timeframe in timeframes:
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Unknown timeframe {timeframe}. Add it to TIMEFRAMES in tester_framework/settings.py")
    low_timeframe_flags = list(dict.fromkeys(csv_items(config.low_timeframe)))
    strategy_high_low_timeframes = []
    for strategy_name, strategy in strategies.items():
        declared = getattr(strategy, "LOW_TIMEFRAME", None)
        if low_timeframe_flags and declared is None:
            raise ValueError(f"--low_timeframe: {strategy_name} does not declare LOW_TIMEFRAME")
        for timeframe in timeframes:
            for low_timeframe in low_timeframe_flags or [declared or timeframe]:
                if low_timeframe not in TIMEFRAMES:
                    raise ValueError(f"Unknown low timeframe {low_timeframe}. Add it to TIMEFRAMES in tester_framework/settings.py")
                for asset in assets:
                    if low_timeframe not in asset_configs[asset].bars_per_year:
                        raise ValueError(f"Missing bars_per_year for {asset} {low_timeframe}")
                source = "--low_timeframe" if low_timeframe_flags else f"{strategy_name} LOW_TIMEFRAME"
                low, high = BAR_DURATIONS[low_timeframe], BAR_DURATIONS[timeframe]
                if low > high:
                    raise ValueError(f"{source}: low timeframe {low_timeframe} must not exceed high timeframe {timeframe}")
                if high % low:
                    raise ValueError(f"{source}: low timeframe {low_timeframe} must divide high timeframe {timeframe} evenly")
                strategy_high_low_timeframes.append((strategy_name, strategy, timeframe, low_timeframe))
    if permutation_test or config.oos_permutations is not None or config.walk_forward_permutations is not None:
        permuted = permuted_timeframe(low_timeframe for *_, low_timeframe in strategy_high_low_timeframes)
        for asset in assets:
            if permuted not in asset_configs[asset].bars_per_year:
                raise ValueError(f"Missing bars_per_year for {asset} {permuted}, the permuted timeframe")
    combinations = {name: combination_count(values) for name, values in param_values.items()}
    asset_batch_count = sum(combinations[name] for name, *_ in strategy_high_low_timeframes) * len(session_specs or [None])
    task_count = sum(asset_batch_count * len(asset_variants[asset]) for asset in assets)
    validate_workers(config.workers)
    sizing_mode, sizing_text = config.sizing_flag()
    fallback = None if sizing_mode == SizingMode.QUANTITY else DEFAULT_SIZING_VALUE
    sizings = {asset: Sizing(sizing_mode, sizing_value_for(asset, sizing_mode, sizing_text, assets, fallback)) for asset in assets}
    if sizing_mode == SizingMode.QUANTITY:
        for asset, sizing in sizings.items():
            validate_quantity(asset, sizing.value, asset_configs[asset])
    if config.max_variants < 1:
        raise ValueError("--max_variants must be a positive integer")
    if task_count > config.max_variants:
        raise ValueError(f"{task_count} variants exceed --max_variants {config.max_variants}; pass a larger --max_variants to run them")
    return Sweep(
        config=config,
        strategies=strategies,
        session_specs=session_specs,
        assets=assets,
        timeframes=timeframes,
        strategy_high_low_timeframes=strategy_high_low_timeframes,
        strategy_params=expand_strategy_params(strategies, param_values),
        asset_variants=asset_variants,
        sizings=sizings,
        split_mode=split_mode,
        bias_methods=bias_methods,
        batch_count=asset_batch_count * len(assets),
        task_count=task_count,
        walk_forward=walk_forward,
    )


def sweep_tasks(
    sweep: Sweep,
    asset: str,
    asset_cfg: AssetConfig,
    low_timeframe: str,
    *,
    data_cache: tuple[str, str, tuple[str, ...]] | None,
    financing: FinancingSchedule | None,
    cutoff: int | None,
    bias: dict[str, dict[str, pd.DataFrame]],
    walk_forward: tuple[WindowBars, ...] = (),
) -> list[VariantBatchTask]:
    config = sweep.config
    tasks = []
    for strategy_name, strategy, timeframe in sweep.strategies_by_low_timeframe()[low_timeframe]:
        defaults = getattr(strategy, "PARAMS", {})
        for session, params in itertools.product(sweep.session_variants, sweep.strategy_params[strategy_name]):
            tasks.append(
                VariantBatchTask(
                    strategy=strategy_name,
                    data_cache=data_cache,
                    variants=sweep.asset_variants[asset],
                    asset=asset,
                    asset_cfg=asset_cfg,
                    financing=financing,
                    timeframe=timeframe,
                    low_timeframe=low_timeframe,
                    operation=config.operation,
                    sizing=sweep.sizings[asset],
                    capital=config.capital,
                    with_costs=config.with_costs,
                    time_period=config.time_period,
                    max_trades=config.max_trades,
                    trade_html=config.trade_html,
                    session=session,
                    days=config.days,
                    months=config.months,
                    session_exit=config.session_exit,
                    oos_cutoff=cutoff,
                    target_fill=config.target_fill,
                    intrabar=config.intrabar,
                    strategy_params=params,
                    params_label=params_label(defaults, params),
                    bias=bias.get(timeframe, {}),
                    min_trades=config.min_trades,
                    walk_forward=walk_forward,
                )
            )
    return tasks


@dataclass(frozen=True)
class BestScore:
    score: float
    unscored_profit: bool

    def including(self, score: float, total_return: float) -> BestScore:
        unscored_profit = self.unscored_profit or (math.isnan(score) and total_return > 0)
        return BestScore(score if _ranks_higher(score, self.score) else self.score, unscored_profit)


def _ranks_higher(score: float, best: float) -> bool:
    return (math.isnan(best) and not math.isnan(score)) or score > best


BestScores = dict[tuple[str, str], BestScore | None]


def best_scores(config: RunConfig, bars: Mapping[str, Mapping[str, pd.DataFrame]]) -> BestScores:
    asset_configs = load_assets()
    sweep = plan_sweep(config, asset_configs, load_strategy)
    metric = SELECT_BY[selection_metric(sweep.config)]
    min_trades = trade_floor(sweep.config)
    scores: BestScores = {(name, asset): None for name in sweep.strategies for asset in sweep.assets}
    for asset in sweep.assets:
        asset_cfg = asset_configs[asset]
        for low_timeframe in sweep.strategies_by_low_timeframe():
            data = engine_frame(bars[asset][low_timeframe])
            financing = load_financing(asset, asset_cfg, low_timeframe, data) if config.with_costs else None
            tasks = sweep_tasks(sweep, asset, asset_cfg, low_timeframe, data_cache=None, financing=financing, cutoff=None, bias={})
            for task in tasks:
                key = task["strategy"], asset
                strategy = sweep.strategies[task["strategy"]]
                for trades, score, total_return in search_variants(task, strategy, data, metric):
                    if trades >= min_trades:
                        best = scores[key] or BestScore(math.nan, False)
                        scores[key] = best.including(score, total_return)
    return scores
