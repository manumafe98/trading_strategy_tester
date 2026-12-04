from __future__ import annotations

import argparse
from dataclasses import dataclass

from .models import DEFAULT_SIZING_VALUE, IntrabarRule, SizingMode, TargetFill
from .settings import DEFAULT_MAX_VARIANTS


DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _calendar_values(value: str, names: tuple[str, ...], flag: str, offset: int = 0) -> tuple[int, ...]:
    aliases = {alias: index + offset for index, name in enumerate(names) for alias in (name.lower(), name[:3].lower())}
    values = []
    for item in str(value).split(","):
        key = item.strip().lower()
        if key not in aliases:
            raise argparse.ArgumentTypeError(f"{flag} contains unknown value: {item.strip() or '<empty>'}")
        if aliases[key] not in values:
            values.append(aliases[key])
    return tuple(values)


def days_arg(value: str) -> tuple[int, ...]:
    return _calendar_values(value, DAY_NAMES, "--days")


def months_arg(value: str) -> tuple[int, ...]:
    return _calendar_values(value, MONTH_NAMES, "--months", 1)


@dataclass(frozen=True)
class RunConfig:
    strategies: tuple[str, ...]
    asset: str | None
    high_timeframe: str | None
    sessions: str | None
    time_period: str
    operation: str
    risk_reward_ratio: str
    exit_mode: str
    risk: str | None
    capital: float
    with_costs: bool
    workers: int | None
    max_trades: int | None = None
    trade_html: int | None = None
    days: tuple[int, ...] = ()
    months: tuple[int, ...] = ()
    session_exit: bool = False
    oos_start: str | None = None
    oos_fraction: float | None = None
    select_by: str | None = None
    select_top: int | None = None
    min_trades: int | None = None
    target_fill: TargetFill = TargetFill.TICK_THROUGH
    intrabar: IntrabarRule = IntrabarRule.PATH
    strategy_params: str | None = None
    low_timeframe: str | None = None
    max_variants: int = DEFAULT_MAX_VARIANTS
    stop_distance: str | None = None
    bias: str | None = None
    permutations: int | None = None
    permutation_scheme: str | None = None
    permutation_seed: int | None = None
    oos_permutations: int | None = None
    walk_forward: str | None = None
    walk_forward_permutations: int | None = None
    leverage: str | None = None
    quantity: str | None = None

    def sizing_flag(self) -> tuple[SizingMode, str]:
        given = [(mode, text) for mode in SizingMode if (text := getattr(self, mode.value)) is not None]
        if len(given) > 1:
            raise ValueError(f"Pass one sizing flag, got {' and '.join(f'--{mode}' for mode, _ in given)}")
        return given[0] if given else (SizingMode.LEVERAGE, f"{DEFAULT_SIZING_VALUE:g}")
