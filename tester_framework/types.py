from __future__ import annotations

from dataclasses import dataclass
from typing import NotRequired, TypedDict

import pandas as pd

from .financing import FinancingSchedule
from .models import AssetConfig, IntrabarRule, Sizing, StopDistanceLimits, TargetFill
from .sessions import SessionSpec
from .walk_forward import WindowBars


class VariantBatchTask(TypedDict):
    strategy: str
    data_cache: tuple[str, str, tuple[str, ...]] | None
    variants: tuple[tuple[float, str, StopDistanceLimits | None], ...]
    asset: str
    asset_cfg: AssetConfig
    financing: FinancingSchedule | None
    timeframe: str
    low_timeframe: str
    operation: str
    sizing: Sizing
    capital: float
    with_costs: bool
    time_period: str
    max_trades: int | None
    trade_html: int | None
    session: SessionSpec | None
    days: tuple[int, ...]
    months: tuple[int, ...]
    session_exit: bool
    oos_cutoff: int | None
    target_fill: TargetFill
    intrabar: IntrabarRule
    strategy_params: dict[str, object]
    params_label: str
    bias: NotRequired[dict[str, pd.DataFrame]]
    min_trades: int | None
    walk_forward: NotRequired[tuple[WindowBars, ...]]


@dataclass(frozen=True)
class OutOfSampleScore:
    trades: int
    score: float
    total_return: float
