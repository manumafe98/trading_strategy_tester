from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .data import ASK_COLUMNS, ASK_ESTIMATED, session_labels, session_offset
from .models import AssetConfig
from .sessions import MINUTES_PER_DAY, local_index
from .utils import decimal_places


__all__ = ["PERMUTATION_SCHEMES", "permuted_bars"]

PRICES = ["open", "high", "low", "close"]


def _free_swap_groups(span: pd.DataFrame, _asset_cfg: AssetConfig) -> tuple[np.ndarray, np.ndarray]:
    same_group = np.zeros(len(span) - 1, dtype="int64")
    return same_group, same_group


def _time_of_day_swap_groups(span: pd.DataFrame, asset_cfg: AssetConfig) -> tuple[np.ndarray, np.ndarray]:
    labels = session_labels(span.index, asset_cfg.session_timezone, asset_cfg.session_start)
    local = local_index(span.index, asset_cfg.session_timezone).tz_localize(None)
    market_session_minutes = ((local - session_offset(asset_cfg.session_start) - labels) // pd.Timedelta(minutes=1)).to_numpy()[1:]
    break_market_sessions = (np.diff(labels.to_numpy()) // np.timedelta64(1, "D")).astype("int64")
    gap_groups = np.where(break_market_sessions > 0, MINUTES_PER_DAY + break_market_sessions, market_session_minutes)
    return market_session_minutes, gap_groups


PERMUTATION_SCHEMES = {"time_of_day": _time_of_day_swap_groups, "free": _free_swap_groups}


def _rng(seed: int, asset: str, number: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(asset.encode()), number])


def _order_within(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    order = np.arange(len(groups))
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        order[members] = rng.permutation(members)
    return order


def _with_roll_gaps_fixed(gap_groups: np.ndarray, span: pd.DataFrame) -> np.ndarray:
    if "contract" not in span:
        return gap_groups
    contracts = span["contract"].to_numpy()
    rolls = np.flatnonzero(contracts[1:] != contracts[:-1])
    fixed = gap_groups.copy()
    fixed[rolls] = gap_groups.max(initial=-1) + 1 + np.arange(len(rolls))
    return fixed


def permuted_bars(
    bars: pd.DataFrame,
    asset_cfg: AssetConfig,
    *,
    start: int,
    end: int,
    scheme: str,
    seed: int,
    asset: str,
    number: int,
) -> pd.DataFrame:
    if scheme not in PERMUTATION_SCHEMES:
        raise ValueError(f"Permutation scheme must be one of {', '.join(PERMUTATION_SCHEMES)}, got: {scheme}")
    swap_groups = PERMUTATION_SCHEMES[scheme]
    span = bars.iloc[start:end]
    logs = np.log(span[PRICES].to_numpy())
    moves = logs[1:, 1:] - logs[1:, :1]
    gaps = logs[1:, 0] - logs[:-1, 3]
    move_groups, gap_groups = swap_groups(span, asset_cfg)
    gap_groups = _with_roll_gaps_fixed(gap_groups, span)
    rng = _rng(seed, asset, number)
    move_order = _order_within(move_groups, rng)
    gap_order = _order_within(gap_groups, rng)
    moves = moves[move_order]
    gaps = gaps[gap_order]
    closes = logs[0, 3] + np.cumsum(gaps + moves[:, 2])
    opens = closes - moves[:, 2]
    joined = np.column_stack([opens, opens + moves[:, 0], opens + moves[:, 1], closes])
    prices = np.exp(joined)
    shuffled = span.iloc[1:]
    permuted = bars.copy()
    permuted.iloc[start + 1:end, _locations(bars, PRICES)] = _on_tick(prices, asset_cfg.tick_size)
    if set(ASK_COLUMNS) <= set(bars.columns):
        relative_spreads = shuffled[ASK_COLUMNS].to_numpy() / shuffled[PRICES].to_numpy()
        permuted.iloc[start + 1:end, _locations(bars, ASK_COLUMNS)] = _on_tick(prices * relative_spreads[move_order], asset_cfg.tick_size)
    carried = [column for column in ("volume", ASK_ESTIMATED) if column in bars]
    permuted.iloc[start + 1:end, _locations(bars, carried)] = shuffled[carried].to_numpy()[move_order]
    return permuted


def _locations(bars: pd.DataFrame, columns: list[str]) -> list[int]:
    return [bars.columns.get_loc(column) for column in columns]


def _on_tick(prices: np.ndarray, tick_size: float) -> np.ndarray:
    return np.round(np.round(prices / tick_size) * tick_size, decimal_places(tick_size))
