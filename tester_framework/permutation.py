from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .models import AssetConfig
from .utils import decimal_places


__all__ = ["PERMUTATION_SCHEMES", "permuted_bars"]

PRICES = ["open", "high", "low", "close"]


def _free_swap_groups(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    same_group = np.zeros(len(bars), dtype="int64")
    return same_group, same_group


PERMUTATION_SCHEMES = {"free": _free_swap_groups}


def _rng(seed: int, asset: str, number: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(asset.encode()), number])


def _order_within(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    order = np.arange(len(groups))
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        order[members] = rng.permutation(members)
    return order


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
    move_groups, gap_groups = swap_groups(span.iloc[1:])
    rng = _rng(seed, asset, number)
    move_order = _order_within(move_groups, rng)
    gap_order = _order_within(gap_groups, rng)
    moves = moves[move_order]
    gaps = gaps[gap_order]
    closes = logs[0, 3] + np.cumsum(gaps + moves[:, 2])
    opens = closes - moves[:, 2]
    joined = np.column_stack([opens, opens + moves[:, 0], opens + moves[:, 1], closes])
    permuted = bars.copy()
    permuted.iloc[start + 1:end, [bars.columns.get_loc(column) for column in PRICES]] = _on_tick(np.exp(joined), asset_cfg.tick_size)
    permuted.iloc[start + 1:end, bars.columns.get_loc("volume")] = span["volume"].to_numpy()[1:][move_order]
    return permuted


def _on_tick(prices: np.ndarray, tick_size: float) -> np.ndarray:
    return np.round(np.round(prices / tick_size) * tick_size, decimal_places(tick_size))
