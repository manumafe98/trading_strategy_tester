from __future__ import annotations

import numpy as np
import pandas as pd

from .bias_methods import BIAS_METHODS
from .data import bar_closes, resample_data
from .models import AssetConfig
from .settings import TIMEFRAMES


BIAS_TIMEFRAMES = {"1m": ("5m", "15m"), "2m": ("15m", "1h"), "5m": ("15m", "1h")}
BARS_UNTIL_AVAILABLE = 50


def bias_bars(bars: pd.DataFrame, bias_timeframe: str, asset_cfg: AssetConfig, end: pd.Timestamp) -> pd.DataFrame:
    resampled = resample_data(bars[["open", "high", "low", "close", "volume"]], TIMEFRAMES[bias_timeframe], asset_cfg)
    closes = bar_closes(resampled.index, bias_timeframe, asset_cfg)
    return resampled.set_axis(closes)[closes <= end]


def bias_values(
    bars: pd.DataFrame, bias_timeframe: str, methods: tuple[str, ...], asset_cfg: AssetConfig, end: pd.Timestamp
) -> pd.DataFrame:
    closed = bias_bars(bars, bias_timeframe, asset_cfg, end)
    values = pd.DataFrame({method: BIAS_METHODS[method](closed) for method in methods}, index=closed.index, dtype="int8")
    return values.iloc[BARS_UNTIL_AVAILABLE - 1 :]


def bias_at(values: pd.DataFrame, method: str, times: pd.DatetimeIndex) -> np.ndarray:
    last_closed = values.index.searchsorted(times, side="right") - 1
    return np.r_[values[method].to_numpy(dtype=float), np.nan][last_closed]


def bias_available(values: pd.DataFrame, times: pd.DatetimeIndex) -> np.ndarray:
    return values.index.searchsorted(times, side="right") > 0


__all__ = ["BIAS_TIMEFRAMES", "bias_at", "bias_available", "bias_values"]
