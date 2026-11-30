from __future__ import annotations

import numpy as np
import pandas as pd

from .bias_methods import BIAS_METHODS
from .data import RESAMPLE_AGG, bar_closes, market_session_starts, resample_data, session_labels, session_offset
from .models import AssetConfig
from .settings import TIMEFRAMES


BIAS_TIMEFRAMES = {
    "1m": ("5m", "15m"),
    "2m": ("15m", "1h"),
    "5m": ("15m", "1h"),
    "10m": ("1h", "4h"),
    "15m": ("1h", "4h"),
    "30m": ("4h", "1d"),
    "1h": ("4h", "1d"),
    "1d": ("1w", "1mo"),
}
PERIOD_FREQUENCIES = {"1w": "W-SUN", "1mo": "M"}
ONE_DAY = pd.Timedelta(days=1)
FOUR_HOURS = pd.Timedelta(hours=4)
BARS_UNTIL_AVAILABLE = 50


def _four_hour_bars(bars: pd.DataFrame, asset_cfg: AssetConfig) -> pd.DataFrame:
    offset = session_offset(asset_cfg.session_start)
    local = bars.index.tz_localize("UTC").tz_convert(asset_cfg.session_timezone).tz_localize(None)
    resampled = bars.groupby((local - offset).floor(FOUR_HOURS)).agg(RESAMPLE_AGG)
    local_closes = resampled.index + offset + FOUR_HOURS
    closes = local_closes.tz_localize(
        asset_cfg.session_timezone, ambiguous=np.ones(len(local_closes), dtype=bool), nonexistent="shift_forward"
    )
    return resampled.set_axis(closes.tz_convert("UTC").tz_localize(None))


def _days_to_last_moment(asset_cfg: AssetConfig) -> pd.Timedelta:
    return ONE_DAY if session_offset(asset_cfg.session_start) else pd.Timedelta(0)


def _market_session_dates(times: pd.DatetimeIndex, asset_cfg: AssetConfig) -> pd.DatetimeIndex:
    labels = session_labels(times, asset_cfg.session_timezone, asset_cfg.session_start)
    return labels + _days_to_last_moment(asset_cfg)


def _market_session_openings(dates: pd.DatetimeIndex, asset_cfg: AssetConfig) -> pd.DatetimeIndex:
    return market_session_starts(dates - _days_to_last_moment(asset_cfg), asset_cfg)


def _calendar_bars(bars: pd.DataFrame, frequency: str, asset_cfg: AssetConfig) -> pd.DataFrame:
    periods = _market_session_dates(bars.index, asset_cfg).to_period(frequency)
    resampled = bars.groupby(periods).agg(RESAMPLE_AGG)
    return resampled.set_axis(_market_session_openings((resampled.index + 1).start_time, asset_cfg))


def _bars_at_closes(bars: pd.DataFrame, bias_timeframe: str, asset_cfg: AssetConfig) -> pd.DataFrame:
    if bias_timeframe == "4h":
        return _four_hour_bars(bars, asset_cfg)
    if bias_timeframe in PERIOD_FREQUENCIES:
        return _calendar_bars(bars, PERIOD_FREQUENCIES[bias_timeframe], asset_cfg)
    resampled = resample_data(bars, TIMEFRAMES[bias_timeframe], asset_cfg)
    return resampled.set_axis(bar_closes(resampled.index, bias_timeframe, asset_cfg))


def bias_bars(bars: pd.DataFrame, bias_timeframe: str, asset_cfg: AssetConfig, end: pd.Timestamp) -> pd.DataFrame:
    at_closes = _bars_at_closes(bars[["open", "high", "low", "close", "volume"]], bias_timeframe, asset_cfg)
    return at_closes[at_closes.index <= end]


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
