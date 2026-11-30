from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .utils import csv_items


LONG, FLAT, SHORT = 1, 0, -1
RSI_LENGTH = 14
PREVIOUS_RANGE = "previous_range"


def _ema(values: pd.Series, length: int) -> pd.Series:
    return values.ewm(span=length, adjust=False).mean()


def _close_ema50(bars: pd.DataFrame) -> np.ndarray:
    closes = bars["close"]
    return np.sign((closes - _ema(closes, 50)).to_numpy())


def _ema_stack(bars: pd.DataFrame) -> np.ndarray:
    fast, middle, slow = (_ema(bars["close"], length) for length in (9, 21, 50))
    return np.select([(fast > middle) & (middle > slow), (fast < middle) & (middle < slow)], [LONG, SHORT], FLAT)


def _wilder_average(changes: pd.Series) -> pd.Series:
    seeded = changes.where(np.arange(len(changes)) > RSI_LENGTH, changes.rolling(RSI_LENGTH).mean())
    return seeded.ewm(alpha=1 / RSI_LENGTH, adjust=False).mean().fillna(0.0)


def _rsi50(bars: pd.DataFrame) -> np.ndarray:
    changes = bars["close"].diff()
    average_gain = _wilder_average(changes.clip(lower=0))
    average_loss = _wilder_average(-changes.clip(upper=0))
    return np.sign((average_gain - average_loss).to_numpy())


def _macd_hist(bars: pd.DataFrame) -> np.ndarray:
    closes = bars["close"]
    macd = _ema(closes, 12) - _ema(closes, 26)
    return np.sign((macd - _ema(macd, 9)).to_numpy())


def _previous_range(bars: pd.DataFrame) -> np.ndarray:
    closes = bars["close"]
    return np.select([closes > bars["previous_high"], closes < bars["previous_low"]], [LONG, SHORT], FLAT)


def _majority(*votes: np.ndarray) -> np.ndarray:
    return np.sign(np.sum(votes, axis=0))


def _vote(bars: pd.DataFrame) -> np.ndarray:
    ema_and_rsi = _majority(_close_ema50(bars), _ema_stack(bars), _rsi50(bars))
    return _majority(ema_and_rsi, _macd_hist(bars), _previous_range(bars))


BIAS_METHODS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "close_ema50": _close_ema50,
    "ema_stack": _ema_stack,
    "rsi50": _rsi50,
    "macd_hist": _macd_hist,
    PREVIOUS_RANGE: _previous_range,
    "vote": _vote,
}


def parse_bias_methods(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    methods: dict[str, None] = {}
    for item in csv_items(value):
        methods.update(dict.fromkeys(BIAS_METHODS if item == "all" else (item,)))
    unknown = [method for method in methods if method not in BIAS_METHODS]
    if unknown or not methods:
        raise ValueError(f"--bias must use {', '.join(BIAS_METHODS)}, or all; got: {', '.join(unknown) or value}")
    return tuple(methods)


__all__ = ["BIAS_METHODS", "FLAT", "LONG", "PREVIOUS_RANGE", "SHORT", "parse_bias_methods"]
