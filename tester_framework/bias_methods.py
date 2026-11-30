from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .utils import csv_items


LONG, FLAT, SHORT = 1, 0, -1


def _close_ema50(bars: pd.DataFrame) -> np.ndarray:
    closes = bars["close"]
    return np.sign((closes - closes.ewm(span=50, adjust=False).mean()).to_numpy())


BIAS_METHODS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {"close_ema50": _close_ema50}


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


__all__ = ["BIAS_METHODS", "FLAT", "LONG", "SHORT", "parse_bias_methods"]
