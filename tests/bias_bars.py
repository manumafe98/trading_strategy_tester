from __future__ import annotations

import numpy as np
import pandas as pd


START = pd.Timestamp("2025-01-06")


def minute_bars(closes_by_bias_bar, minutes: int) -> pd.DataFrame:
    closes = np.repeat(np.asarray(closes_by_bias_bar, dtype=float), minutes)
    in_order = pd.date_range(START, periods=len(closes), freq="1min")
    index = in_order.where(np.arange(len(closes)) >= minutes, in_order - pd.Timedelta(days=1))
    return pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": 0.0}, index=index)


def end_of(bars: pd.DataFrame) -> pd.Timestamp:
    return bars.index[-1] + pd.Timedelta(minutes=1)
