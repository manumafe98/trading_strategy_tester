from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tester_framework.bias_methods import FLAT, LONG, SHORT
from tester_framework.bias_values import bias_at, bias_values

START = pd.Timestamp("2025-01-06")


def minute_bars(closes_by_bias_bar, minutes: int) -> pd.DataFrame:
    closes = np.repeat(np.asarray(closes_by_bias_bar, dtype=float), minutes)
    index = pd.date_range(START, periods=len(closes), freq="1min")
    return pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": 0.0}, index=index)


def end_of(bars: pd.DataFrame) -> pd.Timestamp:
    return bars.index[-1] + pd.Timedelta(minutes=1)


def close_ema50(bars, asset_cfg, bias_timeframe="5m", end=None) -> pd.Series:
    return bias_values(bars, bias_timeframe, ("close_ema50",), asset_cfg, end or end_of(bars))["close_ema50"]


@pytest.mark.parametrize(("last_close", "bias"), [(150.0, LONG), (50.0, SHORT), (100.0, FLAT)])
def test_close_ema50_compares_the_close_with_an_ema_started_at_the_first_close(test_asset_cfg, last_close, bias):
    values = close_ema50(minute_bars([100.0] * 49 + [last_close], 5), test_asset_cfg)

    assert values.tolist() == [bias]


@pytest.mark.parametrize(("last_close", "bias"), [(107.17, SHORT), (107.19, LONG)])
def test_close_ema50_matches_the_hand_computed_ema_of_107_18_at_bar_50(test_asset_cfg, last_close, bias):
    values = close_ema50(minute_bars([151.0] + [100.0] * 49 + [last_close], 5), test_asset_cfg)

    assert values.tolist() == [SHORT, bias]


@pytest.mark.parametrize(("bias_timeframe", "minutes"), [("5m", 5), ("15m", 15), ("1h", 60)])
def test_bias_is_unavailable_until_fifty_bias_bars_have_closed(test_asset_cfg, bias_timeframe, minutes):
    bars = minute_bars([100.0] * 50, minutes)
    closes_at = START + pd.Timedelta(minutes=50 * minutes)

    assert close_ema50(bars.iloc[:-minutes], test_asset_cfg, bias_timeframe).empty
    assert close_ema50(bars, test_asset_cfg, bias_timeframe).index.tolist() == [closes_at]


def test_a_bar_closes_at_its_scheduled_end_even_when_its_last_minutes_are_missing(test_asset_cfg):
    bars = minute_bars([100.0] * 50, 5).iloc[:-3]
    closes_at = START + pd.Timedelta(minutes=250)

    assert close_ema50(bars, test_asset_cfg, end=closes_at).index.tolist() == [closes_at]
    assert close_ema50(bars, test_asset_cfg, end=closes_at - pd.Timedelta(minutes=1)).empty


def test_empty_spans_are_not_bias_bars(test_asset_cfg):
    bars = minute_bars([100.0] * 51, 5)
    with_gap = bars.drop(bars.index[50:55])

    assert close_ema50(with_gap, test_asset_cfg).index.tolist() == [START + pd.Timedelta(minutes=255)]


def test_a_time_reads_the_last_bias_bar_closed_at_or_before_it(test_asset_cfg):
    values = bias_values(
        bars := minute_bars([100.0] * 49 + [150.0, 50.0], 5), "5m", ("close_ema50",), test_asset_cfg, end_of(bars)
    )
    first_close, second_close = values.index
    minute = pd.Timedelta(minutes=1)
    times = pd.DatetimeIndex(
        [first_close - minute, first_close, first_close + minute, second_close - minute, second_close, second_close + minute]
    )

    read = bias_at(values, "close_ema50", times)

    np.testing.assert_array_equal(read, [np.nan, LONG, LONG, LONG, SHORT, SHORT])


def random_minutes(count: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 1_000 + np.cumsum(rng.integers(-4, 5, count)) * 0.25
    return pd.DataFrame(
        {"open": closes, "high": closes + 1, "low": closes - 1, "close": closes, "volume": 0.0},
        index=pd.date_range(START, periods=count, freq="1min"),
    )


@pytest.mark.parametrize("bias_timeframe", ["5m", "15m", "1h"])
def test_cutting_the_bars_inside_an_open_bias_bar_changes_no_earlier_value(test_asset_cfg, bias_timeframe):
    bars = random_minutes(6_000)
    full = close_ema50(bars, test_asset_cfg, bias_timeframe)
    assert {LONG, SHORT} <= set(full)
    for cut in np.random.default_rng(1).integers(3_100, 6_000, 10):
        kept = bars.iloc[:cut]
        pd.testing.assert_series_equal(
            close_ema50(kept, test_asset_cfg, bias_timeframe), full[full.index <= end_of(kept)], check_freq=False
        )
