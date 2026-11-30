from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tester_framework.bias_methods import BIAS_METHODS, FLAT, LONG, SHORT
from tester_framework.bias_values import bias_values

START = pd.Timestamp("2025-01-06")


def minute_bars(closes_by_bias_bar, minutes: int) -> pd.DataFrame:
    closes = np.repeat(np.asarray(closes_by_bias_bar, dtype=float), minutes)
    in_order = pd.date_range(START, periods=len(closes), freq="1min")
    index = in_order.where(np.arange(len(closes)) >= minutes, in_order - pd.Timedelta(days=1))
    return pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": 0.0}, index=index)


def end_of(bars: pd.DataFrame) -> pd.Timestamp:
    return bars.index[-1] + pd.Timedelta(minutes=1)


def bias_after(closes_by_bias_bar, method: str, asset_cfg) -> list[int]:
    bars = minute_bars(closes_by_bias_bar, 5)
    return bias_values(bars, "5m", (method,), asset_cfg, end_of(bars))[method].tolist()


@pytest.mark.parametrize(
    ("first_close", "last_close", "bias"),
    [
        (151.0, 103.97, SHORT),
        (151.0, 103.98, FLAT),
        (151.0, 225.07, FLAT),
        (151.0, 225.09, LONG),
        (49.0, 96.03, LONG),
        (49.0, 96.02, FLAT),
        (49.0, -25.07, FLAT),
        (49.0, -25.09, SHORT),
    ],
)
def test_ema_stack_matches_hand_computed_crossings_of_emas_started_at_the_first_close(test_asset_cfg, first_close, last_close, bias):
    assert bias_after([first_close] + [100.0] * 49 + [last_close], "ema_stack", test_asset_cfg)[-1] == bias


@pytest.mark.parametrize(
    "closes",
    [
        pytest.param([1024.0] * 48 + [1079.0, 985.0], id="ema 9 and 21 both 1025, 50 below"),
        pytest.param([100.0] * 48 + [45.0, 139.0], id="ema 9 and 21 both 99, 50 above"),
        pytest.param([1024.0] * 48 + [1585.0, 536.0], id="ema 21 and 50 both 1026, 9 below"),
        pytest.param([100.0] * 48 + [-461.0, 588.0], id="ema 21 and 50 both 98, 9 above"),
    ],
)
def test_ema_stack_is_flat_when_two_emas_are_equal(test_asset_cfg, closes):
    assert bias_after(closes, "ema_stack", test_asset_cfg) == [FLAT]


@pytest.mark.parametrize(("last_drop", "bias"), [(1.046, LONG), (1.047, SHORT)])
def test_rsi50_matches_hand_computed_wilder_averages_started_from_the_mean_of_14_changes(test_asset_cfg, last_drop, bias):
    assert bias_after([100.0] + [114.0] * 48 + [114.0 - last_drop], "rsi50", test_asset_cfg) == [bias]


@pytest.mark.parametrize(
    ("closes", "bias"),
    [
        pytest.param(np.arange(100.0, 150.0), LONG, id="no losses"),
        pytest.param(np.arange(150.0, 100.0, -1.0), SHORT, id="no gains"),
        pytest.param([1.2345] * 50, FLAT, id="no changes"),
        pytest.param([100.0, 101.0] * 7 + [100.0] * 36, FLAT, id="equal gains and losses"),
    ],
)
def test_rsi50_without_losses_gains_changes_or_a_difference_between_them(test_asset_cfg, closes, bias):
    assert bias_after(closes, "rsi50", test_asset_cfg) == [bias]


@pytest.mark.parametrize(
    ("closes", "bias"),
    [
        ([100.0] * 48 + [200.0, 42.80], LONG),
        ([100.0] * 48 + [200.0, 42.79], SHORT),
        ([151.0] + [100.0] * 49 + [92.46], LONG),
        ([151.0] + [100.0] * 49 + [92.45], SHORT),
        ([1.2345] * 50, FLAT),
    ],
)
def test_macd_hist_matches_hand_computed_crossings_of_emas_started_at_the_first_close(test_asset_cfg, closes, bias):
    assert bias_after(closes, "macd_hist", test_asset_cfg)[-1] == bias


@pytest.mark.parametrize(("bias_timeframe", "minutes"), [("5m", 5), ("15m", 15), ("1h", 60)])
def test_all_methods_become_available_at_the_same_bar(test_asset_cfg, bias_timeframe, minutes):
    bars = minute_bars(np.arange(100.0, 150.0) ** 2, minutes)

    def values(kept):
        return bias_values(kept, bias_timeframe, tuple(BIAS_METHODS), test_asset_cfg, end_of(kept))

    assert values(bars.iloc[:-minutes]).empty
    assert values(bars).index.tolist() == [end_of(bars)]
    assert set(values(bars).iloc[0]) == {LONG}


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("method", BIAS_METHODS)
@pytest.mark.parametrize("bias_bars", [1, 14, 15, 49])
def test_history_too_short_for_a_method_leaves_it_unavailable(test_asset_cfg, method, bias_bars):
    assert bias_after([100.0] * bias_bars, method, test_asset_cfg) == []
