from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tester_framework.bias_methods import FLAT, LONG, SHORT
from tester_framework.bias_values import bias_at, bias_values
from tester_framework.settings import load_assets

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


@pytest.mark.parametrize(("bias_timeframe", "minutes"), [("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240), ("1d", 1440)])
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


FIVE_MINUTES = pd.Timedelta(minutes=5)


def traded_bars(asset: str, start, end) -> pd.DataFrame:
    index = pd.date_range(start, end, freq="5min", inclusive="left")
    if asset != "BTCUSDT":
        local = index.tz_localize("UTC").tz_convert("America/New_York")
        opens_at = 17 if asset == "EURUSD" else 18
        weekday, hour = local.dayofweek, local.hour
        closed = (weekday == 5) | ((weekday == 4) & (hour >= 17)) | ((weekday == 6) & (hour < opens_at))
        index = index[~(closed | ((hour >= 17) & (hour < opens_at)))]
    return pd.DataFrame({"open": 100.0, "high": 200.0, "low": 50.0, "close": 100.0, "volume": 0.0}, index=index)


def asset_bias(asset: str, bias_timeframe: str, bars: pd.DataFrame, end) -> pd.Series:
    return close_ema50(bars, load_assets()[asset], bias_timeframe, pd.Timestamp(end))


@pytest.mark.parametrize(
    ("asset", "utc_hours_by_day"),
    [
        ("BTCUSDT", {"2025-03-07": [0, 4, 8, 12, 16, 20], "2025-03-11": [0, 4, 8, 12, 16, 20]}),
        ("EURUSD", {"2025-03-06": [2, 6, 10, 14, 18, 22], "2025-03-11": [1, 5, 9, 13, 17, 21]}),
        ("MNQ", {"2025-03-06": [3, 7, 11, 15, 19, 23], "2025-03-11": [2, 6, 10, 14, 18, 22]}),
        ("EURUSD", {"2024-10-31": [1, 5, 9, 13, 17, 21], "2024-11-05": [2, 6, 10, 14, 18, 22]}),
        ("MNQ", {"2024-10-31": [2, 6, 10, 14, 18, 22], "2024-11-05": [3, 7, 11, 15, 19, 23]}),
    ],
)
def test_4h_bars_start_at_the_market_session_start_on_both_sides_of_a_clock_change(asset, utc_hours_by_day):
    first_day, last_day = utc_hours_by_day
    start, end = pd.Timestamp(first_day) - pd.Timedelta(days=18), pd.Timestamp(last_day) + pd.Timedelta(days=1)
    closes = asset_bias(asset, "4h", traded_bars(asset, start, end), end).index

    for day, hours in utc_hours_by_day.items():
        assert closes[closes.normalize() == day].hour.tolist() == hours


@pytest.mark.parametrize(
    ("asset", "utc_hour_by_day"),
    [
        ("BTCUSDT", {"2025-03-07": 0, "2025-03-11": 0}),
        ("EURUSD", {"2025-03-07": 22, "2025-03-11": 21}),
        ("MNQ", {"2025-03-07": 23, "2025-03-11": 22}),
        ("EURUSD", {"2024-10-31": 21, "2024-11-05": 22}),
        ("MNQ", {"2024-10-31": 22, "2024-11-05": 23}),
    ],
)
def test_1d_bars_start_at_the_market_session_start_on_both_sides_of_a_clock_change(asset, utc_hour_by_day):
    first_day, last_day = utc_hour_by_day
    start, end = pd.Timestamp(first_day) - pd.Timedelta(days=90), pd.Timestamp(last_day) + pd.Timedelta(days=1)
    closes = asset_bias(asset, "1d", traded_bars(asset, start, end), end).index

    for day, hour in utc_hour_by_day.items():
        assert closes[closes.normalize() == day].hour.tolist() == [hour]


@pytest.mark.parametrize(
    ("asset", "bias_timeframe", "start", "close", "next_close"),
    [
        ("BTCUSDT", "4h", "2025-02-18", "2025-03-11 00:00", "2025-03-11 04:00"),
        ("EURUSD", "4h", "2025-02-18", "2025-03-07 02:00", "2025-03-07 06:00"),
        ("EURUSD", "4h", "2025-02-18", "2025-03-11 01:00", "2025-03-11 05:00"),
        ("MNQ", "4h", "2025-02-18", "2025-03-11 02:00", "2025-03-11 06:00"),
        ("BTCUSDT", "1d", "2024-12-01", "2025-03-11 00:00", "2025-03-12 00:00"),
        ("EURUSD", "1d", "2024-12-01", "2025-03-06 22:00", "2025-03-07 22:00"),
        ("EURUSD", "1d", "2024-12-01", "2025-03-11 21:00", "2025-03-12 21:00"),
    ],
)
def test_a_signal_around_a_session_aligned_close_reads_the_last_closed_bar(asset, bias_timeframe, start, close, next_close):
    close, next_close = pd.Timestamp(close), pd.Timestamp(next_close)
    bars = traded_bars(asset, start, next_close)
    bars.loc[close - FIVE_MINUTES, "close"] = 150.0
    bars.loc[close:, "close"] = 50.0
    values = bias_values(bars, bias_timeframe, ("close_ema50",), load_assets()[asset], next_close)
    around = [close - FIVE_MINUTES, close, close + FIVE_MINUTES, next_close - FIVE_MINUTES, next_close, next_close + FIVE_MINUTES]

    read = bias_at(values, "close_ema50", pd.DatetimeIndex(around))

    np.testing.assert_array_equal(read, [FLAT, LONG, LONG, LONG, SHORT, SHORT])


@pytest.mark.parametrize(("bias_timeframe", "start"), [("4h", "2025-02-18"), ("1d", "2024-12-01")])
def test_a_session_aligned_bar_closes_at_its_scheduled_end_after_the_market_has_halted(bias_timeframe, start):
    halt, close = pd.Timestamp("2025-03-11 21:00"), pd.Timestamp("2025-03-11 22:00")
    bars = traded_bars("MNQ", start, halt)

    assert asset_bias("MNQ", bias_timeframe, bars, close).index[-1] == close
    assert asset_bias("MNQ", bias_timeframe, bars, close - FIVE_MINUTES).index[-1] < halt


@pytest.mark.parametrize("bias_timeframe", ["4h", "1d"])
def test_bars_after_the_end_change_no_session_aligned_value(bias_timeframe):
    bars = traded_bars("EURUSD", "2025-01-01", "2025-06-01")
    bars["close"] = 100.0 + np.arange(len(bars)) % 7
    end = pd.Timestamp("2025-05-01 12:00")

    pd.testing.assert_series_equal(
        asset_bias("EURUSD", bias_timeframe, bars, end), asset_bias("EURUSD", bias_timeframe, bars[bars.index < end], end), check_freq=False
    )


@pytest.mark.parametrize(
    ("asset", "day", "utc_hours"),
    [("MNQ", "2025-03-09", [3, 7, 10, 14, 18, 22]), ("EURUSD", "2024-11-03", [1, 5, 10, 14, 18, 22])],
)
def test_4h_bars_follow_the_local_clock_when_a_clock_change_hits_their_boundary(asset, day, utc_hours):
    end = pd.Timestamp(day) + pd.Timedelta(days=1)
    bars = traded_bars("BTCUSDT", end - pd.Timedelta(days=20), end)

    closes = asset_bias(asset, "4h", bars, end).index

    assert closes[closes.normalize() == day].hour.tolist() == utc_hours


@pytest.mark.parametrize(("bias_timeframe", "minutes"), [("4h", 240), ("1d", 1440)])
def test_indicators_do_not_restart_at_a_roll(test_asset_cfg, bias_timeframe, minutes):
    bars = minute_bars([100.0] * 50 + [200.0], minutes)
    bars["contract"] = np.where(bars["close"] == 100.0, "MNQH5", "MNQM5")

    assert close_ema50(bars, test_asset_cfg, bias_timeframe).tolist() == [FLAT, LONG]


@pytest.mark.parametrize("asset", ["BTCUSDT", "EURUSD", "MNQ"])
@pytest.mark.parametrize(("bias_timeframe", "end"), [("4h", "2025-03-28"), ("1d", "2025-06-28")])
def test_cutting_the_bars_inside_an_open_session_aligned_bar_changes_no_earlier_value(asset, bias_timeframe, end):
    bars = traded_bars(asset, "2025-02-11", end)
    bars["close"] = 1_000 + np.cumsum(np.random.default_rng(0).integers(-4, 5, len(bars))) * 0.25
    full = asset_bias(asset, bias_timeframe, bars, end)
    assert {LONG, SHORT} <= set(full)
    for cut in np.random.default_rng(1).integers(len(bars) * 2 // 3, len(bars), 10):
        kept = bars.iloc[:cut]
        cut_end = kept.index[-1] + FIVE_MINUTES
        pd.testing.assert_series_equal(
            asset_bias(asset, bias_timeframe, kept, cut_end), full[full.index <= cut_end], check_freq=False
        )


def hourly_bars(asset: str, start, end) -> pd.DataFrame:
    bars = traded_bars(asset, start, end)
    return bars[bars.index.minute == 0].copy()


def last_closes(asset: str, bias_timeframe: str, start, end, count: int) -> list[str]:
    closes = asset_bias(asset, bias_timeframe, hourly_bars(asset, start, end), end).index
    return [f"{close:%a %Y-%m-%d %H:%M}" for close in closes[-count:]]


@pytest.mark.parametrize(
    ("asset", "end", "closes"),
    [
        ("MNQ", "2025-03-16 22:00", ["Sun 2025-03-02 23:00", "Sun 2025-03-09 22:00", "Sun 2025-03-16 22:00"]),
        ("MNQ", "2024-11-10 23:00", ["Sun 2024-10-27 22:00", "Sun 2024-11-03 23:00", "Sun 2024-11-10 23:00"]),
        ("EURUSD", "2025-03-16 21:00", ["Sun 2025-03-02 22:00", "Sun 2025-03-09 21:00", "Sun 2025-03-16 21:00"]),
        ("BTCUSDT", "2025-03-17 00:00", ["Mon 2025-03-03 00:00", "Mon 2025-03-10 00:00", "Mon 2025-03-17 00:00"]),
    ],
)
def test_1w_bars_close_where_the_market_session_dated_monday_starts_across_a_clock_change(asset, end, closes):
    start = pd.Timestamp(end) - pd.Timedelta(weeks=56)

    assert last_closes(asset, "1w", start, end, 3) == closes


@pytest.mark.parametrize(
    ("asset", "end", "closes"),
    [
        ("MNQ", "2024-12-31 23:00", ["Mon 2024-09-30 22:00", "Thu 2024-10-31 22:00", "Sat 2024-11-30 23:00", "Tue 2024-12-31 23:00"]),
        ("MNQ", "2025-03-31 22:00", ["Fri 2025-01-31 23:00", "Fri 2025-02-28 23:00", "Mon 2025-03-31 22:00"]),
        ("EURUSD", "2025-03-31 21:00", ["Fri 2025-01-31 22:00", "Fri 2025-02-28 22:00", "Mon 2025-03-31 21:00"]),
        ("BTCUSDT", "2024-04-01 00:00", ["Thu 2024-02-01 00:00", "Fri 2024-03-01 00:00", "Mon 2024-04-01 00:00"]),
    ],
)
def test_1mo_bars_close_where_the_market_session_dated_the_1st_starts_across_a_clock_change(asset, end, closes):
    start = pd.Timestamp(end) - pd.DateOffset(months=56)

    assert last_closes(asset, "1mo", start, end, len(closes)) == closes


@pytest.mark.parametrize(
    ("asset", "session_opening", "bias_timeframe", "close", "next_close"),
    [
        ("MNQ", "2025-03-02 23:00", "1w", "2025-03-02 23:00", "2025-03-09 22:00"),
        ("EURUSD", "2025-03-09 21:00", "1w", "2025-03-09 21:00", "2025-03-16 21:00"),
        ("BTCUSDT", "2025-03-10 00:00", "1w", "2025-03-10 00:00", "2025-03-17 00:00"),
        ("MNQ", "2025-03-31 22:00", "1mo", "2025-03-31 22:00", "2025-04-30 22:00"),
        ("MNQ", "2024-12-01 23:00", "1mo", "2024-11-30 23:00", "2024-12-31 23:00"),
        ("EURUSD", "2024-10-31 21:00", "1mo", "2024-10-31 21:00", "2024-11-30 22:00"),
        ("BTCUSDT", "2025-04-01 00:00", "1mo", "2025-04-01 00:00", "2025-05-01 00:00"),
    ],
)
def test_the_bar_opening_a_market_session_and_the_one_before_it_fall_in_different_weeks_or_months(
    asset, session_opening, bias_timeframe, close, next_close
):
    close, next_close = pd.Timestamp(close), pd.Timestamp(next_close)
    bars = hourly_bars(asset, close - pd.DateOffset(months=56), pd.Timestamp(session_opening) + pd.Timedelta(hours=1))
    assert bars.index[-1] == pd.Timestamp(session_opening)
    bars.iloc[-2, bars.columns.get_loc("close")] = 150.0
    bars.iloc[-1, bars.columns.get_loc("close")] = 50.0
    values = bias_values(bars, bias_timeframe, ("close_ema50",), load_assets()[asset], next_close)
    around = [close - FIVE_MINUTES, close, close + FIVE_MINUTES, next_close - FIVE_MINUTES, next_close, next_close + FIVE_MINUTES]

    read = bias_at(values, "close_ema50", pd.DatetimeIndex(around))

    np.testing.assert_array_equal(read, [FLAT, LONG, LONG, LONG, SHORT, SHORT])


def test_a_week_closes_at_its_scheduled_end_after_the_market_has_stopped_on_friday():
    bars = hourly_bars("MNQ", "2024-01-01", "2025-03-07 22:00")

    assert asset_bias("MNQ", "1w", bars, "2025-03-09 21:59").index[-1] == pd.Timestamp("2025-03-02 23:00")
    assert asset_bias("MNQ", "1w", bars, "2025-03-09 22:00").index[-1] == pd.Timestamp("2025-03-09 22:00")


@pytest.mark.parametrize(
    ("bias_timeframe", "after_49", "after_50"), [("1w", "2024-12-09", "2024-12-16"), ("1mo", "2028-02-01", "2028-03-01")]
)
def test_1w_and_1mo_bias_is_unavailable_until_fifty_bias_bars_have_closed(bias_timeframe, after_49, after_50):
    bars = hourly_bars("BTCUSDT", "2024-01-01", after_50)

    assert asset_bias("BTCUSDT", bias_timeframe, bars, after_49).empty
    assert asset_bias("BTCUSDT", bias_timeframe, bars, after_50).index.tolist() == [pd.Timestamp(after_50)]


@pytest.mark.parametrize("asset", ["BTCUSDT", "EURUSD", "MNQ"])
@pytest.mark.parametrize(("bias_timeframe", "start"), [("1w", "2023-06-01"), ("1mo", "2018-06-01")])
def test_cutting_the_bars_inside_an_open_week_or_month_changes_no_earlier_value(asset, bias_timeframe, start):
    end = pd.Timestamp("2025-06-28")
    bars = hourly_bars(asset, start, end)
    bars["close"] = 1_000 + np.cumsum(np.random.default_rng(0).integers(-4, 5, len(bars))) * 0.25
    full = asset_bias(asset, bias_timeframe, bars, end)
    assert {LONG, SHORT} <= set(full)
    for cut in np.random.default_rng(1).integers(len(bars) * 4 // 5, len(bars), 10):
        kept = bars.iloc[:cut]
        cut_end = kept.index[-1] + pd.Timedelta(hours=1)
        pd.testing.assert_series_equal(
            asset_bias(asset, bias_timeframe, kept, cut_end), full[full.index <= cut_end], check_freq=False
        )
