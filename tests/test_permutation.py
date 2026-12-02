from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tester_framework.permutation import permuted_bars


BAR_COUNT = 60


def real_bars(tick_size: float) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, BAR_COUNT)))
    opens = np.r_[100.0, closes[:-1]] * np.exp(rng.normal(0, 0.002, BAR_COUNT))
    highs = np.maximum(opens, closes) * np.exp(rng.uniform(0, 0.005, BAR_COUNT))
    lows = np.minimum(opens, closes) * np.exp(-rng.uniform(0, 0.005, BAR_COUNT))
    places = len(f"{tick_size:.10f}".rstrip("0").split(".")[1])
    prices = {
        name: np.round(np.round(values / tick_size) * tick_size, places)
        for name, values in {"open": opens, "high": highs, "low": lows, "close": closes}.items()
    }
    return pd.DataFrame(
        {**prices, "volume": np.arange(1, BAR_COUNT + 1, dtype="float64") * 10},
        index=pd.date_range("2025-01-06", periods=BAR_COUNT, freq="h"),
    )


@pytest.fixture
def fine_tick_cfg(test_asset_cfg):
    return replace(test_asset_cfg, tick_size=1e-9)


def bar_moves(bars: pd.DataFrame) -> np.ndarray:
    logs = np.log(bars[["open", "high", "low", "close"]].to_numpy())
    return logs[:, 1:] - logs[:, :1]


def gaps(bars: pd.DataFrame) -> np.ndarray:
    return np.log(bars["open"].to_numpy()[1:]) - np.log(bars["close"].to_numpy()[:-1])


def permute(bars, asset_cfg, *, start=0, end=BAR_COUNT, scheme="free", seed=0, asset="ES", number=1):
    return permuted_bars(bars, asset_cfg, start=start, end=end, scheme=scheme, seed=seed, asset=asset, number=number)


def sorted_rows(values: np.ndarray) -> np.ndarray:
    return values[np.lexsort(values.T[::-1])] if values.ndim == 2 else np.sort(values)


def test_permutation_keeps_the_multiset_of_bar_moves_and_gaps_and_the_first_and_last_price(fine_tick_cfg):
    bars = real_bars(0.01)

    permuted = permute(bars, fine_tick_cfg)

    assert not np.allclose(permuted["close"], bars["close"])
    np.testing.assert_allclose(sorted_rows(bar_moves(permuted)), sorted_rows(bar_moves(bars)), atol=1e-7)
    np.testing.assert_allclose(sorted_rows(gaps(permuted)), sorted_rows(gaps(bars)), atol=1e-7)
    assert permuted["open"].iloc[0] == bars["open"].iloc[0]
    assert permuted["close"].iloc[-1] == pytest.approx(bars["close"].iloc[-1], rel=1e-9)


def test_permuted_prices_are_on_the_tick_and_high_and_low_bound_open_and_close(test_asset_cfg):
    cfg = replace(test_asset_cfg, tick_size=0.25)
    bars = real_bars(0.25)

    permuted = permute(bars, cfg)

    prices = permuted[["open", "high", "low", "close"]].to_numpy()
    np.testing.assert_array_equal(prices / 0.25, np.round(prices / 0.25))
    assert (permuted["high"] >= permuted[["open", "close"]].max(axis=1)).all()
    assert (permuted["low"] <= permuted[["open", "close"]].min(axis=1)).all()


def test_volume_moves_with_its_bar_prices(fine_tick_cfg):
    bars = real_bars(0.01)

    permuted = permute(bars, fine_tick_cfg)

    real_move_by_volume = dict(zip(bars["volume"], bar_moves(bars)))
    assert not permuted["volume"].equals(bars["volume"])
    assert sorted(permuted["volume"]) == sorted(bars["volume"])
    for volume, move in zip(permuted["volume"], bar_moves(permuted)):
        np.testing.assert_allclose(move, real_move_by_volume[volume], atol=1e-7)


def test_bars_outside_the_span_and_its_first_bar_are_the_real_ones(test_asset_cfg):
    bars = real_bars(0.1)

    permuted = permute(bars, test_asset_cfg, start=10, end=40)

    pd.testing.assert_frame_equal(permuted.iloc[:11], bars.iloc[:11])
    pd.testing.assert_frame_equal(permuted.iloc[40:], bars.iloc[40:])
    assert not permuted.iloc[11:40].equals(bars.iloc[11:40])


def test_same_seed_asset_and_number_give_the_same_bars_and_any_other_gives_different_bars(test_asset_cfg):
    bars = real_bars(0.1)
    chosen = {"seed": 3, "asset": "ES", "number": 5}

    first = permute(bars, test_asset_cfg, **chosen)

    pd.testing.assert_frame_equal(permute(bars, test_asset_cfg, **chosen), first)
    for other in ({"seed": 4}, {"asset": "NQ"}, {"number": 6}):
        assert not permute(bars, test_asset_cfg, **{**chosen, **other}).equals(first)


def test_unknown_permutation_scheme_is_rejected(test_asset_cfg):
    with pytest.raises(ValueError, match="free"):
        permute(real_bars(0.1), test_asset_cfg, scheme="day_blocks")


def futures_bars() -> pd.DataFrame:
    bars = real_bars(0.01)
    contracts = np.repeat(["ESH5", "ESM5", "ESU5"], [20, 25, 15])
    roll_jump = np.where(contracts == "ESH5", 1.0, np.where(contracts == "ESM5", 1.05, 0.97))
    bars[["open", "high", "low", "close"]] = bars[["open", "high", "low", "close"]].mul(roll_jump, axis=0)
    return bars.assign(contract=contracts)


def test_futures_contracts_and_roll_gaps_stay_at_their_real_bars(fine_tick_cfg):
    bars = futures_bars()

    permuted = permute(bars, fine_tick_cfg)

    pd.testing.assert_series_equal(permuted["contract"], bars["contract"])
    np.testing.assert_allclose(gaps(permuted)[[19, 44]], gaps(bars)[[19, 44]], atol=1e-7)
    assert not np.allclose(gaps(permuted), gaps(bars))


def fx_bars() -> pd.DataFrame:
    bars = (real_bars(0.00001) / 100).round(5)
    rng = np.random.default_rng(11)
    spreads = np.exp(rng.uniform(0.00005, 0.0005, BAR_COUNT))
    asks = {
        f"ask_{price}": np.round(np.ceil(bars[price] * spreads / 0.00001) * 0.00001, 5)
        for price in ("open", "high", "low", "close")
    }
    return bars.assign(volume=np.arange(1, BAR_COUNT + 1) * 10.0, **asks, ask_estimated=np.arange(BAR_COUNT) % 3 == 0).astype(float)


def relative_spreads(bars: pd.DataFrame) -> np.ndarray:
    prices = ["open", "high", "low", "close"]
    return bars[[f"ask_{price}" for price in prices]].to_numpy() / bars[prices].to_numpy()


def test_a_bar_keeps_its_relative_ask_spread_and_ask_source_with_ask_at_or_above_bid_on_the_tick(test_asset_cfg):
    cfg = replace(test_asset_cfg, tick_size=0.00001)
    bars = fx_bars()

    permuted = permute(bars, cfg)

    asks = permuted[["ask_open", "ask_high", "ask_low", "ask_close"]].to_numpy()
    np.testing.assert_allclose(asks / 0.00001, np.round(asks / 0.00001), rtol=0, atol=1e-6)
    assert (asks >= permuted[["open", "high", "low", "close"]].to_numpy()).all()
    real_by_volume = bars.set_index("volume")
    for volume, spread, estimated in zip(permuted["volume"], relative_spreads(permuted), permuted["ask_estimated"]):
        np.testing.assert_allclose(spread, relative_spreads(real_by_volume.loc[[volume]].reset_index())[0], atol=3e-5)
        assert estimated == real_by_volume.loc[volume, "ask_estimated"]


def test_contracts_and_ask_prices_leave_the_bid_permutation_as_it_is_without_them(fine_tick_cfg):
    ohlcv = ["open", "high", "low", "close", "volume"]
    one_contract = real_bars(0.01).assign(contract="ESH5")
    fx = fx_bars()

    pd.testing.assert_frame_equal(permute(one_contract, fine_tick_cfg)[ohlcv], permute(one_contract[ohlcv], fine_tick_cfg))
    pd.testing.assert_frame_equal(permute(fx, fine_tick_cfg)[ohlcv], permute(fx[ohlcv], fine_tick_cfg))


SESSION_HOURS = (18, 19, 20, 21, 22, 23)


@pytest.fixture
def new_york_cfg(fine_tick_cfg):
    return replace(fine_tick_cfg, session_timezone="America/New_York", session_start="18:00")


def session_bars(first_day: str, last_day: str) -> pd.DataFrame:
    days = pd.bdate_range(first_day, last_day) - pd.Timedelta(days=1)
    local = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in SESSION_HOURS]).tz_localize("America/New_York")
    template = real_bars(0.01)
    repeats = -(-len(local) // BAR_COUNT)
    bars = pd.concat([template] * repeats).iloc[: len(local)]
    bars.index = local.tz_convert("UTC").tz_localize(None)
    return bars.assign(volume=np.arange(1, len(local) + 1, dtype="float64"))


def local_hours(bars: pd.DataFrame) -> np.ndarray:
    return bars.index.tz_localize("UTC").tz_convert("America/New_York").hour.to_numpy()


def test_time_of_day_keeps_each_bar_at_its_session_local_time_across_a_daylight_saving_change(new_york_cfg):
    bars = session_bars("2025-03-03", "2025-03-14")

    permuted = permute(bars, new_york_cfg, end=len(bars), scheme="time_of_day")

    real_hour_by_volume = dict(zip(bars["volume"], local_hours(bars)))
    assert not permuted["volume"].equals(bars["volume"])
    assert [real_hour_by_volume[volume] for volume in permuted["volume"]] == list(local_hours(bars))
    for hour in SESSION_HOURS:
        at_hour = local_hours(bars) == hour
        np.testing.assert_allclose(
            sorted_rows(bar_moves(permuted)[at_hour]), sorted_rows(bar_moves(bars)[at_hour]), atol=1e-7
        )


def test_time_of_day_swaps_a_weekend_gap_only_with_gaps_after_a_similar_break(new_york_cfg):
    bars = session_bars("2025-01-06", "2025-02-28")
    after_weekend = (local_hours(bars)[1:] == 18) & (bars.index[1:].tz_localize("UTC").tz_convert("America/New_York").dayofweek == 6)

    permuted = permute(bars, new_york_cfg, end=len(bars), scheme="time_of_day")

    assert not np.allclose(gaps(permuted)[after_weekend], gaps(bars)[after_weekend])
    np.testing.assert_allclose(np.sort(gaps(permuted)[after_weekend]), np.sort(gaps(bars)[after_weekend]), atol=1e-7)


def test_time_of_day_on_business_days_swaps_weekend_gaps_only_with_weekend_gaps(fine_tick_cfg):
    bars = real_bars(0.1).set_axis(pd.bdate_range("2025-01-06", periods=BAR_COUNT))
    after_weekend = bars.index[1:].dayofweek == 0

    permuted = permute(bars, fine_tick_cfg, scheme="time_of_day")

    assert not np.allclose(gaps(permuted)[after_weekend], gaps(bars)[after_weekend])
    np.testing.assert_allclose(np.sort(gaps(permuted)[after_weekend]), np.sort(gaps(bars)[after_weekend]), atol=1e-7)
    np.testing.assert_allclose(np.sort(gaps(permuted)[~after_weekend]), np.sort(gaps(bars)[~after_weekend]), atol=1e-7)
