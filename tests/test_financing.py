from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from tester_framework.backtest import run_backtest
from tester_framework.costs import DataSpread, Financing, Swap
from tester_framework.data import load_financing
from tester_framework.financing import FinancingSchedule
from tester_framework.models import ExitReason, Sizing, SizingMode
from tester_framework.sessions import parse_sessions
from tests.asset_costs import fixed_costs


@pytest.fixture
def funding_cfg(test_asset_cfg):
    return replace(test_asset_cfg, costs=replace(fixed_costs(), financing=Financing.FUNDING))


@pytest.fixture
def swap_cfg(test_asset_cfg):
    return replace(test_asset_cfg, costs=replace(fixed_costs(), financing=Swap("EUR", "USD", 1.0)))


def _bars(bars):
    index = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{time}") for time in bars])
    return pd.DataFrame(list(bars.values()), index=index, columns=["open", "high", "low", "close"], dtype=float)


def _flat_hours(*hours):
    return _bars({f"02 {hour:02d}:00": [100.0] * 4 for hour in hours})


def _schedule(*events):
    times, long_rates, short_rates = zip(*events)
    return FinancingSchedule(pd.DatetimeIndex([pd.Timestamp(f"2025-01-{time}") for time in times]), long_rates, short_rates)


def _run(data, signal, cfg, schedule, **overrides):
    kwargs = dict(
        strategy="test", asset="TEST", timeframe="1h", risk_reward_ratio=1, exit_mode="fixed", operation="all",
        sizing=Sizing(SizingMode.RISK, 1), capital=10000, with_costs=True, asset_cfg=cfg, financing=schedule,
    )
    return run_backtest(data, pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0, **signal}]), **(kwargs | overrides))


def _financing(*args, **overrides):
    _, (trade,) = _run(*args, **overrides)
    return trade["financing"]


@pytest.mark.parametrize(
    ("side", "stop", "long_rate", "short_rate", "financing"),
    [
        ("long", 99.0, 0.01, -0.02, 100.0),
        ("short", 101.0, 0.01, -0.02, -200.0),
        ("long", 99.0, -0.01, 0.02, -100.0),
        ("short", 101.0, -0.01, 0.02, 200.0),
    ],
)
def test_each_side_pays_its_own_positive_rate_and_receives_a_negative_one(funding_cfg, side, stop, long_rate, short_rate, financing):
    data = _flat_hours(7, 8, 9, 10)
    schedule = _schedule(("02 09:00", long_rate, short_rate))

    _, (trade,) = _run(data, {"side": side, "stop": stop}, funding_cfg, schedule)

    assert (trade["qty"], trade["gross_pnl"]) == (100.0, 0.0)
    assert trade["financing"] == pytest.approx(financing)
    assert trade["net_pnl"] == pytest.approx(-financing)
    assert (trade["realized_r"], trade["net_realized_r"]) == (0.0, pytest.approx(-financing / 100))


@pytest.mark.parametrize(
    ("event", "financing"),
    [("02 07:59", 0.0), ("02 08:00", 0.0), ("02 08:01", 100.0)],
)
@pytest.mark.parametrize("entry", [{}, {"entry": 100.0}])
def test_entry_at_the_next_open_or_at_a_bar_close_must_fill_strictly_before_the_event(funding_cfg, entry, event, financing):
    data = _flat_hours(7, 8, 9, 10)

    assert _financing(data, entry, funding_cfg, _schedule((event, 0.01, 0.0))) == pytest.approx(financing)


def test_stop_entry_counts_as_filled_at_its_bar_start(funding_cfg):
    data = _bars({"02 08:00": [99.5, 100.5, 99.5, 100.0], "02 09:00": [100.0] * 4})
    schedule = _schedule(("02 08:00", 0.01, 0.0), ("02 08:30", 0.02, 0.0))

    assert _financing(data, {"stop_entry": 100.0, "stop": 99.0}, funding_cfg, schedule) == pytest.approx(0.02 * 99.5 * 100)


def test_close_entry_before_missing_bars_pays_an_event_between_its_close_and_the_next_bar(funding_cfg):
    data = _flat_hours(7, 10, 11)
    schedule = _schedule(("02 08:00", 0.01, 0.0), ("02 09:00", 0.02, 0.0))

    assert _financing(data, {"entry": 100.0}, funding_cfg, schedule) == pytest.approx(200.0)


@pytest.mark.parametrize(
    ("exit_bar", "reason"),
    [
        ([100.0, 100.0, 98.5, 99.0], ExitReason.STOP),
        ([98.5, 98.6, 98.0, 98.5], ExitReason.STOP),
        ([100.0, 101.5, 100.0, 101.0], ExitReason.TARGET),
        ([101.5, 101.5, 101.0, 101.0], ExitReason.TARGET),
    ],
)
def test_exit_inside_a_bar_counts_as_at_that_bar_start(funding_cfg, exit_bar, reason):
    data = _bars({"02 07:00": [100.0] * 4, "02 08:00": [100.0] * 4, "02 09:00": exit_bar, "02 10:00": [100.0] * 4})

    _, (at_start,) = _run(data, {}, funding_cfg, _schedule(("02 09:00", 0.01, 0.0)))
    later = _financing(data, {}, funding_cfg, _schedule(("02 09:01", 0.01, 0.0)))

    assert (at_start["exit_reason"], at_start["exit_i"]) == (reason, 2)
    assert at_start["financing"] == pytest.approx(exit_bar[0])
    assert later == 0.0


@pytest.mark.parametrize("reason", [ExitReason.SESSION, ExitReason.ROLL, ExitReason.END])
@pytest.mark.parametrize(("event", "financing"), [("02 16:59", 100.0), ("02 17:00", 0.0)])
def test_exit_at_a_bar_close_includes_events_strictly_before_the_close(funding_cfg, reason, event, financing):
    data = _bars({f"0{day} {hour}:00": [100.0] * 4 for day, hour in ((2, 14), (2, 15), (2, 16), (3, 15))})
    if reason == ExitReason.END:
        data = data.iloc[:3]
    if reason == ExitReason.ROLL:
        data["contract"] = ["FUTZ4"] * 3 + ["FUTH5"]
    session_exit = parse_sessions("ny=10:00-12:00")[0] if reason == ExitReason.SESSION else None

    _, (trade,) = _run(data, {}, funding_cfg, _schedule((event, 0.01, 0.0)), session_exit=session_exit)

    assert (trade["exit_reason"], trade["exit_i"]) == (reason, 2)
    assert trade["financing"] == pytest.approx(financing)


@pytest.mark.parametrize(
    ("event", "price"),
    [("02 09:00", 102.0), ("02 09:59", 102.0), ("02 10:00", 101.0), ("02 12:59", 101.0), ("02 13:00", 100.5), ("02 13:01", 100.5)],
)
def test_event_price_is_the_open_of_its_bar_or_the_last_close_before_it(funding_cfg, event, price):
    data = _bars({
        "02 07:00": [100.0] * 4, "02 08:00": [100.0] * 4, "02 09:00": [102.0, 102.0, 101.0, 101.0],
        "02 13:00": [100.5] * 4, "02 14:00": [100.0] * 4,
    })

    financing = _financing(data, {"stop": 90.0}, funding_cfg, _schedule((event, 0.01, 0.0)))

    assert financing == pytest.approx(0.01 * price * 10)


@pytest.mark.parametrize(("side", "stop", "financing"), [("long", 99.0, 100.0), ("short", 101.0, -100.0)])
def test_financing_of_a_bid_ask_asset_uses_bid_prices(funding_cfg, side, stop, financing):
    cfg = replace(funding_cfg, costs=replace(funding_cfg.costs, spread=DataSpread.BID_ASK))
    data = _flat_hours(7, 8, 9, 10)
    data = data.assign(**{f"ask_{column}": data[column] + 0.5 for column in data})

    _, (trade,) = _run(data, {"side": side, "stop": stop}, cfg, _schedule(("02 09:00", 0.01, -0.01)))

    assert (trade["spread"], trade["financing"]) == (pytest.approx(50.0), pytest.approx(financing))
    assert trade["net_pnl"] == pytest.approx(-50.0 - financing)


def test_partial_exit_reduces_later_charges_and_each_exit_records_the_financing_of_its_own_size(funding_cfg):
    data = _bars({
        "02 07:00": [100.0] * 4, "02 08:00": [100.0] * 4, "02 09:00": [100.0, 101.1, 100.0, 100.0], "02 10:00": [100.0] * 4,
        "02 11:00": [100.0] * 4,
    })
    schedule = _schedule(("02 09:00", 0.01, 0.0), ("02 09:30", 0.02, 0.0), ("02 10:00", 0.04, 0.0))

    _, (trade,) = _run(data, {}, funding_cfg, schedule, exit_mode="partial", risk_reward_ratio=3)

    target, end = trade["exits"]
    assert [(fill["exit_reason"], fill["qty"]) for fill in (target, end)] == [(ExitReason.TARGET, 33.0), (ExitReason.END, 67.0)]
    assert target["financing"] == pytest.approx(33.0)
    assert end["financing"] == pytest.approx(67.0 + 134.0 + 268.0)
    assert trade["financing"] == pytest.approx(502.0)
    assert (target["net_pnl"], end["net_pnl"], trade["net_pnl"]) == pytest.approx((0.0, -469.0, -469.0))


@pytest.mark.parametrize("point_value", [1.0, 10.0])
def test_financing_scales_with_the_point_value(funding_cfg, point_value):
    cfg = replace(funding_cfg, point_value=point_value)

    financing = _financing(_flat_hours(7, 8, 9, 10), {}, cfg, _schedule(("02 09:00", 0.01, 0.0)), capital=10000 * point_value)

    assert financing == pytest.approx(100.0 * point_value)


@pytest.mark.parametrize(
    ("event", "cutoff", "in_sample_return", "oos_return"),
    [("02 09:00", 2, 0.0, -1.0), ("02 09:00", 3, -1.0, 0.0), ("02 09:59", 3, -1.0, 0.0), ("02 10:00", 3, 0.0, -1.0)],
)
def test_net_equity_accrues_financing_while_the_trade_is_open(funding_cfg, event, cutoff, in_sample_return, oos_return):
    metrics, (trade,) = _run(_flat_hours(7, 8, 9, 10, 11), {}, funding_cfg, _schedule((event, 0.01, 0.0)), oos_cutoff=cutoff)

    assert trade["exit_i"] == 4
    assert (metrics["Net"]["Return"], metrics["OOS Net"]["Return"]) == (in_sample_return, oos_return)
    assert (metrics["Gross"]["Return"], metrics["OOS Gross"]["Return"]) == (0.0, 0.0)


def test_received_financing_that_is_paid_back_shows_as_net_drawdown(funding_cfg):
    schedule = _schedule(("02 09:00", -0.01, 0.0), ("02 10:00", 0.01, 0.0))

    metrics, (trade,) = _run(_flat_hours(7, 8, 9, 10, 11), {}, funding_cfg, schedule)

    assert (trade["financing"], metrics["Net"]["Return"], metrics["Net"]["Max DD"]) == (0.0, 0.0, 0.99)


def test_net_equity_of_a_partly_closed_trade_accrues_financing_on_the_size_still_open(funding_cfg):
    data = _bars({
        "02 07:00": [100.0] * 4, "02 08:00": [100.0] * 4, "02 09:00": [100.0, 101.1, 100.0, 100.0], "02 10:00": [100.0] * 4,
        "02 11:00": [100.0] * 4,
    })
    schedule = _schedule(("02 09:00", 0.01, 0.0), ("02 09:30", 0.02, 0.0), ("02 11:00", 0.04, 0.0))

    metrics, _ = _run(data, {}, funding_cfg, schedule, exit_mode="partial", risk_reward_ratio=3, oos_cutoff=3)

    assert (metrics["Gross"]["Return"], metrics["Net"]["Return"]) == (0.33, -2.01)


def test_run_without_costs_has_no_financing(funding_cfg, test_asset_cfg):
    data = _flat_hours(7, 8, 9, 10)
    schedule = _schedule(("02 09:00", 0.01, 0.0))

    metrics, trades = _run(data, {}, funding_cfg, schedule, with_costs=False)
    unfinanced_metrics, unfinanced_trades = _run(data, {}, test_asset_cfg, None, with_costs=False)

    assert (trades[0]["financing"], trades[0]["net_pnl"]) == (0.0, 0.0)
    assert (metrics["Net"]["Return"], metrics["Net"]["Max DD"]) == (0.0, 0.0)
    assert trades == unfinanced_trades


def test_run_with_costs_stops_when_a_funding_asset_has_no_schedule(funding_cfg):
    with pytest.raises(ValueError, match="TEST 1h: costs financing funding needs a financing schedule"):
        _run(_flat_hours(7, 8, 9), {}, funding_cfg, None)


def test_run_with_costs_stops_when_a_swap_asset_has_no_schedule(swap_cfg):
    with pytest.raises(ValueError, match="TEST 1h: costs financing Swap.* needs a financing schedule"):
        _run(_flat_hours(7, 8, 9), {}, swap_cfg, None)


def test_asset_without_financing_ignores_a_schedule(test_asset_cfg):
    assert _financing(_flat_hours(7, 8, 9, 10), {}, test_asset_cfg, _schedule(("02 09:00", 0.01, 0.0))) == 0.0


def _daily_new_york_bars(*starts):
    return pd.DataFrame([[100.0] * 4] * len(starts), index=pd.DatetimeIndex(starts), columns=["open", "high", "low", "close"])


@pytest.fixture
def new_york_funding_cfg(funding_cfg):
    return replace(funding_cfg, session_timezone="America/New_York", session_start="17:00")


@pytest.mark.parametrize(("event", "financing"), [("2025-03-09 20:59", 100.0), ("2025-03-09 21:00", 0.0)])
def test_daily_bar_closes_at_the_next_session_start_across_a_daylight_saving_change(new_york_funding_cfg, event, financing):
    data = _daily_new_york_bars("2025-03-06 22:00", "2025-03-07 22:00", "2025-03-08 22:00")
    schedule = FinancingSchedule(pd.DatetimeIndex([event]), [0.01], [0.0])

    assert _financing(data, {}, new_york_funding_cfg, schedule, timeframe="1d") == pytest.approx(financing)


def test_daily_close_entry_fills_at_the_next_session_start_across_a_daylight_saving_change(new_york_funding_cfg):
    data = _daily_new_york_bars("2025-03-08 22:00", "2025-03-09 21:00")
    schedule = FinancingSchedule(pd.DatetimeIndex(["2025-03-09 21:00", "2025-03-09 21:30"]), [0.01, 0.02], [0.0, 0.0])

    assert _financing(data, {"entry": 100.0}, new_york_funding_cfg, schedule, timeframe="1d") == pytest.approx(200.0)


@pytest.mark.parametrize(
    ("times", "long_rates", "short_rates"),
    [
        (["2025-01-02", "2025-01-01"], [0.0, 0.0], [0.0, 0.0]),
        (["2025-01-01", "2025-01-01"], [0.0, 0.0], [0.0, 0.0]),
        (["2025-01-01"], [0.0, 0.0], [0.0]),
        (["2025-01-01"], [0.0], [float("nan")]),
        (["2025-01-01"], [float("inf")], [0.0]),
    ],
)
def test_financing_schedule_rejects_unordered_times_and_unusable_rates(times, long_rates, short_rates):
    with pytest.raises(ValueError, match="Financing schedule"):
        FinancingSchedule(pd.DatetimeIndex(times), long_rates, short_rates)


@pytest.fixture
def write_funding(tmp_path):
    def write(records, columns=("timestamp", "rate")):
        folder = tmp_path / "crypto" / "TEST" / "funding"
        folder.mkdir(parents=True)
        lines = [",".join(columns), *(f"{time},{rate}" for time, rate in records)]
        (folder / "TEST-FUNDING.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return tmp_path

    return write


def _records(start, end, skip=()):
    times = pd.date_range(start, end, freq="8h")
    return [(time.strftime("%Y-%m-%dT%H:%M:%S.000Z"), 0.0001) for time in times if time.strftime("%d %H") not in skip]


def _hours(start, end):
    index = pd.date_range(start, end, freq="h")
    return pd.DataFrame([[100.0] * 4] * len(index), index=index, columns=["open", "high", "low", "close"])


def test_funding_file_gives_longs_the_recorded_rate_and_shorts_its_reverse(write_funding, funding_cfg):
    folder = write_funding([("2025-01-02T00:00:00.000Z", 0.0001), ("2025-01-02T08:00:00.000Z", -0.0003)])

    schedule = load_financing("TEST", funding_cfg, "1h", _hours("2025-01-02", "2025-01-02 10:00"), data_dir=folder)

    assert list(schedule.times) == [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-02 08:00")]
    assert (list(schedule.long_rates), list(schedule.short_rates)) == ([0.0001, -0.0003], [-0.0001, 0.0003])


def test_funding_schedule_keeps_only_the_records_inside_the_data(write_funding, funding_cfg):
    folder = write_funding(_records("2025-01-01", "2025-01-05"))

    schedule = load_financing("TEST", funding_cfg, "1h", _hours("2025-01-02 01:00", "2025-01-02 16:00"), data_dir=folder)

    assert list(schedule.times) == [pd.Timestamp("2025-01-02 08:00"), pd.Timestamp("2025-01-02 16:00")]


def test_asset_without_financing_reads_no_funding_file(tmp_path, test_asset_cfg):
    assert load_financing("TEST", test_asset_cfg, "1h", _hours("2025-01-02", "2025-01-03"), data_dir=tmp_path) is None


@pytest.mark.parametrize(
    ("records", "missing"),
    [
        (_records("2025-01-01", "2025-01-06", skip=("03 08",)), "2025-01-03"),
        (_records("2025-01-01", "2025-01-06", skip=("02 16", "03 00", "04 16")), "2025-01-02, 2025-01-03, 2025-01-04"),
        (_records("2025-01-03", "2025-01-06"), "2025-01-02"),
        (_records("2025-01-01", "2025-01-04"), "2025-01-04"),
        (_records("2024-12-01", "2025-01-01"), "2025-01-02, 2025-01-03, 2025-01-04"),
        (_records("2025-02-01", "2025-02-02"), "2025-01-02, 2025-01-03, 2025-01-04"),
        ([], "2025-01-02, 2025-01-03, 2025-01-04"),
        (_records("2025-01-01", "2025-01-03") + _records("2025-01-03 08:01", "2025-01-06"), "2025-01-03"),
    ],
)
def test_run_stops_with_the_dates_its_funding_rates_do_not_cover(write_funding, funding_cfg, records, missing):
    with pytest.raises(ValueError, match=f"TEST 1h: missing funding rates on {missing}$"):
        load_financing("TEST", funding_cfg, "1h", _hours("2025-01-02", "2025-01-04 23:00"), data_dir=write_funding(records))


def test_funding_steps_of_eight_hours_or_less_up_to_the_last_close_cover_the_data(write_funding, funding_cfg):
    folder = write_funding(_records("2025-01-02 08:00", "2025-01-04 16:00"))

    schedule = load_financing("TEST", funding_cfg, "1h", _hours("2025-01-02", "2025-01-04 23:00"), data_dir=folder)

    assert len(schedule.times) == 8


def test_missing_funding_outside_the_data_is_ignored(write_funding, funding_cfg):
    folder = write_funding(_records("2024-12-01", "2025-01-31", skip=("01 08", "05 08", "06 00")))

    schedule = load_financing("TEST", funding_cfg, "1h", _hours("2025-01-02", "2025-01-04 23:00"), data_dir=folder)

    assert len(schedule.times) == 9


def test_missing_funding_file_names_the_asset_and_the_folder(tmp_path, funding_cfg):
    with pytest.raises(FileNotFoundError, match="No funding CSV for TEST under"):
        load_financing("TEST", funding_cfg, "1h", _hours("2025-01-02", "2025-01-03"), data_dir=tmp_path)


@pytest.mark.parametrize(
    ("records", "columns", "message"),
    [
        ([("2025-01-02T00:00:00.000Z", 0.1)], ("timestamp", "value"), "missing columns: rate"),
        ([("2025-01-02T00:00:00.000Z", "x")], ("timestamp", "rate"), "rate is not numeric"),
        ([("2025-01-02T08:00:00.000Z", 0.1), ("2025-01-02T00:00:00.000Z", 0.1)], ("timestamp", "rate"), "times must increase"),
        ([("2025-01-02T00:00:00.000Z", 0.1), ("2025-01-02T08:00:00.000Z", "")], ("timestamp", "rate"), "rates must be finite"),
    ],
)
def test_unusable_funding_file_fails(write_funding, funding_cfg, records, columns, message):
    with pytest.raises(ValueError, match=f"TEST 1h: .*{message}"):
        load_financing("TEST", funding_cfg, "1h", _hours("2025-01-02", "2025-01-02 07:00"), data_dir=write_funding(records, columns))


@pytest.fixture
def write_policy_rates(tmp_path):
    def write(rows, columns="date,USD,EUR,GBP", name="rates.csv"):
        folder = tmp_path / "forex" / "rates"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("\n".join([columns, *rows]) + "\n", encoding="utf-8")
        return tmp_path

    return write


def _policy_rates(start, end, usd=4.65, eur=2.0, gbp=9.0):
    return [f"{date:%Y-%m-%d},{usd},{eur},{gbp}" for date in pd.date_range(start, end)]


def _swap_schedule(cfg, data_dir, start, end):
    return load_financing("TEST", cfg, "1h", _hours(start, end), data_dir=data_dir)


def test_swap_is_charged_at_17_new_york_on_weekdays_and_tripled_on_wednesday(write_policy_rates, swap_cfg):
    folder = write_policy_rates(_policy_rates("2025-01-01", "2025-01-31"))

    schedule = _swap_schedule(swap_cfg, folder, "2025-01-12 00:00", "2025-01-19 23:00")

    assert list(schedule.times) == [pd.Timestamp(f"2025-01-{day} 22:00") for day in (13, 14, 15, 16, 17)]
    assert list(schedule.long_rates) == pytest.approx([0.0001, 0.0001, 0.0003, 0.0001, 0.0001])


@pytest.mark.parametrize(
    ("friday", "times"),
    [
        ("2025-03-07", ["2025-03-07 22:00", "2025-03-10 21:00", "2025-03-11 21:00", "2025-03-12 21:00"]),
        ("2025-10-31", ["2025-10-31 21:00", "2025-11-03 22:00", "2025-11-04 22:00", "2025-11-05 22:00"]),
    ],
)
def test_swap_time_follows_new_york_daylight_saving_changes(write_policy_rates, swap_cfg, friday, times):
    folder = write_policy_rates(_policy_rates("2025-01-01", "2025-12-31"))
    start = pd.Timestamp(friday)

    schedule = _swap_schedule(swap_cfg, folder, start, start + pd.Timedelta(days=5, hours=23))

    assert list(schedule.times) == [pd.Timestamp(time) for time in times]
    assert list(schedule.long_rates) == pytest.approx([0.0001, 0.0001, 0.0001, 0.0003])


@pytest.mark.parametrize(
    ("base", "usd", "eur", "gbp", "long_rate", "short_rate"),
    [
        ("EUR", 4.65, 2.0, 0.0, 0.0001, -0.0000452055),
        ("EUR", 2.0, 4.65, 0.0, -0.0000452055, 0.0001),
        ("EUR", 2.0, 2.0, 0.0, 0.0000273973, 0.0000273973),
        ("EUR", 0.0, -0.5, 0.0, 0.0000410959, 0.0000136986),
        ("GBP", 4.65, 9.0, 2.0, 0.0001, -0.0000452055),
    ],
)
def test_swap_charges_the_rate_difference_plus_the_markup_on_each_side(
    write_policy_rates, swap_cfg, base, usd, eur, gbp, long_rate, short_rate,
):
    cfg = replace(swap_cfg, costs=replace(swap_cfg.costs, financing=Swap(base, "USD", 1.0)))
    folder = write_policy_rates(_policy_rates("2025-01-01", "2025-01-31", usd, eur, gbp))

    schedule = _swap_schedule(cfg, folder, "2025-01-13 00:00", "2025-01-13 23:00")

    assert list(schedule.long_rates) == pytest.approx([long_rate], rel=1e-5)
    assert list(schedule.short_rates) == pytest.approx([short_rate], rel=1e-5)


def test_swap_events_outside_the_data_need_no_rates(write_policy_rates, swap_cfg):
    folder = write_policy_rates(_policy_rates("2025-01-14", "2025-01-15"))

    schedule = _swap_schedule(swap_cfg, folder, "2025-01-13 23:00", "2025-01-16 21:00")

    assert list(schedule.times) == [pd.Timestamp("2025-01-14 22:00"), pd.Timestamp("2025-01-15 22:00")]


def test_swap_rate_is_the_latest_on_or_before_the_new_york_date(write_policy_rates, swap_cfg):
    folder = write_policy_rates(["2025-01-10,4.65,2,9", "2025-01-14,8.3,2,9", "2025-01-15,11.95,2,9", "2025-01-16,99,2,9"])

    schedule = _swap_schedule(swap_cfg, folder, "2025-01-13 00:00", "2025-01-15 23:00")

    assert list(schedule.long_rates) == pytest.approx([0.0001, 0.0002, 0.0009])


@pytest.mark.parametrize(
    ("rows", "missing"),
    [
        (_policy_rates("2025-01-14", "2025-01-31"), "2025-01-13"),
        (_policy_rates("2025-01-01", "2025-01-15"), "2025-01-16, 2025-01-17"),
        (_policy_rates("2025-01-15", "2025-01-16"), "2025-01-13, 2025-01-14, 2025-01-17"),
        (
            ["2025-01-13,4,2,9", "2025-01-14,,2,9", "2025-01-15,4,,9", "2025-01-16,4,2,", "2025-01-17,4,2,9"],
            "2025-01-14, 2025-01-15",
        ),
        ([], "2025-01-13, 2025-01-14, 2025-01-15, 2025-01-16, 2025-01-17"),
    ],
)
def test_run_stops_with_the_new_york_dates_its_policy_rates_do_not_cover(write_policy_rates, swap_cfg, rows, missing):
    with pytest.raises(ValueError, match=f"TEST 1h: missing policy rates on {missing}$"):
        _swap_schedule(swap_cfg, write_policy_rates(rows), "2025-01-13 00:00", "2025-01-18 23:00")


@pytest.mark.parametrize(
    ("rows", "columns", "message"),
    [
        (["2025-01-01,4,2"], "date,USD,GBP", "missing columns: EUR"),
        (["2025-01-01,4,2"], "day,USD,EUR", "missing columns: date"),
        (["2025-01-01,4,x"], "date,USD,EUR", "column EUR is not numeric"),
        (["2025-01-02,4,2", "2025-01-01,4,2"], "date,USD,EUR", "policy rate dates must increase"),
        (["2025-01-01,4,2", "2025-01-01,5,2"], "date,USD,EUR", "policy rate dates must increase"),
        (["2025-01-01,4,inf", "2025-01-31,4,inf"], "date,USD,EUR", "rates must be finite"),
    ],
)
def test_unusable_policy_rates_file_fails(write_policy_rates, swap_cfg, rows, columns, message):
    with pytest.raises(ValueError, match=f"TEST 1h: .*{message}"):
        _swap_schedule(swap_cfg, write_policy_rates(rows, columns), "2025-01-13 00:00", "2025-01-13 23:00")


def test_policy_rates_come_from_exactly_one_csv_directly_in_the_rates_folder(tmp_path, write_policy_rates, swap_cfg):
    with pytest.raises(FileNotFoundError, match="No policy rates CSV for TEST under"):
        _swap_schedule(swap_cfg, tmp_path, "2025-01-13 00:00", "2025-01-13 23:00")

    write_policy_rates(_policy_rates("2025-01-01", "2025-01-31"))
    raw = tmp_path / "forex" / "rates" / "raw"
    raw.mkdir()
    (raw / "bis_policy_rates.csv").write_text("raw", encoding="utf-8")
    assert len(_swap_schedule(swap_cfg, tmp_path, "2025-01-13 00:00", "2025-01-13 23:00").times) == 1

    write_policy_rates(_policy_rates("2025-01-01", "2025-01-31"), name="second.csv")
    with pytest.raises(ValueError, match="Multiple policy rates CSVs for TEST"):
        _swap_schedule(swap_cfg, tmp_path, "2025-01-13 00:00", "2025-01-13 23:00")


@pytest.mark.parametrize(
    ("side", "stop", "financing", "net_r", "net_return"),
    [("long", 99.0, 3.0, -0.53, -0.53), ("short", 101.0, -1.356164, -0.486438, -0.49)],
)
def test_swap_is_charged_on_bid_in_net_and_the_trade_record_only(
    write_policy_rates, swap_cfg, side, stop, financing, net_r, net_return,
):
    folder = write_policy_rates(_policy_rates("2025-01-01", "2025-01-31"))
    cfg = replace(swap_cfg, costs=replace(swap_cfg.costs, spread=DataSpread.BID_ASK))
    data = _bars({f"15 {hour}:00": [100.0] * 4 for hour in (20, 21, 22, 23)})
    data = data.assign(**{f"ask_{column}": data[column] + 0.5 for column in data})
    schedule = load_financing("TEST", cfg, "1h", data, data_dir=folder)

    metrics, (trade,) = _run(data, {"side": side, "stop": stop}, cfg, schedule)
    _, (free,) = _run(data, {"side": side, "stop": stop}, cfg, None, with_costs=False)

    assert trade["financing"] == pytest.approx(financing)
    assert (trade["gross_pnl"], trade["net_pnl"]) == (0.0, pytest.approx(-50.0 - financing))
    assert (trade["realized_r"], trade["net_realized_r"]) == (0.0, pytest.approx(net_r))
    assert (metrics["Gross"]["Return"], metrics["Net"]["Return"]) == (0.0, net_return)
    assert (free["financing"], free["net_pnl"]) == (0.0, 0.0)


def test_swap_accrues_in_net_equity_each_night_and_three_times_on_wednesday(write_policy_rates, swap_cfg):
    folder = write_policy_rates(_policy_rates("2025-01-01", "2025-01-31"))
    data = _hours("2025-01-13 12:00", "2025-01-17 12:00")
    schedule = load_financing("TEST", swap_cfg, "1h", data, data_dir=folder)

    metrics, (trade,) = _run(data, {}, swap_cfg, schedule, oos_cutoff=data.index.get_loc("2025-01-16 00:00"))

    assert trade["financing"] == pytest.approx(6.0)
    assert (metrics["Net"]["Return"], metrics["Gross"]["Return"]) == (-0.05, 0.0)


def _bid_ask(cfg):
    return replace(cfg, costs=replace(cfg.costs, spread=DataSpread.BID_ASK))


def _bid_ask_bars(bars):
    bid = _bars({time: prices for time, (prices, _) in bars.items()})
    ask = _bars({time: prices for time, (_, prices) in bars.items()})
    return bid.join(ask.add_prefix("ask_"))


def _swap_for(write_policy_rates, cfg, data):
    return load_financing("TEST", cfg, "1h", data, data_dir=write_policy_rates(_policy_rates("2025-01-01", "2025-01-31")))


FLAT_BID_ASK = ([100.0] * 4, [100.2] * 4)


def test_long_stop_entry_on_ask_pays_funding_on_the_bid_of_events_after_its_bar_start(funding_cfg):
    data = _bid_ask_bars({
        "02 08:00": ([100.0, 102.0, 99.6, 101.5], [100.5, 103.0, 100.0, 102.2]),
        "02 09:00": ([101.0, 101.2, 100.5, 101.0], [101.5, 101.7, 101.0, 101.5]),
    })
    schedule = _schedule(("02 08:00", 0.01, 0.0), ("02 08:30", 0.02, 0.0), ("02 09:00", 0.04, 0.0))

    _, (trade,) = _run(data, {"stop_entry": 101.5, "stop": 99.6}, _bid_ask(funding_cfg), schedule, risk_reward_ratio=5)

    assert (trade["exit_reason"], trade["raw_entry"], trade["qty"]) == (ExitReason.END, pytest.approx(100.8), 83.0)
    assert (trade["gross_pnl"], trade["spread"], trade["financing"]) == pytest.approx((16.6, 58.1, 501.32))
    assert trade["net_pnl"] == pytest.approx(-542.82)


@pytest.mark.parametrize(("fill_hour", "financing", "net_pnl"), [(21, -0.73693973, -15.76306027), (22, 0.0, -16.5)])
def test_short_stop_entry_with_bid_and_ask_earns_swap_only_when_its_bar_starts_before_the_event(
    write_policy_rates, swap_cfg, fill_hour, financing, net_pnl
):
    cfg = _bid_ask(swap_cfg)
    data = _bid_ask_bars({
        f"15 {fill_hour}:00": ([100.0, 100.4, 98.0, 99.0], [100.5, 101.5, 98.5, 99.6]),
        f"15 {fill_hour + 1}:00": ([98.8, 99.0, 98.6, 98.9], [99.4, 99.6, 99.2, 99.5]),
    })
    schedule = _swap_for(write_policy_rates, cfg, data)

    _, (trade,) = _run(data, {"side": "short", "stop_entry": 99.2, "stop": 101.0}, cfg, schedule, risk_reward_ratio=3)

    assert (trade["exit_reason"], trade["raw_entry"], trade["qty"]) == (ExitReason.END, 99.2, 55.0)
    assert (trade["gross_pnl"], trade["spread"], trade["financing"]) == pytest.approx((16.5, 33.0, financing))
    assert trade["net_pnl"] == pytest.approx(net_pnl)


def test_long_trailing_stop_on_bid_pays_funding_up_to_the_start_of_its_exit_bar(funding_cfg):
    data = _bid_ask_bars({
        "02 07:00": FLAT_BID_ASK,
        "02 08:00": ([100.0, 101.8, 99.9, 101.6], [100.2, 102.0, 100.1, 101.8]),
        "02 09:00": ([101.6, 101.6, 101.1, 101.1], [101.8, 101.8, 101.3, 101.3]),
    })
    schedule = _schedule(("02 09:00", 0.01, 0.0), ("02 09:30", 0.02, 0.0))

    _, (trade,) = _run(data, {}, _bid_ask(funding_cfg), schedule, exit_mode="trailing", risk_reward_ratio=5)

    assert (trade["exit_reason"], trade["raw_exit"]) == (ExitReason.STOP, 101.3)
    assert (trade["gross_pnl"], trade["spread"], trade["financing"]) == pytest.approx((130.0, 20.0, 101.6))
    assert trade["net_pnl"] == pytest.approx(8.4)


def test_short_trailing_stop_on_ask_earns_swap_on_the_bid_open_of_its_exit_bar(write_policy_rates, swap_cfg):
    cfg = _bid_ask(swap_cfg)
    data = _bid_ask_bars({
        "15 20:00": FLAT_BID_ASK,
        "15 21:00": ([100.0, 100.1, 98.2, 98.4], [100.2, 100.3, 98.4, 98.6]),
        "15 22:00": ([98.4, 98.9, 98.4, 98.9], [98.6, 99.1, 98.6, 99.1]),
    })
    schedule = _swap_for(write_policy_rates, cfg, data)

    _, (trade,) = _run(data, {"side": "short", "stop": 101.0}, cfg, schedule, exit_mode="trailing", risk_reward_ratio=5)

    assert (trade["exit_reason"], trade["raw_exit"]) == (ExitReason.STOP, pytest.approx(98.7))
    assert (trade["gross_pnl"], trade["spread"], trade["financing"]) == pytest.approx((130.0, 20.0, -1.33446575))
    assert trade["net_pnl"] == pytest.approx(111.33446575)


def test_long_partial_exits_on_bid_pay_funding_between_them_on_the_size_still_open(funding_cfg):
    data = _bid_ask_bars({
        "02 07:00": FLAT_BID_ASK,
        "02 08:00": ([100.0, 101.2, 99.9, 101.0], [100.2, 102.5, 100.1, 101.2]),
        "02 09:00": ([101.0, 101.3, 100.8, 101.2], [101.2, 101.5, 101.0, 101.4]),
        "02 10:00": ([101.4, 102.3, 101.2, 102.0], [101.6, 102.5, 101.4, 102.2]),
    })
    schedule = _schedule(
        ("02 08:30", 0.01, 0.0), ("02 09:00", 0.02, 0.0), ("02 10:00", 0.04, 0.0), ("02 10:30", 0.08, 0.0)
    )

    _, (trade,) = _run(data, {}, _bid_ask(funding_cfg), schedule, exit_mode="partial", risk_reward_ratio=2)

    first, second = trade["exits"]
    assert [(fill["exit_reason"], fill["qty"], fill["raw_exit"]) for fill in (first, second)] == [
        (ExitReason.TARGET, 50.0, 101.0), (ExitReason.TARGET, 50.0, 102.0)
    ]
    assert [fill["financing"] for fill in (first, second)] == pytest.approx([0.0, 353.8])
    assert [fill["net_pnl"] for fill in (first, second)] == pytest.approx([40.0, -263.8])
    assert (trade["spread"], trade["financing"], trade["net_pnl"]) == pytest.approx((20.0, 353.8, -223.8))


def test_short_partial_exits_on_ask_earn_swap_between_them_on_the_size_still_open(write_policy_rates, swap_cfg):
    cfg = _bid_ask(swap_cfg)
    data = _bid_ask_bars({
        "14 20:00": FLAT_BID_ASK,
        "14 21:00": FLAT_BID_ASK,
        "14 22:00": ([99.9, 100.1, 98.5, 98.9], [100.1, 100.3, 98.7, 99.1]),
        "15 21:00": ([98.8, 98.9, 98.3, 98.5], [99.0, 99.1, 98.5, 98.7]),
        "15 22:00": ([98.7, 98.9, 98.3, 98.5], [98.9, 99.1, 98.5, 98.7]),
        "15 23:00": ([98.5, 98.5, 97.4, 97.6], [98.7, 98.7, 97.7, 97.9]),
    })
    schedule = _swap_for(write_policy_rates, cfg, data)

    _, (trade,) = _run(data, {"side": "short", "stop": 101.0}, cfg, schedule, exit_mode="partial", risk_reward_ratio=2)

    first, second = trade["exits"]
    assert [(fill["exit_reason"], fill["qty"]) for fill in (first, second)] == [(ExitReason.TARGET, 50.0), (ExitReason.TARGET, 50.0)]
    assert [fill["raw_exit"] for fill in (first, second)] == pytest.approx([98.8, 97.73])
    assert [fill["spread"] for fill in (first, second)] == pytest.approx([10.0, 13.5])
    assert [fill["financing"] for fill in (first, second)] == pytest.approx([-0.22580137, -0.89506849])
    assert [fill["net_pnl"] for fill in (first, second)] == pytest.approx([50.22580137, 100.89506849])
    assert (trade["financing"], trade["net_pnl"]) == pytest.approx((-1.12086986, 151.12086986))
