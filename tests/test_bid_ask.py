from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tester_framework.backtest import run_backtest
from tester_framework.costs import DataSpread, Percent, TakerMakerPercent
from tester_framework.models import ExitReason, StopDistanceLimits
from tester_framework.sessions import parse_sessions
from tests.asset_costs import fixed_costs


FLAT = ((100.0, 100.0, 100.0, 100.0), (100.2, 100.2, 100.2, 100.2))


@pytest.fixture
def fx_cfg(test_asset_cfg):
    return _bid_ask(test_asset_cfg)


def _bid_ask(cfg, **costs):
    return replace(cfg, costs=replace(fixed_costs(**costs), spread=DataSpread.BID_ASK))


def _bars(*bars):
    columns = ["open", "high", "low", "close", "ask_open", "ask_high", "ask_low", "ask_close"]
    index = pd.date_range("2025-01-01", periods=len(bars), freq="h")
    return pd.DataFrame([(*bid, *ask) for bid, ask in bars], index=index, columns=columns, dtype=float)


def _run(data, cfg, side, stop, *, signal=(), **overrides):
    kwargs = dict(
        strategy="test", asset="TEST", timeframe="1h", risk_reward_ratio=1, exit_mode="fixed", operation="all",
        risk_pct=1, capital=10000, with_costs=True, asset_cfg=cfg,
    )
    signals = pd.DataFrame([{"time": data.index[0], "side": side, "stop": stop, **dict(signal)}])
    return run_backtest(data, signals, **kwargs | overrides)


def _trade(*args, **kwargs):
    _, (trade,) = _run(*args, **kwargs)
    return trade


def _check(trade, **expected):
    actual = {key: trade[key] for key in expected}
    assert actual == {key: pytest.approx(value) if isinstance(value, float) else value for key, value in expected.items()}


def test_long_enters_on_ask_and_takes_its_target_on_bid(fx_cfg):
    data = _bars(FLAT, ((100.0, 101.5, 99.9, 101.0), (100.2, 101.7, 100.1, 101.2)))

    trade = _trade(data, fx_cfg, "long", 99.0)

    _check(
        trade, exit_reason=ExitReason.TARGET, raw_entry=100.0, net_entry=100.2, raw_exit=101.0, net_exit=101.0,
        gross_pnl=100.0, spread=20.0, net_pnl=80.0, realized_r=1.0, net_realized_r=0.8,
    )


def test_short_enters_on_bid_and_takes_its_target_on_ask(fx_cfg):
    data = _bars(FLAT, ((100.0, 100.1, 98.5, 98.8), (100.2, 100.3, 98.7, 99.0)))

    trade = _trade(data, fx_cfg, "short", 101.0)

    _check(
        trade, exit_reason=ExitReason.TARGET, raw_entry=100.0, net_entry=100.0, raw_exit=98.8, net_exit=99.0,
        gross_pnl=120.0, spread=20.0, net_pnl=100.0, realized_r=1.2, net_realized_r=1.0,
    )


@pytest.mark.parametrize(
    ("side", "stop", "bar"),
    [
        ("long", 99.0, ((100.0, 101.0, 99.9, 100.5), (100.2, 101.4, 100.1, 100.9))),
        ("short", 101.0, ((100.0, 100.1, 98.5, 99.5), (100.2, 100.3, 99.0, 99.9))),
    ],
)
def test_tick_through_is_measured_on_the_exit_side(fx_cfg, side, stop, bar):
    assert _trade(_bars(FLAT, bar), fx_cfg, side, stop)["exit_reason"] == ExitReason.END
    assert _trade(_bars(FLAT, bar), fx_cfg, side, stop, target_fill="touch")["exit_reason"] == ExitReason.TARGET


def test_long_stop_follows_bid_and_pays_the_entry_spread(fx_cfg):
    data = _bars(FLAT, ((100.0, 100.4, 98.8, 99.5), (100.2, 100.6, 99.4, 99.9)))

    trade = _trade(data, fx_cfg, "long", 99.0)

    _check(
        trade, exit_reason=ExitReason.STOP, raw_exit=99.0, net_exit=99.0, gross_pnl=-100.0, spread=20.0, net_pnl=-120.0,
        net_realized_r=-1.2,
    )


def test_short_stopped_on_ask_only_exits_at_the_bid_at_the_same_fraction_of_its_leg(fx_cfg):
    data = _bars(FLAT, ((100.0, 100.4, 99.0, 99.5), (100.2, 101.0, 99.2, 99.7)))

    trade = _trade(data, fx_cfg, "short", 100.8)

    _check(
        trade, exit_reason=ExitReason.STOP, initial_risk=0.8, qty=125.0, raw_exit=100.3, net_exit=100.8,
        gross_pnl=-37.5, spread=62.5, net_pnl=-100.0,
    )
    bid_trade = _trade(data, fx_cfg, "short", 100.8, with_costs=False)
    _check(bid_trade, exit_reason=ExitReason.TARGET, raw_exit=99.2)


def test_short_reaching_its_stop_on_the_second_leg_uses_that_leg_s_fraction(fx_cfg):
    data = _bars(FLAT, ((100.0, 100.9, 99.8, 100.4), (100.2, 101.4, 99.9, 100.6)))

    trade = _trade(data, fx_cfg, "short", 101.2, risk_reward_ratio=3)

    _check(trade, exit_reason=ExitReason.STOP, net_exit=101.2, raw_exit=100.75333333)


@pytest.mark.parametrize("bars_before", [(FLAT,), (FLAT, FLAT)])
@pytest.mark.parametrize(
    "bid",
    [
        pytest.param((100.0, 100.5, 99.4, 100.0), id="bid closer to its high"),
        pytest.param((100.0, 100.5, 99.5, 100.0), id="short tie"),
    ],
)
def test_ask_follows_the_bid_order_when_its_own_distances_say_the_opposite(fx_cfg, bid, bars_before):
    ask = (100.2, 101.2, 99.6, 100.2)

    trade = _trade(_bars(*bars_before, (bid, ask)), fx_cfg, "short", 101.0, risk_reward_ratio=0.3)

    _check(trade, exit_reason=ExitReason.STOP, net_exit=101.0, raw_exit=100.4)


def test_ask_takes_its_low_first_when_bid_does(fx_cfg):
    data = _bars(FLAT, ((100.0, 100.9, 99.4, 100.0), (100.2, 101.0, 99.2, 100.4)))

    trade = _trade(data, fx_cfg, "short", 101.0, risk_reward_ratio=0.5)

    _check(trade, exit_reason=ExitReason.TARGET, net_exit=99.5, raw_exit=99.58)


def test_long_tie_takes_its_stop_first(fx_cfg):
    data = _bars(FLAT, ((100.0, 100.6, 99.4, 100.0), (100.2, 100.4, 99.4, 100.2)))

    assert _trade(data, fx_cfg, "long", 99.5)["exit_reason"] == ExitReason.STOP


@pytest.mark.parametrize(
    ("side", "stop", "gap_bar", "fill", "raw_exit"),
    [
        pytest.param("short", 101.0, ((100.6,) * 4, (101.3,) * 4), 101.3, 100.6, id="only ask gaps the short stop"),
        pytest.param("short", 101.0, ((101.5,) * 4, (101.8,) * 4), 101.8, 101.5, id="both gap the short stop"),
        pytest.param("long", 99.0, ((98.5,) * 4, (99.3,) * 4), 98.5, 98.5, id="only bid gaps the long stop"),
    ],
)
def test_stop_gap_fills_at_the_exit_side_open(fx_cfg, side, stop, gap_bar, fill, raw_exit):
    trade = _trade(_bars(FLAT, FLAT, gap_bar, FLAT), fx_cfg, side, stop)

    _check(trade, exit_reason=ExitReason.STOP, raw_exit=raw_exit, net_exit=fill)
    assert trade["exits"][0]["gap_exit"]


@pytest.mark.parametrize(
    ("side", "stop", "gap_bar", "target_fill", "fill", "raw_exit"),
    [
        ("short", 101.0, ((98.2,) * 4, (98.5,) * 4), "touch", 98.5, 98.2),
        ("short", 101.0, ((98.2,) * 4, (98.5,) * 4), "tick_through", 99.0, 98.7),
        ("long", 99.0, ((101.4,) * 4, (101.9,) * 4), "touch", 101.4, 101.4),
        ("long", 99.0, ((101.4,) * 4, (101.9,) * 4), "tick_through", 101.0, 101.0),
    ],
)
def test_target_gap_is_judged_and_filled_on_the_exit_side(fx_cfg, side, stop, gap_bar, target_fill, fill, raw_exit):
    trade = _trade(_bars(FLAT, FLAT, gap_bar, FLAT), fx_cfg, side, stop, target_fill=target_fill)

    _check(trade, exit_reason=ExitReason.TARGET, raw_exit=raw_exit, net_exit=fill)
    assert trade["exits"][0]["gap_exit"]


@pytest.mark.parametrize(
    ("side", "stop", "bar"),
    [
        pytest.param("short", 101.0, ((98.8,) * 4, (99.4,) * 4), id="bid through the short target"),
        pytest.param("long", 99.0, ((100.8,) * 4, (101.4,) * 4), id="ask through the long target"),
    ],
)
def test_the_entry_side_alone_never_takes_a_target(fx_cfg, side, stop, bar):
    assert _trade(_bars(FLAT, FLAT, bar, FLAT), fx_cfg, side, stop)["exit_reason"] == ExitReason.END


@pytest.mark.parametrize(("side", "stop", "net_exit"), [("long", 99.0, 100.5), ("short", 101.5, 100.9)])
@pytest.mark.parametrize("reason", [ExitReason.SESSION, ExitReason.ROLL, ExitReason.END])
def test_forced_exits_close_on_the_exit_side(fx_cfg, side, stop, net_exit, reason):
    last = ((100.0, 100.5, 100.0, 100.5), (100.2, 100.9, 100.2, 100.9))
    data = _bars(FLAT, FLAT, last, *((FLAT,) * 2 if reason != ExitReason.END else ()))
    overrides = {}
    if reason == ExitReason.ROLL:
        data["contract"] = ["A"] * 3 + ["B"] * 2
    if reason == ExitReason.SESSION:
        overrides["session_exit"] = parse_sessions("ny_bank=08:00-11:00")[0]
        data.index = pd.date_range("2025-01-02 13:00", periods=len(data), freq="h")

    trade = _trade(data, fx_cfg, side, stop, **overrides)

    _check(trade, exit_reason=reason, raw_exit=100.5, net_exit=net_exit, exit_time=data.index[2])


@pytest.mark.parametrize(
    ("side", "stop", "net_entry", "spread"), [("long", 99.0, 100.3, 30.0), ("short", 101.0, 100.0, 20.0)]
)
def test_close_entry_takes_the_entry_side_of_its_bar_s_close(fx_cfg, side, stop, net_entry, spread):
    entry_bar = ((100.0, 100.0, 100.0, 100.0), (100.1, 100.4, 100.1, 100.3))

    trade = _trade(_bars(entry_bar, FLAT), fx_cfg, side, stop, signal={"entry": 100.0})

    _check(trade, entry_i=0, raw_entry=100.0, net_entry=net_entry, spread=spread, gross_pnl=0.0, net_pnl=-spread)


@pytest.mark.parametrize(("stop", "outcome"), [(100.1, (0, 1)), (100.2, (0, 1)), (100.3, (1, 0))])
@pytest.mark.parametrize("signal", [{}, {"entry": 100.0}])
def test_short_whose_stop_is_at_or_below_ask_at_the_fill_is_discarded(fx_cfg, stop, outcome, signal):
    data = _bars(FLAT, FLAT)

    metrics, trades = _run(data, fx_cfg, "short", stop, signal=signal)
    assert (len(trades), metrics["Discarded"]) == outcome

    metrics, trades = _run(data, fx_cfg, "short", stop, signal=signal, with_costs=False)
    assert (len(trades), metrics["Discarded"]) == (1, 0)


def test_long_whose_stop_is_below_bid_is_kept_however_wide_the_spread(fx_cfg):
    data = _bars(FLAT, ((100.0,) * 4, (103.0,) * 4))

    _, trades = _run(data, fx_cfg, "long", 99.9)

    assert len(trades) == 1


@pytest.mark.parametrize(("side", "stop", "target"), [("long", 99.0, 102.0), ("short", 101.0, 98.0)])
def test_r_targets_size_and_stop_distance_limits_use_the_bid_at_the_fill(fx_cfg, side, stop, target):
    data = _bars(FLAT, ((100.0,) * 4, (100.5,) * 4))

    trade = _trade(data, fx_cfg, side, stop, risk_reward_ratio=2, stop_distance_limits=StopDistanceLimits.parse("1-1%"))

    _check(trade, raw_entry=100.0, initial_risk=1.0, qty=100.0, target=target)


def test_slippage_is_paid_on_top_of_the_exit_side_without_half_a_spread(test_asset_cfg):
    cfg = _bid_ask(test_asset_cfg, slippage=0.1, commission=0.02)
    stopped = _bars(FLAT, ((100.0, 100.4, 99.0, 99.5), (100.2, 101.0, 99.2, 99.7)))
    reached = _bars(FLAT, ((100.0, 100.1, 98.5, 98.8), (100.2, 100.3, 98.7, 99.0)))

    stop_trade = _trade(stopped, cfg, "short", 100.8)
    target_trade = _trade(reached, cfg, "short", 101.0)

    _check(
        stop_trade, net_entry=99.9, net_exit=100.9, spread=62.5, slippage=25.0, commission=5.0, gross_pnl=-37.5, net_pnl=-130.0
    )
    _check(target_trade, net_exit=99.0, spread=20.0, slippage=10.0, commission=4.0, gross_pnl=120.0, net_pnl=86.0)


def test_long_entry_slippage_is_added_to_ask(test_asset_cfg):
    trade = _trade(_bars(FLAT, FLAT), _bid_ask(test_asset_cfg, slippage=0.1), "long", 99.0)

    _check(trade, net_entry=100.3, net_exit=99.9, spread=20.0, slippage=20.0, net_pnl=-40.0)


@pytest.mark.parametrize(("side", "stop", "drawdown"), [("long", 99.0, 0.4), ("short", 101.0, 0.6)])
def test_open_trade_is_valued_at_its_exit_side(fx_cfg, side, stop, drawdown):
    data = _bars(
        ((100.0,) * 4, (100.4,) * 4),
        ((100.0,) * 4, (100.4, 100.6, 100.4, 100.6)),
        ((100.0,) * 4, (100.0,) * 4),
    )

    metrics, _ = _run(data, fx_cfg, side, stop)

    assert metrics["Net"]["Max DD"] == drawdown
    assert metrics["Gross"]["Max DD"] == 0


@pytest.mark.parametrize(
    ("ask", "exit_reason", "raw_exit", "net_exit"),
    [
        pytest.param((100.2, 101.7, 98.8, 100.0), ExitReason.STOP, 100.87241379, 101.0, id="ask reaches both"),
        pytest.param((100.2, 100.9, 98.8, 100.0), ExitReason.TARGET, 99.05714286, 99.0, id="ask reaches only the target"),
    ],
)
def test_stop_first_uses_the_exit_side_and_the_leg_reaching_the_stop(fx_cfg, ask, exit_reason, raw_exit, net_exit):
    data = _bars(FLAT, ((100.0, 101.5, 98.9, 100.0), ask))

    trade = _trade(data, fx_cfg, "short", 101.0, intrabar="stop_first")

    _check(trade, exit_reason=exit_reason, net_exit=net_exit, raw_exit=raw_exit)


def test_long_gross_equals_the_run_on_bid(fx_cfg):
    data = _bars(
        FLAT,
        ((100.0, 100.7, 99.4, 100.4), (100.2, 101.4, 99.5, 100.6)),
        ((100.4, 102.3, 100.1, 102.0), (100.9, 102.9, 100.3, 102.2)),
    )

    with_costs = _trade(data, fx_cfg, "long", 99.3, risk_reward_ratio=3)
    on_bid = _trade(data, fx_cfg, "long", 99.3, risk_reward_ratio=3, with_costs=False)

    same = ("raw_entry", "raw_exit", "exit_time", "exit_reason", "qty", "gross_pnl", "realized_r", "mfe_r")
    assert {key: with_costs[key] for key in same} == {key: on_bid[key] for key in same}


@pytest.mark.parametrize("ask", [float("nan"), 1.0])
@pytest.mark.parametrize("exit_mode", ["fixed", "trailing"])
def test_without_costs_the_ask_columns_change_nothing(fx_cfg, ask, exit_mode):
    bid_only = _bars(FLAT, ((100.0, 100.4, 99.0, 99.5), (100.2, 101.0, 99.2, 99.7))).iloc[:, :4]
    with_ask = bid_only.assign(ask_open=ask, ask_high=0.5, ask_low=ask, ask_close=ask)
    run = dict(with_costs=False, exit_mode=exit_mode)

    assert _run(with_ask, fx_cfg, "short", 100.8, **run)[1] == _run(bid_only, fx_cfg, "short", 100.8, **run)[1]


def test_an_asset_with_a_points_spread_ignores_ask_columns(cost_asset_cfg):
    data = _bars(FLAT, ((100.0, 100.4, 99.0, 99.5), (100.2, 101.0, 99.2, 99.7)))

    assert _run(data, cost_asset_cfg, "short", 100.8)[1] == _run(data.iloc[:, :4], cost_asset_cfg, "short", 100.8)[1]


@pytest.mark.parametrize("missing", [["ask_high"], ["ask_open", "ask_high", "ask_low", "ask_close"]])
def test_costs_without_every_ask_column_fail(fx_cfg, missing):
    with pytest.raises(ValueError, match=f"bid_ask needs ask prices; data missing columns: {', '.join(missing)}$"):
        _run(_bars(FLAT, FLAT).drop(columns=missing), fx_cfg, "long", 99.0)


@pytest.mark.parametrize(
    ("value", "message"), [(np.nan, "Data ask prices must be finite"), (99.0, "invalid ask OHLC ranges")]
)
def test_costs_with_invalid_ask_prices_fail(fx_cfg, value, message):
    data = _bars(FLAT, FLAT)
    data.loc[data.index[1], "ask_high"] = value
    with pytest.raises(ValueError, match=message):
        _run(data, fx_cfg, "long", 99.0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"exit_mode": "trailing"}, "trailing exits are not supported yet with costs spread bid_ask"),
        ({"exit_mode": "partial", "risk_reward_ratio": 2}, "partial exits are not supported yet with costs spread bid_ask"),
        ({"signal": {"stop_entry": 100.5}}, "stop entries are not supported yet with costs spread bid_ask"),
    ],
)
def test_unsupported_entries_and_exits_fail_only_for_bid_ask_with_costs(fx_cfg, overrides, message):
    data = _bars(FLAT, FLAT)
    with pytest.raises(ValueError, match=message):
        _run(data, fx_cfg, "long", 99.0, **overrides)
    _run(data, fx_cfg, "long", 99.0, with_costs=False, **overrides)


def test_short_peak_is_measured_on_bid(fx_cfg):
    data = _bars(FLAT, ((100.0, 100.1, 98.5, 99.0), (100.2, 100.3, 99.2, 99.4)))

    _check(_trade(data, fx_cfg, "short", 102.0), mfe_r=0.75)


@pytest.mark.parametrize(
    ("side", "commission", "slippage", "net_exit"), [("long", 102.75, 20.55, 99.9), ("short", 16.44, 3.288, 105.6055)]
)
def test_percentage_costs_use_the_side_each_fill_trades_on(fx_cfg, side, commission, slippage, net_exit):
    cfg = replace(fx_cfg, costs=replace(fx_cfg.costs, slippage=Percent(0.1), commission=TakerMakerPercent(0.5, 0.2)))
    data = _bars(FLAT, ((100.0,) * 4, (105.5,) * 4))

    trade = _trade(data, cfg, side, 99.0 if side == "long" else 106.0)

    _check(trade, commission=commission, slippage=slippage, net_exit=net_exit)
