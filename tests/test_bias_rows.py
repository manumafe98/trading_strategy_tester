from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import tester_framework.reports as reports
import tester_framework.runner as runner
from tester_framework.analytics import decode_analytics
from tester_framework.bias_methods import FLAT, LONG, SHORT
from tester_framework.costs import DataSpread, Financing, Swap
from tester_framework.financing import FinancingSchedule, swap_schedule
from tester_framework.models import Sizing, SizingMode
from tester_framework.sessions import parse_sessions
from tests.asset_costs import fixed_costs

INDEX = pd.date_range("2025-01-02 08:00", periods=13, freq="5min", unit="ns")
ROW_NAMES = ("Baseline", "With", "With + flat", "Against", "Flat")


@pytest.fixture
def five_minute_cfg(test_asset_cfg):
    return replace(test_asset_cfg, bars_per_year={"5m": 20_592, "1d": 252})


def rising_bars() -> pd.DataFrame:
    return pd.DataFrame({"open": 100.0, "high": 102.0, "low": 100.0, "close": 100.0, "volume": 0.0}, index=INDEX)


def flat_bars() -> pd.DataFrame:
    return rising_bars().assign(high=100.0)


def long_at(*bars) -> pd.DataFrame:
    return pd.DataFrame([{"time": INDEX[bar], "side": "long", "stop": 99.0} for bar in bars])


def short_at(*bars) -> pd.DataFrame:
    return long_at(*bars).assign(side="short", stop=101.0)


def bias_from(*changes) -> pd.DataFrame:
    closes = pd.DatetimeIndex([close for close, _ in changes])
    return pd.DataFrame({"close_ema50": [sign for _, sign in changes]}, index=closes, dtype="int8")


LONG_THEN_SHORT_THEN_FLAT = bias_from((INDEX[0], LONG), (INDEX[4], SHORT), (INDEX[8], FLAT))


@pytest.fixture
def run_batch(monkeypatch, tmp_path, five_minute_cfg):
    engine = runner.run_backtest

    def run(data, signals, near, far=None, cfg=five_minute_cfg, hooks=None, **overrides):
        simulated, stops = [], []
        generated = []

        def generate_signals(*_args, **_kwargs):
            generated.append(True)
            return signals

        def run_backtest(data, signals, **kwargs):
            metrics, trades = engine(data, signals, **kwargs)
            simulated.append([(data.index.get_loc(trade["entry_time"]), str(trade["side"])) for trade in trades])
            stops.append([trade["stop"] for trade in trades])
            return metrics, trades

        strategy = SimpleNamespace(generate_signals=generate_signals, **(hooks or {}))
        monkeypatch.setattr(runner, "load_strategy", lambda _name: strategy)
        monkeypatch.setattr(runner, "run_backtest", run_backtest)
        monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")
        cache = tmp_path / f"cache_{len(list(tmp_path.iterdir()))}"
        cache.mkdir()
        task = {
            "strategy": "ema50",
            "data_cache": runner.cache_data(data, str(cache), 0),
            "variants": ((1, "fixed", None),),
            "asset": "TEST",
            "asset_cfg": cfg,
            "financing": None,
            "timeframe": "5m",
            "low_timeframe": "5m",
            "operation": "all",
            "sizing": Sizing(SizingMode.RISK, 1),
            "capital": 10_000,
            "with_costs": False,
            "time_period": "1d",
            "max_trades": None,
            "trade_html": 0,
            "session": None,
            "days": (),
            "months": (),
            "session_exit": False,
            "oos_cutoff": None,
            "target_fill": "touch",
            "intrabar": "path",
            "strategy_params": {},
            "params_label": "",
            "bias": {"15m": near} if far is None else {"15m": near, "1h": far},
            "min_trades": 30,
            **overrides,
        }
        return SimpleNamespace(rows=runner.run_variants(task), simulated=simulated, stops=stops, generated=generated)

    return run


def bias_table(row, *columns) -> list[tuple]:
    return [tuple(bias_row[column] for column in columns or ("Row", "Signals", "Trades")) for bias_row in row["_bias"]]


def test_each_row_trades_exactly_the_signals_its_relation_selects(run_batch):
    data = flat_bars().assign(high=101.0, low=99.0)
    signals = pd.concat([long_at(0, 4, 8), short_at(1, 5, 9)])

    result = run_batch(data, signals, LONG_THEN_SHORT_THEN_FLAT)

    (row,) = result.rows
    assert bias_table(row, "Row", "Signals") == [("Baseline", 6), ("With", 2), ("With + flat", 4), ("Against", 2), ("Flat", 2)]
    assert dict(zip(("normal", *ROW_NAMES[1:]), result.simulated)) == {
        "normal": [(1, "long"), (2, "short"), (5, "long"), (6, "short"), (9, "long"), (10, "short")],
        "With": [(1, "long"), (6, "short")],
        "With + flat": [(1, "long"), (6, "short"), (9, "long"), (10, "short")],
        "Against": [(2, "short"), (5, "long")],
        "Flat": [(9, "long"), (10, "short")],
    }


def test_a_signal_blocked_by_an_open_trade_fills_in_the_row_that_leaves_the_blocker_out(run_batch):
    signals = pd.concat([short_at(0), long_at(2)])

    result = run_batch(flat_bars(), signals, bias_from((INDEX[0], LONG)))

    (row,) = result.rows
    assert (result.simulated[0], row["Discarded"]) == ([(1, "short")], 1)
    assert result.simulated[1] == [(3, "long")]
    assert bias_table(row, "Row", "Trades")[:2] == [("Baseline", 1), ("With", 1)]


def test_the_baseline_is_the_normal_result_and_is_not_simulated_again_when_nothing_is_unavailable(run_batch):
    result = run_batch(rising_bars(), long_at(0, 4, 8), LONG_THEN_SHORT_THEN_FLAT)

    (row,) = result.rows
    assert len(result.simulated) == 1 + 4
    baseline = row["_bias"][0]
    assert (baseline["Row"], baseline["Method"], baseline["Unavailable"]) == ("Baseline", "", 0)
    assert all(baseline[column] == row[column] for column in ("Trades", "Expectancy R", "Return"))


def test_unavailable_signals_are_left_out_of_every_row_and_counted(run_batch):
    result = run_batch(rising_bars(), long_at(0, 4, 8), bias_from((INDEX[4], LONG)))

    (row,) = result.rows
    assert row["Trades"] == 3
    assert bias_table(row) == [("Baseline", 2, 2), ("With", 2, 2), ("With + flat", 2, 2), ("Against", 0, 0), ("Flat", 0, 0)]
    assert bias_table(row, "Unavailable") == [(1,)] * 5
    assert result.simulated[1] == [(5, "long"), (9, "long")]
    assert len(result.simulated) == 1 + 2


def test_rows_with_the_same_signals_are_simulated_once_per_variant(run_batch):
    near = bias_from((INDEX[0], LONG), (INDEX[4], SHORT))
    far = bias_from((INDEX[4], SHORT))

    result = run_batch(rising_bars(), long_at(0, 4), near, far, variants=((1, "fixed", None), (2, "fixed", None)))

    assert result.simulated == [[(1, "long"), (5, "long")], [(1, "long")], [(5, "long")], []] * 2
    assert bias_table(result.rows[0], "Bias TF", "Row", "Signals", "Trades", "Unavailable") == [
        *(("15m", name, signals, signals, 0) for name, signals in zip(ROW_NAMES, (2, 1, 1, 1, 0))),
        *(("1h", name, signals, signals, 1) for name, signals in zip(ROW_NAMES, (1, 0, 0, 1, 0))),
    ]
    assert [(row["_bias"][1]["Expectancy R"], row["RR"]) for row in result.rows] == [(1.0, "1"), (2.0, "2")]


def test_rows_with_every_signal_reuse_the_normal_result(run_batch):
    result = run_batch(rising_bars(), pd.concat([long_at(0, 4), short_at(8)]), bias_from((INDEX[0], LONG)), operation="long_only")

    assert result.simulated == [[(1, "long"), (5, "long")], []]
    assert bias_table(result.rows[0]) == list(zip(ROW_NAMES, (2, 2, 2, 0, 0), (2, 2, 2, 0, 0)))


def test_the_baseline_is_shared_by_the_methods_of_one_bias_timeframe(run_batch):
    bias = bias_from((INDEX[4], LONG)).assign(other_method=np.int8(SHORT))

    result = run_batch(rising_bars(), long_at(0, 4, 8), bias)

    assert len(result.simulated) == 1 + 2
    assert bias_table(result.rows[0], "Method", "Row", "Trades") == [
        ("", "Baseline", 2),
        *(("close_ema50", name, trades) for name, trades in zip(ROW_NAMES[1:], (2, 2, 0, 0))),
        *(("other_method", name, trades) for name, trades in zip(ROW_NAMES[1:], (0, 0, 2, 0))),
    ]


def test_no_available_bias_leaves_every_signal_out(run_batch):
    (row,) = run_batch(rising_bars(), long_at(0, 4), bias_from()).rows

    assert bias_table(row, "Signals", "Unavailable") == [(0, 2)] * 5


def test_near_and_far_each_have_their_own_baseline_and_rows(run_batch):
    near, far = bias_from((INDEX[0], LONG)), bias_from((INDEX[4], SHORT))

    (row,) = run_batch(rising_bars(), long_at(0, 4), near, far).rows

    assert bias_table(row, "Bias TF", "Row", "Signals", "Unavailable") == [
        *(("15m", name, signals, 0) for name, signals in zip(ROW_NAMES, (2, 2, 2, 0, 0))),
        *(("1h", name, signals, 1) for name, signals in zip(ROW_NAMES, (1, 0, 0, 1, 0))),
    ]


@pytest.mark.parametrize("prices", [{}, {"entry": 100.0}, {"stop_entry": 100.0}])
@pytest.mark.parametrize(("close_from_bar_start", "row_name"), [("-1min", "With"), ("0min", "With"), ("1min", "Against")])
def test_a_signal_reads_the_bias_at_its_own_bar_start(run_batch, prices, close_from_bar_start, row_name):
    bias = bias_from((INDEX[0], SHORT), (INDEX[4] + pd.Timedelta(close_from_bar_start), LONG))

    (row,) = run_batch(rising_bars(), long_at(4).assign(**prices), bias).rows

    traded = [name for name, _, trades in bias_table(row) if trades]
    assert traded == (["Baseline", "With", "With + flat"] if row_name == "With" else ["Baseline", "Against"])


def test_a_signal_timed_inside_a_bar_reads_the_bias_at_that_bar_s_start(run_batch):
    signal = long_at(4).assign(time=INDEX[4] + pd.Timedelta("3min"))
    bias = bias_from((INDEX[0], SHORT), (INDEX[4] + pd.Timedelta("1min"), LONG))

    (row,) = run_batch(rising_bars(), signal, bias).rows

    assert bias_table(row, "Row", "Signals")[3] == ("Against", 1)


def test_signals_timed_by_their_index_are_split_too(run_batch):
    (row,) = run_batch(rising_bars(), long_at(0, 4).set_index("time"), LONG_THEN_SHORT_THEN_FLAT).rows

    assert bias_table(row)[1] == ("With", 1, 1)
    assert bias_table(row)[3] == ("Against", 1, 1)


def test_unsorted_signals_keep_their_own_bias(run_batch):
    signals = pd.concat([short_at(5), long_at(0, 4)])

    result = run_batch(flat_bars().assign(high=101.0, low=99.0), signals, LONG_THEN_SHORT_THEN_FLAT)

    assert result.simulated[1] == [(1, "long"), (6, "short")]


def test_the_first_listed_of_the_signals_at_the_same_time_trades_in_every_row(run_batch):
    longs, shorts = long_at(*range(12)), short_at(*range(12))
    signals = pd.concat(
        [side.assign(stop=side["stop"] + offset) for tie in range(5) for side, offset in ((longs, -tie / 10), (shorts, tie / 10))]
    )

    result = run_batch(rising_bars(), signals, bias_from((INDEX[2], LONG)))

    normal_run, baseline, with_row, against, flat = result.stops
    assert normal_run == [99.0] * 12
    assert baseline == with_row == [99.0] * 10
    assert against == [101.0] * 10
    assert flat == []


@pytest.mark.parametrize("signals", [pd.DataFrame(), pd.DataFrame(index=INDEX)])
def test_a_batch_without_signals_has_empty_rows(run_batch, signals):
    (row,) = run_batch(rising_bars(), signals, LONG_THEN_SHORT_THEN_FLAT).rows

    assert bias_table(row) == [(name, 0, 0) for name in ROW_NAMES]


def test_rows_keep_the_operation_and_do_not_count_the_signals_it_excludes(run_batch):
    signals = pd.concat([short_at(1, 6), long_at(4)])

    result = run_batch(rising_bars(), signals, bias_from((INDEX[4], SHORT)), operation="long_only")

    assert bias_table(result.rows[0], "Row", "Signals", "Trades", "Unavailable") == [
        (name, signals, signals, 0) for name, signals in zip(ROW_NAMES, (1, 0, 0, 1, 0))
    ]


def test_rows_keep_the_session_filter_and_the_session_exit(run_batch):
    session = parse_sessions("london=08:00-08:15")[0]
    bars = flat_bars()
    bars.loc[INDEX[3] :, "close"] = bars.loc[INDEX[3] :, "low"] = 99.5

    signals = pd.concat([long_at(0, 6), short_at(1)])

    result = run_batch(bars, signals, bias_from((INDEX[0], LONG)), session=session, session_exit=True)

    assert result.simulated[:2] == [[(1, "long")]] * 2
    assert bias_table(result.rows[0], "Row", "Signals", "Trades", "Expectancy R")[1] == ("With", 1, 1, 0.0)


def test_rows_keep_the_calendar_filters(run_batch):
    result = run_batch(rising_bars(), pd.concat([long_at(0, 4), short_at(8)]), bias_from((INDEX[0], LONG)), days=(0,))

    assert result.simulated[:2] == [[], []]
    assert bias_table(result.rows[0], "Row", "Signals", "Trades")[1] == ("With", 0, 0)


@pytest.mark.parametrize("calendar", [{"days": (5,)}, {"months": (2,)}])
def test_signals_and_unavailable_count_only_entries_on_the_calendar_days_and_months(run_batch, calendar):
    index = pd.date_range("2025-01-31 23:30", periods=13, freq="5min", unit="ns")
    bars = rising_bars().set_axis(index)
    signals = long_at(0, 5, 8, 12).assign(time=index[[0, 5, 8, 12]])

    (row,) = run_batch(bars, signals, bias_from((index[6], LONG)), **calendar).rows

    assert bias_table(row, "Row", "Signals", "Trades", "Unavailable")[:2] == [("Baseline", 1, 1, 1), ("With", 1, 1, 1)]


def test_max_trades_applies_to_each_row(run_batch):
    result = run_batch(rising_bars(), long_at(0, 2, 4, 6, 8, 10), LONG_THEN_SHORT_THEN_FLAT, max_trades=1)

    assert result.simulated == [[(bar, "long")] for bar in (1, 1, 1, 5, 9)]


def test_rows_use_the_bid_and_ask_fills_and_the_financing_of_the_main_run(run_batch, five_minute_cfg):
    cfg = replace(five_minute_cfg, costs=replace(fixed_costs(), spread=DataSpread.BID_ASK, financing=Financing.FUNDING))
    data = flat_bars()
    data = data.assign(**{f"ask_{price}": data[price] + 0.2 for price in ("open", "high", "low", "close")})
    rates = np.array([0.001])
    financing = FinancingSchedule(pd.DatetimeIndex([INDEX[3]]), rates, rates)

    signals = pd.concat([long_at(0), short_at(5)])

    result = run_batch(data, signals, bias_from((INDEX[0], LONG)), cfg=cfg, with_costs=True, financing=financing)

    (row,) = result.rows
    assert result.simulated[:2] == [[(1, "long")]] * 2
    with_row = row["_bias"][1]
    (trade,) = decode_analytics(row["_analytics"])["trades"]
    assert with_row["Row"] == "With"
    assert trade["financing"] > 0 and trade["spread"] > 0
    assert with_row["Expectancy R"] == row["Expectancy R"][1] == pytest.approx(trade["net_realized_r"])
    assert with_row["Return"] == row["Return"][1] != row["Return"][0]


@pytest.mark.parametrize(
    ("signal", "blocked", "bias", "swap_r"),
    [(long_at(0), short_at(5), LONG, -2.5 / 365), (short_at(0), long_at(5), SHORT, 0.5 / 365)],
)
def test_rows_pay_the_swap_of_their_side(run_batch, five_minute_cfg, signal, blocked, bias, swap_r):
    until_swap = pd.Timestamp("2025-01-02 21:30") - INDEX[0]
    data = flat_bars().shift(freq=until_swap)
    signals = pd.concat([signal, blocked])
    signals["time"] += until_swap
    cfg = replace(five_minute_cfg, costs=replace(fixed_costs(), financing=Swap("EUR", "USD", 1.0)))
    rates = pd.DataFrame({"EUR": [3.0], "USD": [4.5]}, index=pd.DatetimeIndex(["2025-01-02"]))
    financing = swap_schedule(cfg.costs.financing, rates, data.index[0], data.index[-1])

    result = run_batch(data, signals, bias_from((data.index[0], bias)), cfg=cfg, with_costs=True, financing=financing)

    (row,) = result.rows
    assert result.simulated[:2] == [[(1, signal["side"].iloc[0])]] * 2
    with_row = row["_bias"][1]
    assert (with_row["Row"], with_row["Trades"]) == ("With", 1)
    assert with_row["Expectancy R"] == row["Expectancy R"][1] == pytest.approx(swap_r, abs=5e-5)


def bars_with_outcomes(*highs_and_lows) -> pd.DataFrame:
    bars = flat_bars()
    for bar, high, low in highs_and_lows:
        bars.loc[INDEX[bar], ["high", "low"]] = high, low
    return bars


def test_rows_show_their_standard_error_win_rate_and_each_side_s_trades(run_batch):
    bars = bars_with_outcomes((1, 102.0, 100.0), (3, 100.0, 98.0), (5, 100.0, 98.0), (7, 102.0, 100.0))
    signals = pd.concat([long_at(0, 2, 6), short_at(4)])
    bias = bias_from((INDEX[0], LONG), (INDEX[4], SHORT), (INDEX[6], LONG), (INDEX[8], FLAT))

    (row,) = run_batch(bars, signals, bias).rows

    with_row = row["_bias"][1]
    assert (with_row["Trades"], with_row["Win Rate"], with_row["Expectancy R"]) == (4, 75.0, 0.5)
    assert with_row["Std Error"] == pytest.approx(0.5)
    assert (with_row["Long"], with_row["Short"]) == (3, 1)
    assert with_row["Long Expectancy R"] == pytest.approx(1 / 3, abs=1e-4)
    assert with_row["Short Expectancy R"] == 1.0
    assert with_row["Return / DD"] == row["Return / DD"] > 0


@pytest.mark.parametrize(("signals", "blank"), [((0,), True), ((0, 4), False)])
def test_the_standard_error_needs_two_trades(run_batch, signals, blank):
    (row,) = run_batch(rising_bars(), long_at(*signals), bias_from((INDEX[0], LONG))).rows

    assert math.isnan(row["_bias"][1]["Std Error"]) is blank


def test_a_row_without_trades_has_no_win_rate_or_expectancy(run_batch):
    (row,) = run_batch(rising_bars(), long_at(0, 4), bias_from((INDEX[0], LONG))).rows

    against, with_row = row["_bias"][3], row["_bias"][1]
    assert (against["Row"], against["Trades"]) == ("Against", 0)
    assert all(math.isnan(against[column]) for column in ("Win Rate", "Expectancy R", "Long Expectancy R", "Short Expectancy R"))
    assert (with_row["Short"], with_row["Long Expectancy R"]) == (0, 1.0)
    assert math.isnan(with_row["Short Expectancy R"])


def test_every_statistic_of_a_row_is_net_with_costs(run_batch, five_minute_cfg):
    cfg = replace(five_minute_cfg, costs=replace(fixed_costs(), spread=DataSpread.BID_ASK, financing=Financing.FUNDING))
    data = bars_with_outcomes((1, 103.0, 100.0), (5, 100.5, 98.0))
    data = data.assign(**{f"ask_{price}": data[price] + 0.2 for price in ("open", "high", "low", "close")})
    rates = np.array([0.001])
    financing = FinancingSchedule(pd.DatetimeIndex([INDEX[10]]), rates, rates)

    signals = pd.concat([long_at(0, 4, 8), short_at(10)])

    result = run_batch(data, signals, bias_from((INDEX[0], LONG)), cfg=cfg, with_costs=True, financing=financing)

    (row,) = result.rows
    assert result.simulated[:2] == [[(1, "long"), (5, "long"), (9, "long")]] * 2
    with_row = row["_bias"][1]
    gross, net = (np.array([trade[key] for trade in decode_analytics(row["_analytics"])["trades"]]) for key in ("realized_r", "net_realized_r"))
    assert with_row["Trades"] == len(net) == 3
    assert (net < gross).all()
    assert decode_analytics(row["_analytics"])["trades"][2]["financing"] > 0
    assert with_row["Std Error"] == pytest.approx(pd.Series(net).std() / math.sqrt(3))
    assert with_row["Std Error"] != pytest.approx(pd.Series(gross).std() / math.sqrt(3))
    assert with_row["Expectancy R"] == with_row["Long Expectancy R"] == pytest.approx(net.mean(), abs=1e-4)
    assert (with_row["Win Rate"], with_row["Return"], with_row["Return / DD"]) == tuple(
        row[column][1] for column in ("Win Rate", "Return", "Return / DD")
    )


def test_bias_rows_run_no_strategy_metrics_and_write_no_trade_charts(run_batch, tmp_path):
    measured = []

    def calculate_metrics(_data, _signals, trades, *_args):
        measured.append(len(trades))
        return {}

    run_batch(rising_bars(), long_at(0, 4), bias_from((INDEX[4], LONG)), hooks={"calculate_metrics": calculate_metrics}, trade_html=None)

    assert measured == [2]
    assert len(list((tmp_path / "trades").glob("*.html"))) == 2


def test_the_strategy_generates_signals_once_per_batch_with_bias(run_batch):
    result = run_batch(rising_bars(), long_at(0, 4), bias_from((INDEX[4], LONG)), variants=((1, "fixed", None), (2, "trailing", None)))

    assert result.generated == [True]
    assert [len(row["_bias"]) for row in result.rows] == [5, 5]


def test_with_a_split_signals_trades_and_unavailable_count_by_entry_in_the_in_sample_period(run_batch):
    bias = bias_from((INDEX[2], LONG))

    (row,) = run_batch(rising_bars(), long_at(0, 4, 5, 8), bias, oos_cutoff=6).rows

    assert bias_table(row, "Row", "Signals", "Trades", "Unavailable") == [
        (name, count, count, 1) for name, count in zip(ROW_NAMES, (1, 1, 1, 0, 0))
    ]


@pytest.mark.parametrize("prices", [{"entry": 100.0}, {"stop_entry": 100.0}])
def test_with_a_split_a_signal_filling_on_its_own_last_in_sample_bar_is_in_sample(run_batch, prices):
    (row,) = run_batch(rising_bars(), long_at(5).assign(**prices), bias_from((INDEX[0], LONG)), oos_cutoff=6).rows

    assert bias_table(row)[1] == ("With", 1, 1)


def test_with_a_split_signals_unavailable_only_out_of_sample_are_not_counted_but_still_left_out(run_batch):
    result = run_batch(rising_bars(), long_at(8), bias_from(), oos_cutoff=6)

    assert bias_table(result.rows[0], "Signals", "Unavailable")[0] == (0, 0)
    assert result.simulated == [[(9, "long")], []]


def test_with_a_split_every_statistic_is_in_sample_and_a_spanning_trade_counts_as_in_sample(run_batch):
    bars = bars_with_outcomes((1, 102.0, 100.0), (3, 100.0, 98.0), (5, 100.0, 100.0), (9, 100.0, 98.0), (11, 100.0, 98.0))
    bars.loc[INDEX[5:9], "high"] = 100.0
    signals = pd.concat([long_at(0), short_at(2), long_at(4, 10)])
    bias = bias_from((INDEX[0], LONG), (INDEX[2], SHORT), (INDEX[4], LONG))

    (row,) = run_batch(bars, signals, bias, oos_cutoff=7).rows

    with_row = row["_bias"][1]
    assert (row["Spanning"], row["OOS Trades"]) == (1, 1)
    assert (with_row["Signals"], with_row["Trades"], with_row["Long"], with_row["Short"]) == (3, 3, 2, 1)
    assert with_row["Expectancy R"] == pytest.approx(1 / 3, abs=1e-4)
    assert with_row["Win Rate"] == pytest.approx(66.67)
    assert with_row["Long Expectancy R"] == 0.0
    assert with_row["Short Expectancy R"] == 1.0
    assert with_row["Std Error"] == pytest.approx(pd.Series([1, 1, -1]).std() / math.sqrt(3))
    assert (with_row["Return"], with_row["Return / DD"]) == pytest.approx((row["Return"], row["Return / DD"]), nan_ok=True)
    assert with_row["Return"] > 0 > row["OOS Return"]


ALTERNATING = pd.date_range("2025-01-02 08:00", periods=160, freq="5min", unit="ns")


def alternating_bars() -> pd.DataFrame:
    bars = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 0.0}, index=ALTERNATING)
    bars.loc[ALTERNATING[1::4], "high"] = 102.0
    bars.loc[ALTERNATING[3::4], "low"] = 98.0
    return bars


def alternating_longs() -> pd.DataFrame:
    return pd.DataFrame({"time": ALTERNATING[0:158:2], "side": "long", "stop": 99.0})


def bias_with_every_other_signal() -> pd.DataFrame:
    return pd.DataFrame({"close_ema50": [LONG, SHORT] * 40}, index=ALTERNATING[0:160:2], dtype="int8")


def never_with_on_far() -> pd.DataFrame:
    return pd.DataFrame({"close_ema50": [SHORT]}, index=ALTERNATING[:1], dtype="int8")


def test_out_of_sample_values_are_only_on_the_selected_row_and_its_baseline(run_batch):
    bars = alternating_bars()
    bars.loc[ALTERNATING[141], "high"] = 100.0
    bars.loc[ALTERNATING[141], "low"] = 98.0

    (row,) = run_batch(bars, alternating_longs(), bias_with_every_other_signal(), never_with_on_far(), oos_cutoff=130).rows

    with_oos = {
        (bias_row["Bias TF"], bias_row["Row"]): bias_row for bias_row in row["_bias"] if any("oos" in column.lower() for column in bias_row)
    }
    assert list(with_oos) == [("15m", "Baseline"), ("15m", "With")]
    baseline, selected = with_oos.values()
    assert (selected["Trades"], selected["OOS Trades"]) == (33, 7)
    assert selected["OOS Expectancy R"] == pytest.approx(5 / 7, abs=1e-4)
    assert (baseline["OOS Trades"], baseline["OOS Return"], baseline["OOS Return / DD"]) == (
        row["OOS Trades"], row["OOS Return"], row["OOS Return / DD"]
    )
    assert selected["OOS Return"] > baseline["OOS Return"]


def test_out_of_sample_values_are_net_with_costs(run_batch, five_minute_cfg):
    cfg = replace(five_minute_cfg, costs=fixed_costs(spread=0.1))

    (row,) = run_batch(
        alternating_bars(), alternating_longs(), bias_with_every_other_signal(), cfg=cfg, with_costs=True, oos_cutoff=130
    ).rows

    baseline, selected = row["_bias"][:2]
    trades = [trade for trade in decode_analytics(row["_analytics"])["trades"] if trade["entry_i"] >= 130]
    assert baseline["OOS Expectancy R"] == pytest.approx(sum(trade["net_realized_r"] for trade in trades) / len(trades), abs=1e-4)
    assert (baseline["OOS Return"], baseline["OOS Return / DD"]) == (row["OOS Return"][1], row["OOS Return / DD"][1])
    assert selected["OOS Expectancy R"] < 1


def test_the_selected_bias_is_not_chosen_on_out_of_sample_trades(run_batch):
    bias = pd.DataFrame({"close_ema50": [SHORT, LONG]}, index=ALTERNATING[[0, 90]], dtype="int8")
    bars = alternating_bars()
    bars.loc[ALTERNATING[1:90:2], ["high", "low"]] = 100.0, 98.0
    bars.loc[ALTERNATING[91::2], ["high", "low"]] = 102.0, 100.0

    (row,) = run_batch(bars, alternating_longs(), bias, oos_cutoff=90).rows

    assert not any("OOS Trades" in bias_row for bias_row in row["_bias"])


def test_without_a_split_no_row_has_out_of_sample_values(run_batch):
    (row,) = run_batch(alternating_bars(), alternating_longs(), bias_with_every_other_signal()).rows

    assert not any("oos" in column.lower() for bias_row in row["_bias"] for column in bias_row)
