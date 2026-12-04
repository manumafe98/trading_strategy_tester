from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import tester_framework.reports as reports
import tester_framework.runner as runner
from tester_framework.analytics import analyze_trades, decode_analytics
from tester_framework.cli import RunConfig
from tester_framework.costs import DataSpread, Points
from tester_framework.models import Sizing, SizingMode, StopDistanceLimits
from tester_framework.runner import cache_data
from tester_framework.sessions import parse_sessions
from tester_framework.split import rank_variants
from tests.asset_costs import fixed_costs


def _task(data, cache_dir, asset_cfg, **overrides):
    task = {
        "strategy": "ema50",
        "data_cache": cache_data(data, str(cache_dir), 0),
        "variants": ((1, "fixed", None),),
        "asset": "TEST",
        "asset_cfg": asset_cfg,
        "financing": None,
        "timeframe": "1h",
        "low_timeframe": "1h",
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
        "target_fill": "tick_through",
        "intrabar": "path",
        "strategy_params": {}, "params_label": "", "min_trades": None,
    }
    task.update(overrides)
    return task


def _strategy(signals, **hooks):
    return lambda _name: SimpleNamespace(generate_signals=lambda *_args, **_kwargs: signals, **hooks)


def _target_bars(highs):
    count = len(highs)
    return pd.DataFrame(
        {"open": [100.0] * count, "high": highs, "low": [100.0] * count, "close": [100.0] * count, "volume": [0] * count},
        index=pd.date_range("2025-01-02 08:00", periods=count, freq="1h"),
    )


def _new_york(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="America/New_York").tz_convert("UTC").tz_localize(None)


def _quarter_hour_bars(start: pd.Timestamp, end: pd.Timestamp, high: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": 100.0, "high": high, "low": 100.0, "close": 100.0, "volume": 0},
        index=pd.date_range(start, end, freq="15min"),
    )


def _quarter_hour_task(data, cache_dir, asset_cfg, **overrides):
    cfg = replace(asset_cfg, bars_per_year={"15m": 35_040, "1d": 252})
    return _task(data, cache_dir, cfg, timeframe="15m", low_timeframe="15m", **overrides)


def test_zero_trade_html_skips_writer_and_keeps_empty_chart_cell(
    monkeypatch, tmp_path, base_data, hourly_index, test_asset_cfg
):
    monkeypatch.setattr(runner, "write_trade_html", lambda *_args: pytest.fail("trade HTML writer should not be called"))
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": hourly_index[0], "side": "long", "stop": 99}])))

    row = runner.run_variants(_task(base_data, tmp_path, test_asset_cfg, variants=((1, "trailing", None),)))[0]

    trade = decode_analytics(row["_analytics"])["trades"][0]
    assert trade["chart_path"] is None
    assert "<td>-</td>" in reports._trade_table([trade])


def test_trade_html_limit_charts_first_trades_and_keeps_all_trades(monkeypatch, tmp_path, test_asset_cfg):
    trades_dir = tmp_path / "trades"
    monkeypatch.setattr(reports, "TRADES_DIR", trades_dir)
    data = _target_bars([100.0, 102.0, 100.0, 102.0, 100.0, 102.0, 100.0])
    signals = pd.DataFrame([{"time": data.index[i], "side": "long", "stop": 99.0} for i in (0, 2, 4)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_task(data, tmp_path, test_asset_cfg, variants=((1, "trailing", None),), trade_html=2))[0]

    trades = decode_analytics(row["_analytics"])["trades"]
    assert row["Trades"] == 3
    assert [trade["chart_path"] is not None for trade in trades] == [True, True, False]
    assert len(list(trades_dir.glob("*.html"))) == 2


def test_a_wiped_out_variant_is_named_with_its_wipe_out_time_in_the_run_notes(monkeypatch, tmp_path, test_asset_cfg):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path / "results")
    data = pd.DataFrame(
        {"open": [100.0, 100.0, 98.0, 100.0], "high": [100.0, 100.0, 98.5, 100.0], "low": [100.0, 100.0, 97.5, 100.0],
         "close": [100.0, 100.0, 98.0, 100.0], "volume": [0] * 4},
        index=pd.date_range("2025-01-02 08:00", periods=4, freq="1h"),
    )
    signals = pd.DataFrame([{"time": data.index[i], "side": "long", "stop": 99.0} for i in (0, 3)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    (row,) = runner.run_variants(_task(data, tmp_path, test_asset_cfg, sizing=Sizing(SizingMode.RISK, 100)))
    config = RunConfig(("ema50",), "TEST", "1h", None, "1d", "all", "1", "fixed", "100", 10_000, False, None)
    html = reports.write_results_html(pd.DataFrame([row]), config).read_text(encoding="utf-8")

    assert row["Discarded"] == 1
    assert "wiped out at 2025-01-02 10:00 UTC" in html
    assert "Wiped Out" not in html


def test_variant_row_and_trade_chart_name_both_timeframes(monkeypatch, tmp_path, test_asset_cfg):
    trades_dir = tmp_path / "trades"
    monkeypatch.setattr(reports, "TRADES_DIR", trades_dir)
    data = _target_bars([100.0, 102.0, 100.0])
    signals = pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    (row,) = runner.run_variants(_task(data, tmp_path, test_asset_cfg, low_timeframe="1d", trade_html=None))

    assert (row["High TF"], row["Low TF"]) == ("1h", "1d")
    (chart,) = trades_dir.glob("*.html")
    assert chart.name.startswith("ema50_TEST_1h_1d_1rr_fixed_")
    assert "ema50 TEST 1h 1d long fixed" in chart.read_text(encoding="utf-8")


def test_trade_chart_names_the_changed_parameters(monkeypatch, tmp_path, test_asset_cfg):
    trades_dir = tmp_path / "trades"
    monkeypatch.setattr(reports, "TRADES_DIR", trades_dir)
    data = _target_bars([100.0, 102.0, 100.0])
    signals = pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    runner.run_variants(_task(data, tmp_path, test_asset_cfg, params_label="swing_length=10", trade_html=None))

    (chart,) = trades_dir.glob("*.html")
    assert chart.name.startswith("ema50_TEST_1h_1h_swing_length_10_1rr_fixed_")
    assert "ema50 TEST 1h 1h swing_length=10 long fixed" in chart.read_text(encoding="utf-8")


def test_trade_chart_names_the_stop_distance_limits(monkeypatch, tmp_path, test_asset_cfg):
    trades_dir = tmp_path / "trades"
    monkeypatch.setattr(reports, "TRADES_DIR", trades_dir)
    data = _target_bars([100.0, 102.0, 100.0])
    signals = pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.5}])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))
    limits = (StopDistanceLimits.parse("0.1-0.5%"), StopDistanceLimits.parse("0.2-0.6%"))

    runner.run_variants(_task(data, tmp_path, test_asset_cfg, trade_html=None, variants=tuple((1, "fixed", limit) for limit in limits)))

    charts = sorted(trades_dir.glob("*.html"))
    assert [chart.name.split("_2025")[0] for chart in charts] == [
        "ema50_TEST_1h_1h_1rr_fixed_0.1-0.5",
        "ema50_TEST_1h_1h_1rr_fixed_0.2-0.6",
    ]
    assert "ema50 TEST 1h 1h long fixed 0.1-0.5%" in charts[0].read_text(encoding="utf-8")


def test_run_variants_generates_signals_once_per_batch(monkeypatch, tmp_path, base_data, test_asset_cfg):
    generated = []
    monkeypatch.setattr(
        runner,
        "load_strategy",
        lambda _name: SimpleNamespace(generate_signals=lambda *_args, **_kwargs: generated.append(True) or pd.DataFrame()),
    )

    rows = runner.run_variants(_task(base_data, tmp_path, test_asset_cfg, variants=((1, "fixed", None), (2, "trailing", None))))

    assert generated == [True]
    assert [(row["RR"], row["Exit Mode"]) for row in rows] == [("1", "fixed"), ("2", "trailing")]


def test_run_variants_shares_one_signal_generation_across_stop_distance_limits(monkeypatch, tmp_path, test_asset_cfg):
    generated = []
    data = _target_bars([100.0, 100.0, 100.0])
    signals = pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.5}])
    monkeypatch.setattr(
        runner,
        "load_strategy",
        lambda _name: SimpleNamespace(generate_signals=lambda *_args, **_kwargs: generated.append(True) or signals),
    )
    limits = (None, StopDistanceLimits.parse("0.1-0.5%"), StopDistanceLimits.parse("0.6%+"))

    rows = runner.run_variants(_task(data, tmp_path, test_asset_cfg, variants=tuple((rr, "fixed", limit) for rr in (1, 2) for limit in limits)))

    assert generated == [True]
    assert [(row["RR"], row["Stop Distance"], row["Trades"], row["Discarded"]) for row in rows] == [
        ("1", "", 1, 0),
        ("1", "0.1-0.5%", 1, 0),
        ("1", "0.6%+", 0, 1),
        ("2", "", 1, 0),
        ("2", "0.1-0.5%", 1, 0),
        ("2", "0.6%+", 0, 1),
    ]


def test_variant_error_names_its_stop_distance_limits(monkeypatch, tmp_path, test_asset_cfg):
    data = _target_bars([100.0, 100.0, 100.0])
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame()))
    monkeypatch.setattr(runner, "run_backtest", lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("boom")))

    with pytest.raises(RuntimeError, match=r"^ema50 TEST 1h 1h 1R fixed 0\.1-0\.5% Risk 1%: boom$"):
        runner.run_variants(_task(data, tmp_path, test_asset_cfg, variants=((1, "fixed", StopDistanceLimits.parse("0.1-0.5%")),)))


def test_variant_error_names_its_sizing(monkeypatch, tmp_path, test_asset_cfg):
    data = _target_bars([100.0, 100.0, 100.0])
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame()))
    monkeypatch.setattr(runner, "run_backtest", lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("boom")))

    with pytest.raises(RuntimeError, match=r"^ema50 TEST 1h 1h 1R fixed Risk 0\.5%: boom$"):
        runner.run_variants(_task(data, tmp_path, test_asset_cfg, sizing=Sizing(SizingMode.RISK, 0.5)))


def test_run_variants_drops_signals_at_or_after_session_window_end(monkeypatch, tmp_path, test_asset_cfg):
    london_open = parse_sessions("london=08:00-10:00")[0]
    data = _target_bars([100.0, 102.0, 100.0, 102.0, 100.0])
    signals = pd.DataFrame(
        [
            {"time": pd.Timestamp("2025-01-02 08:00"), "side": "long", "stop": 99},
            {"time": pd.Timestamp("2025-01-02 10:00"), "side": "long", "stop": 99},
        ]
    )
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_task(data, tmp_path, test_asset_cfg, session=london_open))[0]

    assert row["Session"] == "london=08:00-10:00"
    assert row["Trades"] == 1


def test_run_variants_filters_sydney_signals_by_sydney_local_time_across_dst(monkeypatch, tmp_path, test_asset_cfg):
    data = pd.DataFrame(
        {"open": 100.0, "high": 102.0, "low": 100.0, "close": 100.0, "volume": 0},
        index=pd.date_range("2025-04-04 18:00", "2025-04-06 23:00", freq="1h"),
    )
    sydney_starts = ["2025-04-05 06:00", "2025-04-05 07:00", "2025-04-07 06:00", "2025-04-07 07:00"]
    signals = pd.DataFrame(
        [
            {"time": pd.Timestamp(start, tz="Australia/Sydney").tz_convert("UTC").tz_localize(None), "side": "long", "stop": 99.0}
            for start in sydney_starts
        ]
    )
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_task(data, tmp_path, test_asset_cfg, session=parse_sessions("sydney")[0]))[0]

    assert (row["Session"], row["Trades"]) == ("sydney", 2)


def test_run_variants_full_session_keeps_signals_at_every_time_of_day(monkeypatch, tmp_path, test_asset_cfg):
    signal_times = [
        _new_york(value)
        for value in ("2025-01-02 00:00", "2025-01-02 03:00", "2025-01-02 12:00", "2025-01-02 17:00", "2025-01-02 18:14", "2025-01-02 23:59")
    ]
    data = _quarter_hour_bars(_new_york("2025-01-02 00:00"), _new_york("2025-01-03 06:00"), high=102.0)
    signals = pd.DataFrame([{"time": time, "side": "long", "stop": 99.0} for time in signal_times])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("full")[0]))[0]

    assert (row["Session"], row["Trades"]) == ("full", len(signal_times))


def test_run_variants_no_break_drops_signals_in_the_daily_break_across_dst_and_keeps_both_sides_of_midnight(
    monkeypatch, tmp_path, test_asset_cfg
):
    kept = ("2025-03-08 16:30", "2025-03-08 18:15", "2025-03-08 23:45", "2025-03-09 00:00", "2025-03-09 03:00", "2025-03-09 16:30")
    dropped = ("2025-03-08 16:45", "2025-03-08 18:00", "2025-03-09 16:45", "2025-03-09 17:30")
    data = _quarter_hour_bars(_new_york("2025-03-08 12:00"), _new_york("2025-03-09 20:00"), high=102.0)
    signals = pd.DataFrame([{"time": _new_york(value), "side": "long", "stop": 99.0} for value in (*kept, *dropped)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("no_break")[0]))[0]

    assert (row["Session"], row["Trades"]) == ("no_break", len(kept))


@pytest.mark.parametrize(
    ("spec", "kept", "dropped"),
    [
        ("no_break=22:00-03:00", ("2025-03-08 22:00", "2025-03-08 23:45", "2025-03-09 01:00"), ("2025-03-08 21:45", "2025-03-09 03:00")),
        ("full=09:00-10:00", ("2025-03-08 09:00", "2025-03-08 09:45"), ("2025-03-08 08:45", "2025-03-08 10:00")),
    ],
)
def test_run_variants_subrange_keeps_signals_inside_its_own_hours(monkeypatch, tmp_path, test_asset_cfg, spec, kept, dropped):
    data = _quarter_hour_bars(_new_york("2025-03-08 00:00"), _new_york("2025-03-09 06:00"), high=102.0)
    signals = pd.DataFrame([{"time": _new_york(value), "side": "long", "stop": 99.0} for value in (*kept, *dropped)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions(spec)[0]))[0]

    assert (row["Session"], row["Trades"]) == (spec, len(kept))


def test_extra_signal_columns_reach_plot_indicators_and_trade_records(
    monkeypatch, tmp_path, base_data, hourly_index, test_asset_cfg
):
    monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")
    plotted = []
    signal = {"time": hourly_index[0], "side": "long", "stop": 99, "vwap": 100.25, "target": 150.0, "note": None}
    monkeypatch.setattr(
        runner,
        "load_strategy",
        _strategy(
            pd.DataFrame([signal]),
            plot_indicators=lambda fig, data, view, asset, timeframe, params: plotted.append(dict(params["trade"])),
        ),
    )

    row = runner.run_variants(_task(base_data, tmp_path, test_asset_cfg, variants=((1, "trailing", None),), trade_html=None))[0]

    (trade,) = plotted
    assert trade["vwap"] == 100.25
    assert trade["target"] == 101.0
    assert "note" not in trade
    stored = decode_analytics(row["_analytics"])["trades"][0]
    assert stored["vwap"] == 100.25
    assert reports._trade_table([stored]).count('<tr class="trade-row">') == 1


def test_run_variants_passes_the_fill_rules_to_the_backtest(monkeypatch, tmp_path, test_asset_cfg):
    touch_bar = (100.0, 101.0, 100.0, 100.5)
    both_bar = (100.8, 101.5, 98.5, 100.0)
    data = pd.DataFrame(
        [(100.0, 100.0, 100.0, 100.0, 0), (100.0, 100.0, 100.0, 100.0, 0), (*touch_bar, 0), (*both_bar, 0)],
        index=pd.date_range("2025-01-02 08:00", periods=4, freq="1h"),
        columns=["open", "high", "low", "close", "volume"],
    )
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}])))
    task = _task(data, tmp_path, test_asset_cfg)

    def exit_of(**rules):
        (trade,) = decode_analytics(runner.run_variants({**task, **rules})[0]["_analytics"])["trades"]
        return trade["exit_reason"], trade["exit_time"]

    assert exit_of(target_fill="touch") == ("target", data.index[2])
    assert exit_of() == ("target", data.index[3])
    assert exit_of(intrabar="stop_first") == ("stop", data.index[3])


def test_run_variants_session_exit_closes_trades_at_the_variant_session_window_end(monkeypatch, tmp_path, test_asset_cfg):
    london_open = parse_sessions("london=08:00-10:00")[0]
    data = _target_bars([100.0, 100.0, 102.1])
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}])))
    task = _task(data, tmp_path, test_asset_cfg, variants=((2, "trailing", None),), session=london_open)

    held, exited = (runner.run_variants({**task, "session_exit": flag})[0] for flag in (False, True))

    assert decode_analytics(held["_analytics"])["trades"][0]["exit_reason"] == "target"
    (trade,) = decode_analytics(exited["_analytics"])["trades"]
    assert (trade["exit_reason"], trade["exit_time"]) == ("session", pd.Timestamp("2025-01-02 09:00"))
    assert analyze_trades([trade], "trailing")["managed"]["Session Completions"] == 1
    assert "100 @ +0.00R session" in reports._trade_table([trade])


@pytest.mark.parametrize(
    ("entry", "exit_bar"),
    [
        ("2025-03-08 20:00", "2025-03-09 18:00"),
        ("2025-11-01 20:00", "2025-11-02 18:00"),
        ("2025-01-06 01:00", "2025-01-06 18:00"),
    ],
)
def test_run_variants_full_session_exit_closes_at_1815_new_york_across_midnight_and_dst(
    monkeypatch, tmp_path, test_asset_cfg, entry, exit_bar
):
    exit_time = _new_york(exit_bar)
    data = _quarter_hour_bars(_new_york(entry), exit_time + pd.Timedelta(minutes=15))
    data.loc[exit_time, ["high", "close"]] = 100.5
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": _new_york(entry), "side": "long", "stop": 99.0}])))
    task = _quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("full")[0], session_exit=True)

    (trade,) = decode_analytics(runner.run_variants(task)[0]["_analytics"])["trades"]

    assert (trade["exit_reason"], trade["exit_time"], trade["exit"]) == ("session", exit_time, 100.5)


def test_run_variants_full_session_exit_discards_a_close_entry_on_the_last_bar(monkeypatch, tmp_path, test_asset_cfg):
    last_bar = _new_york("2025-03-09 18:00")
    data = _quarter_hour_bars(_new_york("2025-03-08 20:00"), last_bar + pd.Timedelta(minutes=15))
    signal = {"time": last_bar, "side": "long", "stop": 99.0, "entry": 100.0}
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([signal])))
    task = _quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("full")[0])

    held, exited = (runner.run_variants({**task, "session_exit": flag})[0] for flag in (False, True))

    assert (held["Trades"], exited["Trades"]) == (1, 0)


def test_run_variants_full_session_exit_ends_a_trade_still_open_when_the_data_ends_inside_the_window(
    monkeypatch, tmp_path, test_asset_cfg
):
    last_bar = _new_york("2025-03-08 21:00")
    data = _quarter_hour_bars(_new_york("2025-03-08 20:00"), last_bar)
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}])))
    task = _quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("full")[0], session_exit=True)

    (trade,) = decode_analytics(runner.run_variants(task)[0]["_analytics"])["trades"]

    assert (trade["exit_reason"], trade["exit_time"]) == ("end", last_bar)


@pytest.mark.parametrize(
    ("entry", "exit_bar"),
    [
        ("2025-03-08 20:00", "2025-03-09 16:30"),
        ("2025-11-01 20:00", "2025-11-02 16:30"),
        ("2025-01-06 01:00", "2025-01-06 16:30"),
    ],
)
def test_run_variants_no_break_session_exit_closes_at_1645_new_york_across_midnight_and_dst(
    monkeypatch, tmp_path, test_asset_cfg, entry, exit_bar
):
    exit_time = _new_york(exit_bar)
    data = _quarter_hour_bars(_new_york(entry), exit_time + pd.Timedelta(minutes=15))
    data.loc[exit_time, ["high", "close"]] = 100.5
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": _new_york(entry), "side": "long", "stop": 99.0}])))
    task = _quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("no_break")[0], session_exit=True)

    (trade,) = decode_analytics(runner.run_variants(task)[0]["_analytics"])["trades"]

    assert (trade["exit_reason"], trade["exit_time"], trade["exit"]) == ("session", exit_time, 100.5)


def test_run_variants_no_break_session_exit_discards_a_fill_on_a_bar_after_the_window(monkeypatch, tmp_path, test_asset_cfg):
    data = _quarter_hour_bars(_new_york("2025-03-08 16:00"), _new_york("2025-03-08 18:00"), high=102.0)
    signal = {"time": _new_york("2025-03-08 16:30"), "side": "long", "stop": 99.0}
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([signal])))
    task = _quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("no_break")[0])

    held, exited = (runner.run_variants({**task, "session_exit": flag})[0] for flag in (False, True))

    assert (held["Trades"], exited["Trades"]) == (1, 0)


def test_run_variants_no_break_session_exit_discards_a_close_entry_on_the_last_bar(monkeypatch, tmp_path, test_asset_cfg):
    data = _quarter_hour_bars(_new_york("2025-03-08 16:00"), _new_york("2025-03-08 18:00"), high=102.0)
    signal = {"time": _new_york("2025-03-08 16:30"), "side": "long", "stop": 99.0, "entry": 100.0}
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([signal])))
    task = _quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("no_break")[0])

    held, exited = (runner.run_variants({**task, "session_exit": flag})[0] for flag in (False, True))

    assert (held["Trades"], exited["Trades"]) == (1, 0)


def test_run_variants_no_break_session_exit_ends_a_trade_still_open_when_the_data_ends_inside_the_window(
    monkeypatch, tmp_path, test_asset_cfg
):
    last_bar = _new_york("2025-03-08 21:00")
    data = _quarter_hour_bars(_new_york("2025-03-08 20:00"), last_bar)
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}])))
    task = _quarter_hour_task(data, tmp_path, test_asset_cfg, session=parse_sessions("no_break")[0], session_exit=True)

    (trade,) = decode_analytics(runner.run_variants(task)[0]["_analytics"])["trades"]

    assert (trade["exit_reason"], trade["exit_time"]) == ("end", last_bar)


def test_split_row_counts_in_sample_trades_by_entry_and_pairs_oos_metrics(monkeypatch, tmp_path, cost_asset_cfg):
    data = _target_bars([100.0, 102.0, 100.0, 102.0, 100.0, 102.0])
    signals = pd.DataFrame([{"time": data.index[i], "side": "long", "stop": 99.0} for i in (0, 2, 4)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_task(data, tmp_path, cost_asset_cfg, with_costs=True, oos_cutoff=3))[0]

    assert (row["Trades"], row["OOS Trades"], row["Spanning"]) == (1, 2, 0)
    assert row["W"] == (1, 1)
    for column, source in (("OOS Return", "Return"), ("OOS Sharpe", "Sharpe Ratio"), ("OOS Profit Factor", "Profit Factor")):
        assert row[column] == (row["OOS Gross"][source], row["OOS Net"][source])
    for column in ("Return", "Profit Factor"):
        assert row[column] == (row["Gross"][column], row["Net"][column])
    assert len(decode_analytics(row["_analytics"])["trades"]) == 3


@pytest.mark.parametrize(
    ("with_costs", "basis", "profit_factors"), [(True, "Net", (0.6 / 1.6, 0.6 / 1.6)), (False, "Gross", (100 / 101, 99 / 100))]
)
def test_split_row_scores_are_the_unrounded_in_and_out_of_sample_metrics_net_with_costs_and_gross_without(
    monkeypatch, tmp_path, cost_asset_cfg, with_costs, basis, profit_factors
):
    data = _target_bars([100.0, 102.0, 100.0, 100.0, 100.0, 102.0, 100.0, 100.0])
    data.loc[data.index[[3, 7]], "low"] = 98.5
    signals = pd.DataFrame([{"time": data.index[i], "side": "long", "stop": 99.0} for i in (0, 2, 4, 6)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_task(data, tmp_path, cost_asset_cfg, with_costs=with_costs, oos_cutoff=4))[0]

    scores = row["_scores"]
    assert (scores["Profit Factor"], scores["OOS Profit Factor"]) == pytest.approx(profit_factors)
    for column in ("Return", "Max DD", "Sharpe Ratio", "Return / DD", "Profit Factor"):
        oos_column = "OOS Sharpe" if column == "Sharpe Ratio" else f"OOS {column}"
        assert round(scores[column], 2) == pytest.approx(row[basis][column], nan_ok=True)
        assert round(scores[oos_column], 2) == pytest.approx(row[f"OOS {basis}"][column], nan_ok=True)
    assert row["_sort_return"] == scores["Return"] != round(scores["Return"], 2)
    assert "Scores" not in row and "OOS Scores" not in row


def _trade_gaining_half_r(monkeypatch, cache_dir, asset_cfg, *, signals=1, estimated=None, **overrides):
    data = _target_bars([100.0, 100.0, 100.5]).astype(float)
    data.iloc[-1, data.columns.get_loc("close")] = 100.5
    ask = {f"ask_{price}": data[price] + 0.2 for price in ("open", "high", "low", "close")}
    if estimated is not None:
        ask["ask_estimated"] = [float(value) for value in estimated]
    entries = pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}]).head(signals)
    monkeypatch.setattr(runner, "load_strategy", _strategy(entries))
    return runner.run_variants(_task(data.assign(**ask), cache_dir, asset_cfg, **{"with_costs": True, **overrides}))[0]


def test_break_even_cost_multiplier_scales_spread_and_slippage_but_not_commission(monkeypatch, tmp_path, cost_asset_cfg):
    row = _trade_gaining_half_r(monkeypatch, tmp_path, cost_asset_cfg)

    assert row["Trades"] == 1
    assert row["Break-even Cost Multiplier"] == pytest.approx(0.75)


@pytest.mark.parametrize(("commission", "expected"), [(0.1, 0.5), (0.3, -1.5)])
def test_break_even_cost_multiplier_of_a_bid_ask_asset_scales_slippage_only(monkeypatch, tmp_path, test_asset_cfg, commission, expected):
    costs = replace(fixed_costs(slippage=0.1, commission=commission), spread=DataSpread.BID_ASK)

    row = _trade_gaining_half_r(monkeypatch, tmp_path, replace(test_asset_cfg, costs=costs))

    assert row["Break-even Cost Multiplier"] == pytest.approx(expected)


@pytest.mark.parametrize("spread", [Points(0.0), DataSpread.BID_ASK])
def test_break_even_cost_multiplier_is_not_available_without_scaled_cost(monkeypatch, tmp_path, test_asset_cfg, spread):
    costs = replace(fixed_costs(commission=0.1), spread=spread)

    row = _trade_gaining_half_r(monkeypatch, tmp_path, replace(test_asset_cfg, costs=costs))

    assert row["Trades"] == 1
    assert math.isnan(row["Break-even Cost Multiplier"])


def test_break_even_cost_multiplier_is_not_available_without_trades(monkeypatch, tmp_path, cost_asset_cfg):
    row = _trade_gaining_half_r(monkeypatch, tmp_path, cost_asset_cfg, signals=0)

    assert row["Trades"] == 0
    assert math.isnan(row["Break-even Cost Multiplier"])


def test_rows_without_costs_have_no_break_even_cost_multiplier(monkeypatch, tmp_path, cost_asset_cfg):
    assert "Break-even Cost Multiplier" not in _trade_gaining_half_r(monkeypatch, tmp_path, cost_asset_cfg, with_costs=False)


@pytest.mark.parametrize(("estimated", "count"), [((0, 0, 0), 0), ((0, 1, 0), 1), ((1, 0, 0), 0), ((0, 0, 1), 1)])
def test_trades_entering_or_exiting_on_an_estimated_ask_are_counted(monkeypatch, tmp_path, test_asset_cfg, estimated, count):
    costs = replace(fixed_costs(slippage=0.1), spread=DataSpread.BID_ASK)

    row = _trade_gaining_half_r(monkeypatch, tmp_path, replace(test_asset_cfg, costs=costs), estimated=estimated)

    assert row["Estimated Ask Trades"] == count


def test_estimated_ask_trades_need_an_ask_source_costs_and_a_bid_ask_spread(monkeypatch, tmp_path, test_asset_cfg, cost_asset_cfg):
    bid_ask = replace(test_asset_cfg, costs=replace(fixed_costs(slippage=0.1), spread=DataSpread.BID_ASK))
    estimated = (1, 1, 1)
    rows = [
        _trade_gaining_half_r(monkeypatch, tmp_path, bid_ask),
        _trade_gaining_half_r(monkeypatch, tmp_path, bid_ask, estimated=estimated, with_costs=False),
        _trade_gaining_half_r(monkeypatch, tmp_path, cost_asset_cfg, estimated=estimated),
    ]
    assert not any("Estimated Ask Trades" in row for row in rows)


def test_strategies_never_see_whether_an_ask_is_estimated():
    assert runner.strategy_columns(["open", "ask_open", "ask_estimated"]) == ["open"]


def test_split_row_takes_the_break_even_cost_multiplier_from_in_sample_trades(monkeypatch, tmp_path, cost_asset_cfg):
    data = _target_bars([100.0, 102.0, 100.0, 102.0, 100.0, 100.0])
    signals = pd.DataFrame([{"time": data.index[i], "side": "long", "stop": 99.0} for i in (0, 2, 4)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))

    row = runner.run_variants(_task(data, tmp_path, cost_asset_cfg, with_costs=True, oos_cutoff=3))[0]

    assert (row["Trades"], row["OOS Trades"]) == (1, 2)
    assert row["Break-even Cost Multiplier"] == pytest.approx(4.0)


@pytest.mark.parametrize("exit_mode", ["fixed", "trailing"])
@pytest.mark.parametrize("oos_cutoff", [3, None])
def test_variant_page_trade_rows_show_period_by_entry_bar_only_in_split_mode(
    monkeypatch, tmp_path, test_asset_cfg, oos_cutoff, exit_mode
):
    data = _target_bars([100.0, 100.0, 100.0, 102.0, 100.0, 102.0])
    signals = pd.DataFrame([{"time": data.index[i], "side": "long", "stop": 99.0} for i in (0, 3)])
    monkeypatch.setattr(runner, "load_strategy", _strategy(signals))
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path / "results")
    task = _task(data, tmp_path, test_asset_cfg, variants=((1, exit_mode, None),), oos_cutoff=oos_cutoff)
    table = pd.DataFrame(runner.run_variants(task))
    if oos_cutoff is not None:
        table = rank_variants(table, "return_dd", 1, 30)
    config = RunConfig(("ema50",), "TEST", "1h", None, "1d", "all", "1", exit_mode, "1", 10_000, False, None)

    page = (reports.write_results_html(table, config).parent / "variants" / "000000.html").read_text(encoding="utf-8")

    trade_table = page[page.index(f"<h2>{exit_mode.title()} trades</h2>"):]
    rows = re.findall(r'<tr class="trade-row">(.*?)</tr>', trade_table, re.S)
    assert len(rows) == 2
    if oos_cutoff is None:
        assert "sample" not in page.lower()
    else:
        assert ">Sample</th>" in trade_table
        assert ["in-sample" in row for row in rows] == [True, False]
        assert ["out-of-sample" in row for row in rows] == [False, True]


def test_run_variants_surfaces_strategy_errors_from_mid_batch(monkeypatch, tmp_path, base_data, test_asset_cfg):
    calls = []

    def calculate_metrics(*_args):
        calls.append(True)
        if len(calls) == 2:
            raise ZeroDivisionError("strategy raised on its second variant")
        return {}

    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame(), calculate_metrics=calculate_metrics))

    with pytest.raises(ZeroDivisionError, match="strategy raised on its second variant"):
        runner.run_variants(_task(base_data, tmp_path, test_asset_cfg, variants=((1, "fixed", None), (2, "trailing", None))))

    assert calls == [True, True]


def test_failing_runner_test_reports_its_assertion_instead_of_crashing(pytester):
    repo_root = Path(__file__).resolve().parents[1]
    pytester.makeconftest(f"import sys\nsys.path.insert(0, {str(repo_root)!r})\n")
    pytester.makepyfile(
        test_cached_runner_failure="""
        from types import SimpleNamespace

        import pandas as pd

        import tester_framework.runner as runner
        from tester_framework.costs import AssetCosts, CashPerUnit, Financing, Points
        from tester_framework.models import AssetConfig, Sizing, SizingMode
        from tester_framework.runner import cache_data


        def test_inner_failure_keeps_cached_data_alive(tmp_path, monkeypatch):
            index = pd.date_range("2025-01-02 08:00", periods=4, freq="1h")
            data = pd.DataFrame(
                {
                    "open": [100.0, 100.0, 100.0, 100.0],
                    "high": [100.0, 102.0, 100.0, 100.0],
                    "low": [100.0, 99.5, 100.0, 100.0],
                    "close": [100.0, 101.0, 100.0, 100.0],
                    "volume": [0, 0, 0, 0],
                },
                index=index,
            )
            captured = []

            def generate_signals(frame, **_kwargs):
                captured.append(frame)
                return pd.DataFrame()

            monkeypatch.setattr(
                runner,
                "load_strategy",
                lambda _name: SimpleNamespace(generate_signals=generate_signals),
            )
            asset_cfg = AssetConfig(
                point_value=1.0,
                tick_size=0.1,
                qty_step=1.0,
                min_qty=1.0,
                min_risk_ticks=1,
                costs=AssetCosts(Points(0.0), Points(0.0), CashPerUnit(0.0), Financing.NONE),
                session_timezone="UTC",
                session_start="00:00",
                bars_per_year={"1h": 1716, "1d": 252},
            )
            task = {
                "strategy": "ema50",
                "data_cache": cache_data(data, str(tmp_path), 0),
                "variants": ((1, "fixed", None),),
                "asset": "TEST",
                "asset_cfg": asset_cfg,
                "financing": None,
                "timeframe": "1h",
                "low_timeframe": "1h",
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
                "target_fill": "tick_through",
                "intrabar": "path",
                "strategy_params": {}, "params_label": "", "min_trades": None,
                    }

            rows = runner.run_variants(task)

            # The failure deliberately keeps `captured` referenced; pytest reads
            # this frame's locals while reporting the assertion below.
            assert captured[0].shape == (99, 5), "deliberate inner failure: cached data must stay readable"
            assert rows
        """
    )

    result = pytester.runpytest_subprocess("-q", "-l", "-p", "no:cacheprovider", timeout=60)

    assert result.ret == pytest.ExitCode.TESTS_FAILED, f"inner pytest crashed instead of failing: {result.ret}"
    result.stdout.fnmatch_lines(
        [
            "*AssertionError: deliberate inner failure: cached data must stay readable*",
            "*1 failed*",
        ]
    )


def test_run_variants_closes_trades_at_roll_on_cached_contract_data(monkeypatch, tmp_path, test_asset_cfg):
    data = _target_bars([100.0, 100.0, 100.0, 150.0])
    data.iloc[3, :4] = 150.0
    data["contract"] = ["FUTZ4", "FUTZ4", "FUTZ4", "FUTH5"]
    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame([{"time": data.index[0], "side": "long", "stop": 99.0}])))

    row = runner.run_variants(_task(data, tmp_path, test_asset_cfg))[0]

    (trade,) = decode_analytics(row["_analytics"])["trades"]
    assert (trade["exit_reason"], trade["exit_time"]) == ("roll", pd.Timestamp("2025-01-02 10:00"))


def test_strategy_hooks_receive_the_asset_pip_size(monkeypatch, tmp_path, base_data, test_asset_cfg):
    received = []

    def generate_signals(data, asset, timeframe, params):
        received.append(params["pip_size"])
        return pd.DataFrame()

    def calculate_metrics(data, signals, trades, asset, timeframe, params):
        received.append(params["pip_size"])
        return {}

    monkeypatch.setattr(
        runner,
        "load_strategy",
        lambda _name: SimpleNamespace(generate_signals=generate_signals, calculate_metrics=calculate_metrics),
    )

    runner.run_variants(_task(base_data, tmp_path, replace(test_asset_cfg, pip_size=0.5)))

    assert received == [0.5, 0.5]


def test_metrics_hook_receives_the_sizing_and_the_row_names_it(monkeypatch, tmp_path, base_data, test_asset_cfg):
    received = []

    def calculate_metrics(data, signals, trades, asset, timeframe, params):
        received.append({key: params[key] for key in ("sizing_mode", "sizing_value", "risk_pct")})
        return {}

    monkeypatch.setattr(runner, "load_strategy", _strategy(pd.DataFrame(), calculate_metrics=calculate_metrics))

    (row,) = runner.run_variants(_task(base_data, tmp_path, test_asset_cfg, sizing=Sizing(SizingMode.RISK, 0.5)))

    assert received == [{"sizing_mode": "risk", "sizing_value": 0.5, "risk_pct": 0.5}]
    assert row["Sizing"] == "Risk 0.5%"


def test_ask_prices_reach_the_engine_through_the_cache_and_stay_hidden_from_the_strategy(monkeypatch, tmp_path, test_asset_cfg):
    cfg = replace(test_asset_cfg, costs=replace(test_asset_cfg.costs, spread=DataSpread.BID_ASK))
    index = pd.date_range("2025-01-02 08:00", periods=2, freq="1h", unit="ns")
    data = pd.DataFrame(
        {
            "ask_open": [100.2, 100.2], "ask_high": [100.2, 101.0], "open": [100.0, 100.0], "high": [100.0, 100.4],
            "low": [100.0, 99.0], "close": [100.0, 99.5], "volume": [0, 0], "ask_low": [100.2, 99.2], "ask_close": [100.2, 99.7],
            "contract": ["A", "A"],
        },
        index=index,
    )
    seen = {}

    def record(name):
        return lambda frame, *_args, **_kwargs: seen.setdefault(name, frame.copy())

    def generate_signals(frame, **_kwargs):
        record("signals")(frame)
        return pd.DataFrame([{"time": index[0], "side": "short", "stop": 100.8}])

    monkeypatch.setattr(runner, "load_strategy", lambda _name: SimpleNamespace(generate_signals=generate_signals))
    monkeypatch.setattr(runner, "write_trade_html", lambda frame, *_args: record("chart")(frame) is None or "chart.html")
    monkeypatch.setattr(runner, "strategy_metrics", lambda _strategy, frame, *_args: record("metrics")(frame) is None or {})

    (row,) = runner.run_variants(_task(data, tmp_path, cfg, with_costs=True, trade_html=None))

    assert row["L"] == (1, 1)
    assert row["Return"] == (-0.38, -1.0)
    expected = data.assign(contract=0)[["open", "high", "low", "close", "volume", "contract"]].astype(float)
    for frame in seen.values():
        pd.testing.assert_frame_equal(frame, expected, check_names=False, check_freq=False)
    assert set(seen) == {"signals", "chart", "metrics"}
