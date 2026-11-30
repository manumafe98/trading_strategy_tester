from __future__ import annotations

import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import tester_framework.__main__ as cli
import tester_framework.reports as reports
import tester_framework.runner as runner
from tester_framework.analytics import decode_analytics
from tester_framework.bias_methods import parse_bias_methods
from tester_framework.cli import RunConfig
from tester_framework.costs import DataSpread
from tests.asset_costs import fixed_costs

PERIOD_START = pd.Timestamp("2021-01-01")
HISTORY_START = PERIOD_START - pd.Timedelta(hours=60)
FALL = PERIOD_START + pd.Timedelta(hours=3)
HISTORY_END = PERIOD_START + pd.Timedelta(hours=6)
ROW_NAMES = ["Baseline", "With", "With + flat", "Against", "Flat"]
METHODS = ("close_ema50", "ema_stack", "rsi50", "macd_hist", "previous_range", "vote")
METHODS_WITH_FAR_ROWS = ("close_ema50", "ema_stack", "rsi50", "macd_hist", "vote")


@pytest.fixture
def minute_cfg(test_asset_cfg):
    return replace(test_asset_cfg, bars_per_year={"1m": 100_000, "2m": 50_000, "5m": 20_000, "10m": 10_000, "15m": 7_000, "30m": 3_400, "1h": 1_700, "1d": 252})


def rising_with_a_fall(start=HISTORY_START) -> pd.DataFrame:
    index = pd.date_range(start, HISTORY_END, freq="1min", inclusive="left")
    closes = 10_000 + np.arange(len(index)) * 0.1 - np.where(index < FALL, 0.0, 1_000.0)
    return pd.DataFrame(
        {"open": closes, "high": closes + 0.5, "low": closes - 0.5, "close": closes, "volume": 1}, index=index
    ).round(1)


def with_ask(bars: pd.DataFrame, spread) -> pd.DataFrame:
    return bars.assign(**{f"ask_{price}": bars[price] + spread for price in ("open", "high", "low", "close")})


def hourly_longs(df, **_kwargs) -> pd.DataFrame:
    times = df.index[df.index.minute == 30]
    return pd.DataFrame({"time": times, "side": "long", "stop": df.loc[times, "close"].to_numpy() - 2.0})


class _Done:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class _InlineExecutor:
    def __init__(self, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def submit(self, function, task):
        return _Done(function(task))


def _config(**overrides) -> RunConfig:
    values = dict(
        strategies=("test",), asset="TEST", high_timeframe="5m", sessions=None, time_period="2021", operation="all",
        risk_reward_ratio="1", exit_mode="fixed", risk="1", capital=10_000, with_costs=False, workers=1, trade_html=None,
    )
    return RunConfig(**(values | overrides))


@pytest.fixture
def run(monkeypatch, tmp_path, minute_cfg):
    def run_config(bars, cfg=minute_cfg, generate=hourly_longs, hooks=None, **overrides):
        data_dir = tmp_path / "data"
        folder = data_dir / "forex" / "TEST"
        folder.mkdir(parents=True, exist_ok=True)
        bars.to_csv(folder / "TEST.csv", index_label="timestamp")
        monkeypatch.setenv("TESTER_DATA_DIR", str(data_dir))
        cli.read_local_csv.cache_clear()
        seen, rows = [], []
        strategy = SimpleNamespace(
            generate_signals=lambda df, **kwargs: seen.append((df.index[0], df.index[-1])) or generate(df, **kwargs),
            **(hooks or {}),
        )
        monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": cfg})
        monkeypatch.setattr(cli, "load_strategy", lambda _name: strategy)
        monkeypatch.setattr(runner, "load_strategy", lambda _name: strategy)
        monkeypatch.setattr(reports, "ROOT", tmp_path)
        monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path / "results")
        monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")
        monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
        monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
        monkeypatch.setattr(cli, "run_variants", lambda task: rows.extend(batch := runner.run_variants(task)) or batch)
        cli.run(_config(**overrides))
        (bundle,) = (tmp_path / "results").iterdir()
        return SimpleNamespace(rows=rows, seen=seen, bundle=bundle, trades_dir=tmp_path / "trades")

    return run_config


def page_rows(bundle) -> list[dict[str, str]]:
    html = (bundle / "bias.html").read_text(encoding="utf-8")
    headers = re.findall(r"<th>(.*?)</th>", html)
    return [dict(zip(headers, re.findall(r"<td>(.*?)</td>", row))) for row in re.findall(r"<tr[^>]*>(<td>.*?)</tr>", html)]


@pytest.mark.parametrize(
    ("high_timeframe", "near", "far"),
    [
        ("1m", "5m", "15m"), ("2m", "15m", "1h"), ("5m", "15m", "1h"), ("10m", "1h", "4h"),
        ("15m", "1h", "4h"), ("30m", "4h", "1d"), ("1h", "4h", "1d"), ("1d", "1w", "1mo"),
    ],
)
def test_bias_page_shows_every_row_of_the_near_and_far_bias_timeframes(run, high_timeframe, near, far):
    result = run(rising_with_a_fall(), high_timeframe=high_timeframe, bias="close_ema50")

    rows = page_rows(result.bundle)
    assert [(row["Bias TF"], row["Row"]) for row in rows] == [(bias_timeframe, name) for bias_timeframe in (near, far) for name in ROW_NAMES]
    assert [row["Method"] for row in rows] == ["", *["close_ema50"] * 4] * 2
    assert {(row["Strategy"], row["Asset"], row["High TF"], row["RR"], row["Exit Mode"]) for row in rows} == {
        ("test", "TEST", high_timeframe, "1", "fixed")
    }


def row_labels(bias_timeframe, *methods) -> list[tuple[str, str, str]]:
    return [(bias_timeframe, "", "Baseline"), *((bias_timeframe, method, name) for method in methods for name in ROW_NAMES[1:])]


def labels(rows) -> list[tuple[str, str, str]]:
    return [(row["Bias TF"], row["Method"], row["Row"]) for row in rows]


@pytest.mark.parametrize(
    ("high_timeframe", "near", "far"),
    [
        ("1m", "5m", "15m"), ("2m", "15m", "1h"), ("5m", "15m", "1h"), ("10m", "1h", "4h"),
        ("15m", "1h", "4h"), ("30m", "4h", "1d"), ("1h", "4h", "1d"), ("1d", "1w", "1mo"),
    ],
)
def test_all_methods_share_one_baseline_and_previous_range_has_far_rows_only_for_the_1d_high_timeframe(run, high_timeframe, near, far):
    result = run(rising_with_a_fall(), high_timeframe=high_timeframe, bias="all")

    far_methods = METHODS if high_timeframe == "1d" else METHODS_WITH_FAR_ROWS
    assert labels(page_rows(result.bundle)) == row_labels(near, *METHODS) + row_labels(far, *far_methods)
    assert f">{len(METHODS) + len(far_methods)} method and bias timeframe pairs compared per variant<" in (
        result.bundle / "bias.html"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize("method", METHODS_WITH_FAR_ROWS)
def test_a_named_method_has_its_own_rows_on_both_bias_timeframes(run, method):
    rows = page_rows(run(rising_with_a_fall(), bias=method).bundle)

    assert labels(rows) == row_labels("15m", method) + row_labels("1h", method)


@pytest.mark.parametrize(("high_timeframe", "near", "far"), [("5m", "15m", None), ("1d", "1w", "1mo")])
def test_previous_range_alone_has_no_far_baseline_for_an_intraday_high_timeframe(run, high_timeframe, near, far):
    rows = page_rows(run(rising_with_a_fall(), high_timeframe=high_timeframe, bias="previous_range").bundle)

    assert labels(rows) == row_labels(near, "previous_range") + (row_labels(far, "previous_range") if far else [])


def test_previous_range_is_near_for_one_high_timeframe_and_has_no_rows_where_the_same_bias_timeframe_is_far(run):
    rows = page_rows(run(rising_with_a_fall(), high_timeframe="5m,10m", bias="previous_range").bundle)

    assert {(row["High TF"], row["Bias TF"]) for row in rows} == {("5m", "15m"), ("10m", "1h")}


def test_listing_previous_range_changes_no_baseline(run):
    bars = rising_with_a_fall(PERIOD_START - pd.Timedelta(hours=23))

    def baselines(bias):
        return [row for row in page_rows(run(bars, bias=bias).bundle) if row["Row"] == "Baseline"]

    without = baselines("close_ema50")

    assert [row["Unavailable"] for row in without] == ["6", "6"]
    assert baselines("close_ema50,previous_range") == without
    assert baselines("previous_range") == without[:1]


def test_rows_follow_the_order_methods_are_listed_in_without_duplicates(run):
    rows = page_rows(run(rising_with_a_fall(), bias="rsi50,close_ema50,rsi50").bundle)

    assert labels(rows) == row_labels("15m", "rsi50", "close_ema50") + row_labels("1h", "rsi50", "close_ema50")


def test_vote_rows_are_the_same_whatever_other_methods_are_listed(run):
    def vote_rows(bias):
        rows = page_rows(run(rising_with_a_fall(), bias=bias).bundle)
        return [row for row in rows if row["Method"] == "vote"]

    alone = vote_rows("vote")

    assert labels(alone) == row_labels("15m", "vote")[1:] + row_labels("1h", "vote")[1:]
    assert vote_rows("close_ema50,vote") == vote_rows("all") == alone


def test_bias_from_history_before_the_period_is_available_from_its_first_bar_and_the_period_does_not_move(run):
    result = run(rising_with_a_fall(), bias="close_ema50")

    assert result.seen == [(PERIOD_START, HISTORY_END - pd.Timedelta(minutes=5))]
    rows = page_rows(result.bundle)
    assert [int(row["Signals"]) for row in rows] == [6, 3, 3, 3, 0, 6, 4, 4, 2, 0]
    assert {row["Unavailable"] for row in rows} == {"0"}


@pytest.mark.parametrize(("bars_before_the_first_signal", "near_unavailable"), [(49, "1"), (50, "0")])
def test_a_signal_is_unavailable_until_fifty_bias_bars_have_closed(run, bars_before_the_first_signal, near_unavailable):
    first_signal = PERIOD_START + pd.Timedelta(minutes=30)
    start = first_signal - pd.Timedelta(minutes=15 * (bars_before_the_first_signal - 1))
    bars = rising_with_a_fall(start)
    a_day_earlier = bars.iloc[:15].set_axis(pd.date_range("2020-12-30", periods=15, freq="1min"))

    result = run(pd.concat([a_day_earlier, bars]), bias="close_ema50")

    assert [row["Unavailable"] for row in page_rows(result.bundle)] == [near_unavailable] * 5 + ["6"] * 5


def test_4h_and_1d_bias_bars_are_available_from_history_before_the_period(run):
    result = run(rising_with_a_fall(PERIOD_START - pd.Timedelta(days=50)), high_timeframe="30m", bias="close_ema50")

    rows = page_rows(result.bundle)
    assert {row["Unavailable"] for row in rows} == {"0"}
    assert [int(row["Signals"]) for row in rows] == [6, 4, 4, 2, 0, 6, 6, 6, 0, 0]


def rising(start, end, frequency) -> pd.DataFrame:
    index = pd.date_range(start, end, freq=frequency, inclusive="left")
    closes = 10_000 + np.arange(len(index)) * 1.0
    return pd.DataFrame({"open": closes, "high": closes + 0.5, "low": closes - 0.5, "close": closes, "volume": 1}, index=index)


def longs_at(times, df) -> pd.DataFrame:
    return pd.DataFrame({"time": times, "side": "long", "stop": df.loc[times, "close"].to_numpy() - 2.0})


def test_1mo_rows_show_the_signals_before_fifty_months_closed_as_unavailable_while_1w_rows_have_none(run):
    bars = rising("2017-03-01", "2022-01-01", "1D")

    result = run(bars, generate=lambda df, **_: longs_at(df.index, df), high_timeframe="1d", bias="close_ema50")

    rows = page_rows(result.bundle)
    assert [row["Unavailable"] for row in rows] == ["0"] * 5 + ["120"] * 5
    assert [int(row["Signals"]) for row in rows] == [365, 365, 365, 0, 0, 245, 245, 245, 0, 0]


def test_a_1d_high_timeframe_signal_reads_its_1w_bias_at_the_start_of_its_low_timeframe_bar(run):
    bars = rising("2019-12-30", "2021-07-01", "1h")
    bars.loc["2021-06-06 12:00":, ["open", "high", "low", "close"]] -= 9_000
    around_week_close = pd.DatetimeIndex(["2021-06-06 23:00", "2021-06-07 00:00"])

    result = run(
        bars, generate=lambda df, **_: longs_at(around_week_close, df), hooks={"LOW_TIMEFRAME": "1h"}, high_timeframe="1d", bias="close_ema50"
    )

    rows = page_rows(result.bundle)
    assert [(row["Bias TF"], row["Row"], row["Signals"], row["Unavailable"]) for row in rows[:5]] == [
        ("1w", "Baseline", "2", "0"), ("1w", "With", "1", "0"), ("1w", "With + flat", "1", "0"), ("1w", "Against", "1", "0"),
        ("1w", "Flat", "0", "0"),
    ]
    assert {(row["Bias TF"], row["Unavailable"]) for row in rows[5:]} == {("1mo", "2")}


def test_bars_after_the_loaded_period_change_no_row(run):
    bars = rising_with_a_fall()
    later = bars.iloc[:600].set_axis(pd.date_range("2022-01-01", periods=600, freq="1min"))

    without = page_rows(run(bars, bias="close_ema50").bundle)

    assert page_rows(run(pd.concat([bars, later]), bias="close_ema50").bundle) == without


def test_ask_prices_change_no_bias_value_with_or_without_costs(run, minute_cfg):
    cfg = replace(minute_cfg, costs=replace(fixed_costs(), spread=DataSpread.BID_ASK))
    bars = rising_with_a_fall()
    wide = np.where(bars.index < PERIOD_START, 500.0, 0.2)

    def signals(bars, **overrides):
        return [(row["Row"], row["Signals"], row["Unavailable"]) for row in page_rows(run(bars, cfg=cfg, bias="all", **overrides).bundle)]

    expected = signals(bars)
    for with_costs in (False, True):
        assert signals(with_ask(bars, 0.2), with_costs=with_costs) == expected
        assert signals(with_ask(bars, pd.Series(wide, index=bars.index)), with_costs=with_costs) == expected


def without_generated_time(path) -> str:
    return re.sub(r"generated [\d: -]+", "", path.read_text(encoding="utf-8"))


def test_bias_adds_only_its_page_and_link_and_leaves_every_normal_result_unchanged(run, capsys):
    overrides = {"risk_reward_ratio": "1,2,3", "exit_mode": "all", "max_variants": 7}
    bars = rising_with_a_fall(PERIOD_START - pd.Timedelta(hours=48))

    def outcome(**bias):
        result = run(bars, **overrides, **bias)
        files = {path.relative_to(result.bundle).as_posix(): without_generated_time(path) for path in result.bundle.rglob("*.html")}
        console = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(("elapsed", "results"))]
        analytics = [str(decode_analytics(row.pop("_analytics"))) for row in result.rows]
        bias_rows = [row.pop("_bias", None) for row in result.rows]
        charts = sorted(path.name for path in result.trades_dir.iterdir())
        return bias_rows, (str(result.rows), analytics, charts, console), files

    no_bias_rows, normal, files = outcome()
    bias_rows, normal_with_bias, files_with_bias = outcome(bias="all")

    assert no_bias_rows == [None] * 7
    assert [len(rows) for rows in bias_rows] == [46] * 7
    assert normal_with_bias == normal
    assert files_with_bias.pop("bias.html")
    link = '<a class="details-link" href="bias.html">Bias</a>\n'
    assert files_with_bias["index.html"].count(link) == 1
    assert "bias" not in files["index.html"].lower()
    files_with_bias["index.html"] = files_with_bias["index.html"].replace(link, "")
    assert files_with_bias == files


def test_bias_page_lists_the_variants_in_the_order_of_the_results_page(run):
    result = run(rising_with_a_fall(), risk_reward_ratio="3,1,2", bias="close_ema50")

    html = (result.bundle / "index.html").read_text(encoding="utf-8")
    ratios = re.findall(r'data-rr="(.*?)"', html)
    assert [row["RR"] for row in page_rows(result.bundle)] == [ratio for ratio in ratios for _ in range(10)]


def test_each_high_timeframe_reads_its_own_bias_timeframes_from_shared_data(run):
    result = run(rising_with_a_fall(), high_timeframe="1m,5m", bias="close_ema50")

    assert [(row["High TF"], row["Bias TF"]) for row in page_rows(result.bundle)[::5]] in (
        [("1m", "5m"), ("1m", "15m"), ("5m", "15m"), ("5m", "1h")],
        [("5m", "15m"), ("5m", "1h"), ("1m", "5m"), ("1m", "15m")],
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"bias": "close_ema20"}, "--bias must use close_ema50, ema_stack, rsi50, macd_hist, previous_range, vote, or all; got: close_ema20"),
        ({"bias": "close_ema50,nope"}, "--bias must use close_ema50, ema_stack, rsi50, macd_hist, previous_range, vote, or all; got: nope"),
        ({"bias": "all,nope"}, "--bias must use close_ema50, ema_stack, rsi50, macd_hist, previous_range, vote, or all; got: nope"),
        ({"bias": ","}, "--bias must use close_ema50, ema_stack, rsi50, macd_hist, previous_range, vote, or all; got: ,"),
        ({"bias": "close_ema50", "oos_start": "2021-01-02"}, "--bias cannot be combined with a split"),
        ({"bias": "close_ema50", "oos_fraction": 0.5}, "--bias cannot be combined with a split"),
    ],
)
def test_run_rejects_an_unsupported_bias_before_loading_data(monkeypatch, minute_cfg, overrides, message):
    monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": minute_cfg})
    monkeypatch.setattr(cli, "load_strategy", lambda _name: SimpleNamespace(generate_signals=None))
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: pytest.fail("outputs must not be cleared"))
    monkeypatch.setattr(cli, "load_data", lambda *_args: pytest.fail("load_data should not be called"))

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        cli.run(_config(**overrides))


def test_bias_methods_drop_duplicates_and_all_lists_every_method():
    assert parse_bias_methods(None) == ()
    assert parse_bias_methods("close_ema50, close_ema50") == ("close_ema50",)
    assert parse_bias_methods("vote,close_ema50, vote,macd_hist,close_ema50") == ("vote", "close_ema50", "macd_hist")
    assert parse_bias_methods("all") == parse_bias_methods("close_ema50,all") == METHODS


def test_bias_flag_defaults_off_and_maps_to_config(monkeypatch):
    configs = []
    monkeypatch.setattr(cli, "run", configs.append)
    monkeypatch.setattr(sys, "argv", ["tester_framework", "--strategies", "ema50"])
    cli.main()
    monkeypatch.setattr(sys, "argv", ["tester_framework", "--strategies", "ema50", "--bias", "close_ema50"])
    cli.main()

    assert [config.bias for config in configs] == [None, "close_ema50"]
