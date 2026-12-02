from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

import tester_framework.__main__ as cli
import tester_framework.reports as reports
import tester_framework.runner as runner
from tester_framework.cli import RunConfig
from tests.bundle_pages import text_of

QUARTERS = "Out-of-sample quarters"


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
        strategies=("test",), asset="TEST", high_timeframe="1h", sessions=None, time_period="2025", operation="all",
        risk_reward_ratio="1", exit_mode="fixed", risk="1", capital=10_000, with_costs=False, workers=1, trade_html=0,
        oos_start="2025-02-15",
    )
    return RunConfig(**(values | overrides))


def flat_bars(start="2024-12-01", end="2025-07-10") -> pd.DataFrame:
    index = pd.date_range(start, end, freq="1h", inclusive="left")
    return pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=index)


def with_reach(bars: pd.DataFrame, *, highs=(), lows=()) -> pd.DataFrame:
    bars = bars.copy()
    for time in highs:
        bars.loc[pd.Timestamp(time), "high"] = 101.5
    for time in lows:
        bars.loc[pd.Timestamp(time), "low"] = 98.5
    return bars


def longs_at(*times):
    def generate_signals(df, **_kwargs) -> pd.DataFrame:
        stamps = pd.DatetimeIndex([pd.Timestamp(time) for time in times])
        return pd.DataFrame({"time": stamps, "side": "long", "stop": df.loc[stamps, "close"].to_numpy() - 1.0})

    return generate_signals


@pytest.fixture
def run_bundle(monkeypatch, tmp_path, test_asset_cfg):
    def run(bars, signals, asset_cfg=test_asset_cfg, **overrides):
        strategy = SimpleNamespace(generate_signals=signals)
        for module in (cli, runner):
            monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
        monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": asset_cfg})
        monkeypatch.setattr(cli, "load_data", lambda *_args: bars)
        monkeypatch.setattr(cli, "reset_output_dirs", lambda: None)
        monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
        monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
        monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
        cli.run(_config(**overrides))
        bundle = next(tmp_path.glob("*_results_*"))
        return dict(_keyed_by_is_rank(page.read_text(encoding="utf-8"), page.name) for page in (bundle / "variants").glob("*.html"))

    return run


def _keyed_by_is_rank(page, name):
    rank = re.search(r"IS Rank (\d+)", page)
    return (rank.group(1) if rank else name), page


def quarter_rows(page):
    section = re.search(rf"<section><h2>{QUARTERS}</h2>(.*?)</section>", page, re.S)
    if section is None:
        return None
    return [
        [text_of(cell) for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)]
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", section.group(1), re.S)
    ]


SPANNING_WIN = ("2025-02-14 10:00", "2025-02-17 05:00")
LOSS_ON_FIRST_BAR_OF_Q2 = ("2025-03-31 21:00", "2025-04-01 00:00")
WIN_ON_LAST_BAR_OF_Q2 = ("2025-06-30 10:00", "2025-06-30 23:00")


def test_rank_1_page_shows_out_of_sample_return_trades_and_expectancy_per_quarter(run_bundle):
    bars = with_reach(flat_bars(), highs=(SPANNING_WIN[1], WIN_ON_LAST_BAR_OF_Q2[1]), lows=(LOSS_ON_FIRST_BAR_OF_Q2[1],))
    pages = run_bundle(bars, longs_at(SPANNING_WIN[0], LOSS_ON_FIRST_BAR_OF_Q2[0], WIN_ON_LAST_BAR_OF_Q2[0]))

    assert quarter_rows(pages["1"]) == [
        ["Quarter", "Return", "Trades", "Expectancy"],
        ["2025 Q1 (partial)", "+1.00%", "1", "-1.00R"],
        ["2025 Q2", "-0.02%", "1", "+1.00R"],
        ["2025 Q3 (partial)", "0.00%", "0", ""],
    ]


def test_a_trade_crossing_a_quarter_boundary_counts_in_the_quarter_it_entered(run_bundle):
    bars = with_reach(flat_bars(), highs=("2025-04-01 02:00",))

    page = run_bundle(bars, longs_at("2025-03-31 22:00"))["1"]

    assert [row[0:1] + row[2:] for row in quarter_rows(page)[1:3]] == [["2025 Q1 (partial)", "1", "+1.00R"], ["2025 Q2", "0", ""]]


@pytest.mark.parametrize(
    ("oos_start", "first_quarter"), [("2025-02-15", "2025 Q1 (partial)"), ("2025-01-01", "2025 Q1"), ("2025-04-01", "2025 Q2")]
)
def test_a_first_quarter_is_marked_partial_only_when_the_cutoff_falls_inside_it(run_bundle, oos_start, first_quarter):
    page = run_bundle(with_reach(flat_bars(), highs=("2025-05-02 05:00",)), longs_at("2025-05-02 01:00"), oos_start=oos_start)["1"]

    assert quarter_rows(page)[1][0] == first_quarter


def test_only_the_is_rank_1_variant_page_shows_quarters(run_bundle):
    bars = with_reach(flat_bars(), highs=(SPANNING_WIN[1], WIN_ON_LAST_BAR_OF_Q2[1]), lows=(LOSS_ON_FIRST_BAR_OF_Q2[1],))
    pages = run_bundle(bars, longs_at(SPANNING_WIN[0], LOSS_ON_FIRST_BAR_OF_Q2[0], WIN_ON_LAST_BAR_OF_Q2[0]), risk_reward_ratio="1,2,3")

    assert sorted(pages) == ["1", "2", "3"]
    assert quarter_rows(pages["1"]) is not None
    assert quarter_rows(pages["2"]) is None
    assert quarter_rows(pages["3"]) is None


def test_quarters_follow_the_market_session_in_the_session_timezone(run_bundle, test_asset_cfg):
    new_york = replace(test_asset_cfg, session_timezone="America/New_York", session_start="18:00")
    bars = with_reach(flat_bars(), lows=("2025-04-01 03:00",))

    pages = run_bundle(bars, longs_at("2025-03-31 23:00"), asset_cfg=new_york)

    assert quarter_rows(pages["1"])[1:3] == [["2025 Q1 (partial)", "-1.00%", "1", "-1.00R"], ["2025 Q2", "0.00%", "0", ""]]


def _box_values(page, period):
    box = re.search(rf'<div class="period-box[^"]*"><h2>{period}</h2><dl>(.*?)</dl>', page, re.S).group(1)
    return dict(zip(re.findall(r"<dt>(.*?)</dt>", box), re.findall(r"<dd[^>]*>(.*?)</dd>", box)))


def test_with_costs_the_quarters_are_net_and_compound_to_the_net_out_of_sample_return(run_bundle, cost_asset_cfg):
    bars = with_reach(flat_bars(), highs=(SPANNING_WIN[1], WIN_ON_LAST_BAR_OF_Q2[1]))

    page = run_bundle(bars, longs_at(SPANNING_WIN[0], WIN_ON_LAST_BAR_OF_Q2[0]), asset_cfg=cost_asset_cfg, with_costs=True)["1"]

    header, *rows = quarter_rows(page)
    out_of_sample = _box_values(page, "Out-of-sample")
    compounded = 1.0
    for row in rows:
        compounded *= 1 + float(row[1].rstrip("%")) / 100
    assert header == ["Quarter", "Return net", "Trades", "Expectancy net"]
    assert [row[2:] for row in rows] == [["0", ""], ["1", out_of_sample["Expectancy net"]], ["0", ""]]
    assert out_of_sample["Expectancy net"] != out_of_sample["Expectancy gross"]
    assert (compounded - 1) * 100 == pytest.approx(float(out_of_sample["Return net"].rstrip("%")), abs=0.01)


def test_a_last_quarter_whose_remaining_days_hold_no_market_session_weekday_is_not_partial(run_bundle):
    bars = flat_bars("2024-02-01", "2024-06-29")
    bars = bars[bars.index.dayofweek < 5]

    page = run_bundle(bars, longs_at("2024-05-14 10:00"), oos_start="2024-04-01")["1"]

    assert [row[0] for row in quarter_rows(page)] == ["Quarter", "2024 Q2"]


def test_runs_without_a_split_show_no_quarters(run_bundle):
    pages = run_bundle(with_reach(flat_bars(), highs=(WIN_ON_LAST_BAR_OF_Q2[1],)), longs_at(WIN_ON_LAST_BAR_OF_Q2[0]), oos_start=None)

    assert [quarter_rows(page) for page in pages.values()] == [None]
