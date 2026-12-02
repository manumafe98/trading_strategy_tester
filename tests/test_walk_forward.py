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
import tester_framework.search as search
from tester_framework.cli import RunConfig
from tester_framework.data import resample_data
from tester_framework.settings import TIMEFRAMES
from tests.bundle_pages import table_rows, text_of
from tests.test_in_sample_permutation import _InlineExecutor

PAGE = "walk_forward.html"
WALK_FORWARD_LINK = '<a class="details-link" href="walk_forward.html">Walk-forward</a>\n'
UP, DOWN, FLAT = 0.1, -0.1, 0.0
MONTHLY_DRIFT = {1: UP, 2: UP, 3: DOWN, 4: DOWN, 5: FLAT, 6: UP, 7: UP}


def _config(**overrides) -> RunConfig:
    values = dict(
        strategies=("test",), asset="TEST", high_timeframe="1h", sessions=None, time_period="2025", operation="all",
        risk_reward_ratio="1", exit_mode="fixed", risk="1", capital=10_000, with_costs=False, workers=1, trade_html=0,
    )
    return RunConfig(**(values | overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"walk_forward": "1,1"}, "--walk_forward needs --oos_start or --oos_fraction"),
        *(
            ({"walk_forward": value, "oos_start": "2025-03-01"}, "--walk_forward must be TRAIN,STEP: two positive whole numbers of months")
            for value in ("0,1", "1,0", "3", "a,1", "1.5,1", "3,1,2", "-1,1", "")
        ),
    ],
)
def test_invalid_walk_forward_flags_fail_before_data_loads(monkeypatch, test_asset_cfg, overrides, message):
    strategy = SimpleNamespace(generate_signals=lambda *_args: None)
    monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(cli, "load_strategy", lambda _name: strategy)
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: pytest.fail("outputs must not be cleared"))
    monkeypatch.setattr(cli, "load_data", lambda *_args: pytest.fail("load_data should not be called"))

    with pytest.raises(ValueError, match=message):
        cli.run(_config(**overrides))


def test_the_walk_forward_flag_defaults_off_and_reaches_the_run(monkeypatch):
    configs = []
    monkeypatch.setattr(cli, "run", configs.append)
    monkeypatch.setattr(sys, "argv", ["tester_framework", "--strategies", "ema50"])
    cli.main()
    monkeypatch.setattr(sys, "argv", ["tester_framework", "--strategies", "ema50", "--oos_fraction", "0.3", "--walk_forward", "6,2"])
    cli.main()

    assert configs[0].walk_forward is None
    assert configs[1].walk_forward == "6,2"


def trending_bars(drift_by_month: dict[int, float] = MONTHLY_DRIFT, end: str = "2025-06-21", freq: str = "1h") -> pd.DataFrame:
    index = pd.date_range("2025-01-01", end, freq=freq, inclusive="left")
    drift = index.month.map(drift_by_month).to_numpy(dtype=float)
    zigzag = np.where(index.hour % 2 == 0, 2.0, -1.0)
    steps = np.where(drift == 0, 0.0, np.abs(drift) * zigzag * np.sign(drift))
    closes = 100 + np.cumsum(steps)
    opens = np.r_[100.0, closes[:-1]]
    return pd.DataFrame(
        {"open": opens, "high": np.maximum(opens, closes), "low": np.minimum(opens, closes), "close": closes, "volume": 1},
        index=index,
    ).round(2)


def daily_trend_signals(df, *, params, **_kwargs) -> pd.DataFrame:
    moved = (df["close"] - df["close"].shift(24)).abs() > 0.5
    starts = (df.index.hour == 0) & (df.index.minute == 0) & moved.to_numpy()
    if params["side"] == "late_long":
        starts &= df.index.day >= 24
    times = df.index[starts][:-1]
    side = "short" if params["side"] == "short" else "long"
    direction = 1.0 if side == "long" else -1.0
    return pd.DataFrame({"time": times, "side": side, "stop": df.loc[times, "close"].to_numpy() - direction})


@pytest.fixture
def patched(monkeypatch, tmp_path, test_asset_cfg):
    strategy = SimpleNamespace(generate_signals=daily_trend_signals, PARAMS={"side": "long"})
    for module in (cli, runner, search):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: None)
    monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
    monkeypatch.setattr(cli, "write_results_html", lambda *_args: tmp_path / "index.html")
    return tmp_path


def _walk_forward_config(**overrides) -> RunConfig:
    values = dict(strategy_params="side=long,short", oos_start="2025-03-01", min_trades=5, walk_forward="1,1")
    return _config(**(values | overrides))


def run_walk_forward(monkeypatch, folder, bars, config) -> list[dict[str, str]]:
    monkeypatch.setattr(cli, "load_data", lambda *_args: bars)
    cli.run(config)
    return table_rows((folder / PAGE).read_text(encoding="utf-8"), "windows")


def walk_forward_scores(folder) -> list[dict[str, str]]:
    return table_rows((folder / PAGE).read_text(encoding="utf-8"), "scores")


def curve_point_counts(folder) -> list[int]:
    lines = re.findall(r'<polyline class="line" points="([^"]*)"', (folder / PAGE).read_text(encoding="utf-8"))
    return [len(points.split()) for points in lines]


def chosen_sides(rows: list[dict[str, str]]) -> list[str]:
    return [next((side for side in ("long", "short") if f"side={side}" in row["Chosen variant"]), row["Chosen variant"]) for row in rows]


def test_each_walk_forward_window_trades_the_variant_its_training_window_favours(monkeypatch, patched):
    rows = run_walk_forward(monkeypatch, patched, trending_bars(), _walk_forward_config())

    assert [(row["Strategy"], row["Asset"], row["Window"], row["Training window"]) for row in rows] == [
        ("test", "TEST", "2025-03-01 to 2025-03-31", "2025-02-01 to 2025-02-28"),
        ("test", "TEST", "2025-04-01 to 2025-04-30", "2025-03-01 to 2025-03-31"),
        ("test", "TEST", "2025-05-01 to 2025-05-31", "2025-04-01 to 2025-04-30"),
        ("test", "TEST", "2025-06-01 to 2025-06-20 (partial)", "2025-05-01 to 2025-05-31"),
    ]
    assert chosen_sides(rows) == ["long", "short", "short", "no choice: no variant has 5 training trades"]
    assert rows[3]["Trades"] == "0"


@pytest.mark.parametrize(("min_trades", "chosen"), [(5, "late_long"), (6, "short")])
def test_a_variant_under_the_trade_floor_is_not_chosen_even_with_a_better_training_score(monkeypatch, patched, min_trades, chosen):
    config = _walk_forward_config(strategy_params="side=short,late_long", min_trades=min_trades)

    rows = run_walk_forward(monkeypatch, patched, trending_bars(), config)

    assert f"side={chosen}" in rows[0]["Chosen variant"]


def test_equal_training_scores_go_to_the_variant_the_ranking_puts_first(monkeypatch, patched):
    tables = []

    def results_page(table, *_args):
        tables.append(table)
        return patched / "index.html"

    monkeypatch.setattr(cli, "write_results_html", results_page)
    config = _walk_forward_config(strategy_params="side=late_long,long", select_by="profit_factor")

    rows = run_walk_forward(monkeypatch, patched, trending_bars(), config)

    (table,) = tables
    assert table.loc[table["IS Rank"] == 1, "Params"].item() == ""
    assert "side=long" in rows[0]["Chosen variant"]


CHOICE_COLUMNS = ("Window", "Training window", "Chosen variant")


@pytest.mark.parametrize("select_by", ["return_dd", "sharpe", "return", "profit_factor"])
def test_changing_bars_after_a_window_starts_never_changes_its_choice(monkeypatch, patched, select_by):
    config = _walk_forward_config(min_trades=1, select_by=select_by)
    falling_june = trending_bars(MONTHLY_DRIFT | {6: DOWN})

    rows = run_walk_forward(monkeypatch, patched, trending_bars(), config)
    rows_with_falling_june = run_walk_forward(monkeypatch, patched, falling_june, config)

    assert [[row[column] for column in CHOICE_COLUMNS] for row in rows] == [
        [row[column] for column in CHOICE_COLUMNS] for row in rows_with_falling_june
    ]
    assert rows[3]["Return"] != rows_with_falling_june[3]["Return"]
    assert "no choice" not in rows[3]["Chosen variant"]


@pytest.mark.parametrize(
    ("end", "last_window"), [("2025-06-21", "2025-06-03 to 2025-06-20 (partial)"), ("2025-07-03", "2025-06-03 to 2025-07-02")]
)
def test_windows_start_at_the_cutoff_and_move_to_the_first_market_session_on_or_after_each_walk_forward_window_length(
    monkeypatch, patched, end, last_window
):
    bars = trending_bars(end=end)
    weekdays = bars[bars.index.dayofweek < 5]

    rows = run_walk_forward(monkeypatch, patched, weekdays, _walk_forward_config())

    assert [(row["Window"], row["Training window"]) for row in rows] == [
        ("2025-03-03 to 2025-04-02", "2025-02-03 to 2025-02-28"),
        ("2025-04-03 to 2025-05-02", "2025-03-03 to 2025-04-02"),
        ("2025-05-05 to 2025-06-02", "2025-04-07 to 2025-05-02"),
        (last_window, "2025-05-05 to 2025-06-02"),
    ]


def test_a_training_length_longer_than_the_in_sample_period_is_rejected(monkeypatch, patched):
    monkeypatch.setattr(cli, "load_data", lambda *_args: trending_bars())
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: pytest.fail("outputs must not be cleared"))

    with pytest.raises(ValueError, match="--walk_forward training length of 3 months is longer than the in-sample period"):
        cli.run(_walk_forward_config(walk_forward="3,1"))


def test_a_training_length_equal_to_the_in_sample_period_is_accepted(monkeypatch, patched):
    rows = run_walk_forward(monkeypatch, patched, trending_bars(), _walk_forward_config(walk_forward="2,2"))

    assert [(row["Window"], row["Training window"]) for row in rows] == [
        ("2025-03-01 to 2025-04-30", "2025-01-01 to 2025-02-28"),
        ("2025-05-01 to 2025-06-20 (partial)", "2025-03-01 to 2025-04-30"),
    ]


def test_variants_on_different_low_timeframes_compete_in_one_choice_with_the_same_windows(monkeypatch, patched, test_asset_cfg):
    def short_on_half_hours(df, *, params, **kwargs):
        half_hours = df.index[1] - df.index[0] == pd.Timedelta(minutes=30)
        return daily_trend_signals(df, params={"side": "short" if half_hours else params["side"]}, **kwargs)

    strategy = SimpleNamespace(generate_signals=short_on_half_hours, PARAMS={"side": "long"}, LOW_TIMEFRAME="1h")
    asset_cfg = replace(test_asset_cfg, bars_per_year={"30m": 3_432, "1h": 1_716, "1d": 252})
    for module in (cli, runner, search):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": asset_cfg})
    history = trending_bars(freq="30min")
    loaded = []

    def load(_asset, cfg, timeframe, _period):
        loaded.append(timeframe)
        return resample_data(history, TIMEFRAMES[timeframe], cfg)

    monkeypatch.setattr(cli, "load_data", load)
    cli.run(_walk_forward_config(strategy_params=None, low_timeframe="30m,1h"))
    rows = table_rows((patched / PAGE).read_text(encoding="utf-8"), "windows")

    assert loaded[0] == "30m"
    assert [row["Window"] for row in rows] == [
        "2025-03-01 to 2025-03-31", "2025-04-01 to 2025-04-30", "2025-05-01 to 2025-05-31", "2025-06-01 to 2025-06-20 (partial)",
    ]
    assert ["Low TF 1h" in row["Chosen variant"] for row in rows[:3]] == [True, False, False]
    assert ["Low TF 30m" in row["Chosen variant"] for row in rows[:3]] == [False, True, True]
    (scores,) = walk_forward_scores(patched)
    compounded = np.prod([1 + float(row["Return"].rstrip("%")) / 100 for row in rows if row["Return"]]) - 1
    assert float(scores["Return"].rstrip("%")) == pytest.approx(compounded * 100, abs=0.02)
    assert curve_point_counts(patched) == [31 + 30 + 31 + 20 + 1]


def test_each_variant_is_backtested_once_with_or_without_the_walk_forward(monkeypatch, patched):
    calls = []
    backtest = runner.run_backtest

    def counting(*args, **kwargs):
        calls.append(kwargs["risk_reward_ratio"])
        return backtest(*args, **kwargs)

    monkeypatch.setattr(runner, "run_backtest", counting)

    run_walk_forward(monkeypatch, patched, trending_bars(), _walk_forward_config())
    with_walk_forward = len(calls)
    cli.run(_walk_forward_config(walk_forward=None))

    assert with_walk_forward == len(calls) - with_walk_forward == 2


def _bundle_run(monkeypatch, folder, capsys, name, **overrides):
    tmp_path = folder / name
    monkeypatch.setattr(reports, "ROOT", tmp_path)
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")
    monkeypatch.setattr(cli, "write_results_html", reports.write_results_html)
    monkeypatch.setattr(cli, "reset_output_dirs", reports.reset_output_dirs)
    monkeypatch.setattr(cli, "load_data", lambda *_args: trending_bars())
    monkeypatch.setattr(cli, "load_history", lambda *_args: trending_bars())
    cli.run(_walk_forward_config(trade_html=2, **overrides))
    (bundle,) = (tmp_path / "results").iterdir()
    files = {
        path.relative_to(bundle).as_posix(): re.sub(r"generated [\d: -]+", "", path.read_text(encoding="utf-8"))
        for path in bundle.rglob("*.html")
    }
    console = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(("elapsed", "results"))]
    charts = sorted(path.name for path in (tmp_path / "trades").iterdir())
    return files, console, charts


def test_the_walk_forward_adds_only_its_page_and_link(monkeypatch, patched, capsys):
    files, console, charts = _bundle_run(monkeypatch, patched, capsys, "plain", walk_forward=None)
    files_with_walk_forward, console_with_walk_forward, charts_with_walk_forward = _bundle_run(monkeypatch, patched, capsys, "walk_forward")

    assert files_with_walk_forward.pop(PAGE)
    assert files_with_walk_forward["index.html"].count(WALK_FORWARD_LINK) == 1
    assert "walk_forward" not in files["index.html"]
    files_with_walk_forward["index.html"] = files_with_walk_forward["index.html"].replace(WALK_FORWARD_LINK, "")
    assert (files_with_walk_forward, console_with_walk_forward, charts_with_walk_forward) == (files, console, charts)


def test_a_bias_leaves_the_walk_forward_choices_alone(monkeypatch, patched, capsys):
    files, *_ = _bundle_run(monkeypatch, patched, capsys, "walk_forward")
    files_with_bias, *_ = _bundle_run(monkeypatch, patched, capsys, "bias", bias="close_ema50")

    assert "bias.html" in files_with_bias
    assert files_with_bias[PAGE] == files[PAGE]


def test_an_equal_finite_training_score_goes_to_the_variant_the_ranking_puts_first(monkeypatch, patched):
    tables = []

    def results_page(table, *_args):
        tables.append(table)
        return patched / "index.html"

    monkeypatch.setattr(cli, "write_results_html", results_page)

    rows = run_walk_forward(monkeypatch, patched, trending_bars(), _walk_forward_config(min_trades=1, select_by="return"))

    (table,) = tables
    assert table.loc[table["IS Rank"] == 1, "Params"].item() == ""
    assert "side=long" in rows[3]["Chosen variant"]


SCORE_COLUMNS = ("Return", "Max DD", "Sharpe Ratio", "Return / DD", "Profit Factor")
OOS_SCORE_COLUMNS = ("OOS Return", "OOS Max DD", "OOS Sharpe", "OOS Return / DD", "OOS Profit Factor")


def _shown(column: str, value: float) -> str:
    if np.isnan(value):
        return "N/A"
    return f"{value:.2f}%" if column in ("Return", "Max DD") else f"{value:.2f}"


@pytest.mark.parametrize("with_costs", [False, True])
def test_a_variant_chosen_in_every_window_scores_its_out_of_sample_curve(monkeypatch, patched, cost_asset_cfg, with_costs):
    tables = []

    def results_page(table, *_args):
        tables.append(table)
        return patched / "index.html"

    monkeypatch.setattr(cli, "write_results_html", results_page)
    if with_costs:
        for module in (cli, search):
            monkeypatch.setattr(module, "load_assets", lambda: {"TEST": cost_asset_cfg})
    config = _walk_forward_config(strategy_params=None, min_trades=1, with_costs=with_costs)

    rows = run_walk_forward(monkeypatch, patched, trending_bars(MONTHLY_DRIFT | {5: UP}), config)

    (scores,) = walk_forward_scores(patched)
    ((_, variant),) = tables[0].iterrows()
    assert all("no choice" not in row["Chosen variant"] for row in rows)
    assert [scores[column] for column in SCORE_COLUMNS] == [
        _shown(column, variant["_scores"][oos]) for column, oos in zip(SCORE_COLUMNS, OOS_SCORE_COLUMNS, strict=True)
    ]
    assert scores["Trades"] == str(variant["OOS Trades"])


PRICE_STEPS = {
    "2025-02-12": 105.0, "2025-02-13": 100.0, "2025-03-08": 103.0, "2025-03-09": 100.0, "2025-03-22": 99.8, "2025-03-25": 101.5,
    "2025-03-28": 101.0, "2025-04-03": 101.9, "2025-04-05": 97.0, "2025-04-10": 91.0,
}
HAND_SIGNALS = {
    "a": [("2025-02-10", "long", 99.0), ("2025-03-20", "long", 99.0)],
    "b": [("2025-03-05", "long", 99.5), ("2025-03-20", "short", 102.0)],
}


def stepped_bars(steps: dict[str, float]) -> pd.DataFrame:
    index = pd.date_range("2025-01-01", "2025-06-01", freq="1h", inclusive="left")
    prices = pd.Series(np.nan, index=index)
    prices.iloc[0] = 100.0
    for time, price in sorted(steps.items()):
        prices[pd.Timestamp(time)] = price
    prices = prices.ffill()
    return pd.DataFrame({"open": prices, "high": prices, "low": prices, "close": prices, "volume": 1}, index=index)


def hand_signals(_df, *, params, **_kwargs) -> pd.DataFrame:
    rows = HAND_SIGNALS[params["side"]]
    return pd.DataFrame(
        {"time": [pd.Timestamp(day) for day, _, _ in rows], "side": [side for _, side, _ in rows], "stop": [stop for _, _, stop in rows]}
    )


@pytest.mark.parametrize(
    ("spike", "max_dd", "return_dd"),
    [({}, "0.94%", "5.91"), ({"2025-03-26 06:00": 101.9, "2025-03-26 12:00": 99.5, "2025-03-26 18:00": 101.0}, "2.36%", "2.36")],
    ids=["drawdown across a window boundary", "drawdown inside one market session"],
)
def test_the_walk_forward_curve_matches_a_hand_calculation(monkeypatch, patched, spike, max_dd, return_dd):
    strategy = SimpleNamespace(generate_signals=hand_signals, PARAMS={"side": "a"})
    for module in (cli, runner, search):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    config = _walk_forward_config(strategy_params="side=a,b", min_trades=1, select_by="return", risk_reward_ratio="4")

    rows = run_walk_forward(monkeypatch, patched, stepped_bars(PRICE_STEPS | spike), config)

    assert [(row["Window"], row["Return"], row["Trades"]) for row in rows] == [
        ("2025-03-01 to 2025-03-31", "1.00%", "1"),
        ("2025-04-01 to 2025-04-30", "4.52%", "0"),
        ("2025-05-01 to 2025-05-31", "", "0"),
    ]
    assert chosen_sides(rows)[2].startswith("no choice")
    assert ["side=a" in rows[0]["Chosen variant"], "side=b" in rows[1]["Chosen variant"]] == [True, True]
    (scores,) = walk_forward_scores(patched)
    del scores["Strategy"], scores["Asset"], scores["Sharpe Ratio"]
    assert scores == {
        "Score": "5.57", "Return": "5.57%", "Max DD": max_dd, "Return / DD": return_dd, "Profit Factor": "0.00", "Trades": "1",
        "Open at a boundary": "2",
    }
    page = text_of((patched / PAGE).read_text(encoding="utf-8"))
    assert "no handoff cost is charged" in page
    assert "Position sizes are those of the variant's whole-period backtest" in page
    assert curve_point_counts(patched) == [31 + 30 + 31 + 1]
