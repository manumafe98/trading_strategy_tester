from __future__ import annotations

import math
import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

import tester_framework.__main__ as cli
import tester_framework.in_sample_permutation as in_sample_permutation
import tester_framework.out_of_sample_permutation as out_of_sample_permutation
import tester_framework.reports as reports
import tester_framework.runner as runner
import tester_framework.search as search
from tester_framework.cli import RunConfig
from tester_framework.out_of_sample_permutation import OutOfSampleScore
from tests.bundle_pages import table_rows, text_of
from tester_framework.costs import DataSpread
from tester_framework.data import ASK_COLUMNS, resample_data
from tester_framework.settings import TIMEFRAMES
from tests.asset_costs import fixed_costs
from tests.test_in_sample_permutation import _InlineExecutor, half_hour_history, histogram, longs_every_six_hours, wandering_bars

CUTOFF = "2025-01-08"
PAGE = "out_of_sample_permutation.html"
PERMUTED_VOLUME = 1000
OUT_OF_SAMPLE_LINK = '<a class="details-link" href="out_of_sample_permutation.html">Out-of-sample permutation test</a>\n'
IN_SAMPLE_LINK = '<a class="details-link" href="in_sample_permutation.html">In-sample permutation test</a>\n'


def _config(**overrides) -> RunConfig:
    values = dict(
        strategies=("test",), asset="TEST", high_timeframe="1h", sessions=None, time_period="2025", operation="all",
        risk_reward_ratio="1,2,3", exit_mode="fixed", risk="1", capital=10_000, with_costs=False, workers=1, trade_html=0,
    )
    return RunConfig(**(values | overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"oos_permutations": 10}, "--oos_permutations needs --oos_start or --oos_fraction"),
        ({"oos_permutations": 0, "oos_fraction": 0.3}, "--oos_permutations must be a positive integer"),
        ({"oos_permutations": 10, "oos_fraction": 0.3, "permutation_scheme": "dice"}, "--permutation_scheme must be one of"),
        ({"oos_permutations": 10, "oos_fraction": 0.3, "permutation_seed": -1}, "--permutation_seed must be a non-negative integer"),
        (
            {"permutation_seed": 3},
            "--permutation_scheme and --permutation_seed need --permutations, --oos_permutations or --walk_forward_permutations",
        ),
        (
            {"oos_permutations": 10, "oos_fraction": 0.3, "low_timeframe": "10m,15m"},
            "Missing bars_per_year for TEST 5m, the permuted timeframe",
        ),
    ],
)
def test_invalid_out_of_sample_permutation_flags_fail_before_data_loads(monkeypatch, test_asset_cfg, overrides, message):
    strategy = SimpleNamespace(generate_signals=lambda *_args: None, LOW_TIMEFRAME="1h")
    asset_cfg = replace(test_asset_cfg, bars_per_year={"10m": 10_296, "15m": 6_864, "30m": 3_432, "1h": 1_716, "1d": 252})
    monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": asset_cfg})
    monkeypatch.setattr(cli, "load_strategy", lambda _name: strategy)
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: pytest.fail("outputs must not be cleared"))
    monkeypatch.setattr(cli, "load_data", lambda *_args: pytest.fail("load_data should not be called"))

    with pytest.raises(ValueError, match=message):
        cli.run(_config(**overrides))


@pytest.fixture
def patched(monkeypatch, tmp_path, test_asset_cfg):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours)
    for module in (cli, runner, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: None)
    monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
    monkeypatch.setattr(cli, "write_results_html", lambda *_args: tmp_path / "index.html")
    return tmp_path


def run_test(monkeypatch, folder, bars, config) -> list[dict[str, str]]:
    monkeypatch.setattr(cli, "load_data", lambda *_args: bars)
    cli.run(config)
    return table_rows((folder / PAGE).read_text(encoding="utf-8"), "scorecard")


def _split_config(**overrides) -> RunConfig:
    return _config(oos_start=CUTOFF, min_trades=5, **overrides)


def controlled_results(monkeypatch, real, permuted):
    def marked(bars, _cfg, *, number, **_kwargs):
        return bars.assign(volume=PERMUTED_VOLUME + number)

    def results(_task, _strategy, data, _score):
        marker = int(data["volume"].iloc[-1])
        return real if marker < PERMUTED_VOLUME else permuted[marker - PERMUTED_VOLUME - 1]

    monkeypatch.setattr(out_of_sample_permutation, "permuted_bars", marked)
    monkeypatch.setattr(out_of_sample_permutation, "out_of_sample_results", results)


def test_the_p_value_counts_permutations_that_reach_the_real_out_of_sample_score(monkeypatch, patched):
    permuted = [
        OutOfSampleScore(0, math.nan, 2.0), OutOfSampleScore(3, 2.0, 1.0), OutOfSampleScore(3, 1.0, 1.0),
        OutOfSampleScore(3, 0.5, 1.0), OutOfSampleScore(3, math.nan, 1.0), OutOfSampleScore(3, math.nan, -1.0),
    ]
    controlled_results(monkeypatch, OutOfSampleScore(5, 1.0, 3.0), permuted)

    rows = run_test(monkeypatch, patched, wandering_bars(), _split_config(oos_permutations=len(permuted)))

    assert [(row["Strategy"], row["Asset"], row["Real Return / DD"], row["p-value"], row["N"]) for row in rows] == [
        ("test", "TEST", "1.0000", "0.5714", "6"),
    ]


@pytest.mark.parametrize(
    ("real", "min_trades", "reason"),
    [
        (OutOfSampleScore(5, 1.0, 3.0), 500, "no p-value: no variant has 500 in-sample trades"),
        (OutOfSampleScore(0, math.nan, 0.0), 5, "no p-value: the variant has no out-of-sample trades"),
        (OutOfSampleScore(4, math.nan, 2.0), 5, "no p-value: the real out-of-sample Return / DD is undefined"),
    ],
)
def test_a_real_run_without_a_score_gives_no_p_value_and_says_why(monkeypatch, patched, real, min_trades, reason):
    controlled_results(monkeypatch, real, [OutOfSampleScore(3, 2.0, 1.0)] * 3)

    rows = run_test(monkeypatch, patched, wandering_bars(), _config(oos_start=CUTOFF, min_trades=min_trades, oos_permutations=3))

    assert (rows[0]["Real Return / DD"], rows[0]["p-value"]) == ("", reason)


def recorded_runs(monkeypatch) -> list[tuple[dict, pd.DataFrame]]:
    runs = []

    def recording(task, strategy, data, score):
        runs.append((task, data))
        return runner.out_of_sample_results(task, strategy, data, score)

    monkeypatch.setattr(out_of_sample_permutation, "out_of_sample_results", recording)
    return runs


def test_in_sample_bars_stay_real_in_every_permutation_while_out_of_sample_bars_change(monkeypatch, patched):
    runs = recorded_runs(monkeypatch)
    bars = wandering_bars()

    run_test(monkeypatch, patched, bars, _split_config(oos_permutations=4))

    cutoff = int(bars.index.searchsorted(pd.Timestamp(CUTOFF)))
    real, *permuted = [data for _task, data in runs]
    assert len(permuted) == 4
    for data in permuted:
        assert data.iloc[:cutoff].equals(real.iloc[:cutoff])
        assert not data.iloc[cutoff:].equals(real.iloc[cutoff:])
    assert real[["open", "high", "low", "close"]].to_numpy().tolist() == bars[["open", "high", "low", "close"]].to_numpy().tolist()


def test_only_the_in_sample_rank_one_variant_is_backtested_even_when_another_does_better_out_of_sample(monkeypatch, patched):
    runs = recorded_runs(monkeypatch)
    tables = []

    def results_page(table, *_args):
        tables.append(table)
        return patched / "index.html"

    monkeypatch.setattr(cli, "write_results_html", results_page)

    rows = run_test(monkeypatch, patched, wandering_bars(), _config(oos_start="2025-01-06", min_trades=5, oos_permutations=3))

    (table,) = tables
    in_sample_best = table.loc[table["IS Rank"] == 1, "RR"].item()
    assert table.loc[table["OOS Rank"] == 1, "RR"].item() != in_sample_best
    assert {task["variants"] for task, _data in runs} == {((float(in_sample_best), "fixed", None),)}
    assert len(runs) == 4
    assert rows[0]["Variant"] == f"High TF 1h | Low TF 1h | RR {in_sample_best}R | Exit Mode fixed | Sizing Risk 1%"
    rank_one = table[table["IS Rank"] == 1].iloc[0]
    assert (rows[0]["OOS Trades"], rows[0]["Real Return / DD"]) == (
        str(rank_one["OOS Trades"]), f"{rank_one['_scores']['OOS Return / DD']:.4f}",
    )


def test_each_low_timeframe_is_built_from_one_permutation_with_its_cutoff_at_the_out_of_sample_start(
    monkeypatch, patched, test_asset_cfg
):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours, LOW_TIMEFRAME="1h")
    asset_cfg = replace(test_asset_cfg, bars_per_year={"30m": 3_432, "1h": 1_716, "1d": 252})
    for module in (cli, runner, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": asset_cfg})
    history = half_hour_history()
    monkeypatch.setattr(cli, "load_data", lambda _asset, cfg, timeframe, _period: resample_data(history, TIMEFRAMES[timeframe], cfg))
    runs = recorded_runs(monkeypatch)

    cli.run(_config(oos_permutations=3, low_timeframe="30m,1h", oos_fraction=0.5, min_trades=1))

    assert [task["low_timeframe"] for task, _data in runs] == ["1h"] * 4
    for task, data in runs:
        real = resample_data(history, TIMEFRAMES[task["low_timeframe"]], asset_cfg)
        assert data.index[task["oos_cutoff"]] == pd.Timestamp("2025-01-08")
        prices = ["open", "high", "low", "close"]
        assert data.iloc[: task["oos_cutoff"]][prices].equals(real[real.index < "2025-01-08"][prices])


def test_the_out_of_sample_permutation_test_adds_only_its_page_and_link_and_both_tests_can_run_together(
    monkeypatch, tmp_path, test_asset_cfg, capsys
):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours)
    for module in (cli, runner, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, in_sample_permutation, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(cli, "load_data", lambda *_args: wandering_bars())
    monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
    monkeypatch.setattr(reports, "ROOT", tmp_path)
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")

    def outcome(**overrides):
        cli.run(_split_config(trade_html=None, **overrides))
        (bundle,) = (tmp_path / "results").iterdir()
        files = {
            path.relative_to(bundle).as_posix(): re.sub(r"generated [\d: -]+", "", path.read_text(encoding="utf-8"))
            for path in bundle.rglob("*.html")
        }
        console = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(("elapsed", "results"))]
        charts = sorted(path.name for path in (tmp_path / "trades").iterdir())
        return files, console, charts

    files, console, charts = outcome()
    files_with_test, console_with_test, charts_with_test = outcome(oos_permutations=3, permutation_scheme="free", permutation_seed=4)
    files_with_both, *_ = outcome(oos_permutations=3, permutations=2)

    assert files_with_test.pop(PAGE)
    assert files_with_test["index.html"].count(OUT_OF_SAMPLE_LINK) == 1
    assert "permutation" not in files["index.html"].lower()
    files_with_test["index.html"] = files_with_test["index.html"].replace(OUT_OF_SAMPLE_LINK, "")
    assert (files_with_test, console_with_test, charts_with_test) == (files, console, charts)
    assert {"in_sample_permutation.html", PAGE} <= set(files_with_both)
    assert files_with_both["index.html"].count(IN_SAMPLE_LINK) == files_with_both["index.html"].count(OUT_OF_SAMPLE_LINK) == 1


def test_the_scorecard_shows_the_test_context(monkeypatch, patched):
    config = _split_config(oos_permutations=4, permutation_scheme="free", permutation_seed=11)

    rows = run_test(monkeypatch, patched, wandering_bars(), config)

    assert {key: rows[0][key] for key in ("N", "Scheme", "Seed", "Out-of-sample period")} == {
        "N": "4", "Scheme": "free", "Seed": "11", "Out-of-sample period": "2025-01-08 00:00 to 2025-01-10 23:00 UTC",
    }
    assert int(rows[0]["OOS Trades"]) > 0


@pytest.mark.parametrize(("count", "warned"), [(99, True), (100, False)])
def test_the_run_prints_the_backtests_it_adds_and_warns_below_100_permutations(monkeypatch, patched, capsys, count, warned):
    controlled_results(monkeypatch, OutOfSampleScore(5, 1.0, 3.0), [OutOfSampleScore(3, 2.0, 1.0)] * count)

    run_test(monkeypatch, patched, wandering_bars(), _split_config(strategies=("test", "other"), oos_permutations=count))

    errors = capsys.readouterr().err
    assert f"out-of-sample permutation test: {count} permutations, up to {2 * (count + 1)} more backtests" in errors
    assert ("warning: fewer than 100 out-of-sample permutations give a coarse p-value" in errors) == warned


def test_the_out_of_sample_permutation_flag_defaults_off_and_shares_scheme_and_seed(monkeypatch):
    configs = []
    monkeypatch.setattr(cli, "run", configs.append)
    monkeypatch.setattr(sys, "argv", ["tester_framework", "--strategies", "ema50"])
    cli.main()
    argv = [
        "tester_framework", "--strategies", "ema50", "--oos_fraction", "0.3", "--oos_permutations", "20",
        "--permutation_scheme", "free", "--permutation_seed", "7",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()

    assert configs[0].oos_permutations is None
    assert (configs[1].oos_permutations, configs[1].permutation_scheme, configs[1].permutation_seed) == (20, "free", 7)


def histogram_counts(figure: str) -> int:
    return sum(int(count) for count in re.findall(r"<title>(\d+) permutations? from", figure))


def test_each_strategy_and_asset_has_a_histogram_of_permuted_out_of_sample_scores_with_a_line_at_the_real_score(
    monkeypatch, patched
):
    permuted = [
        OutOfSampleScore(0, math.nan, 2.0), OutOfSampleScore(3, 2.0, 1.0), OutOfSampleScore(3, 1.0, 1.0),
        OutOfSampleScore(3, 0.5, 1.0), OutOfSampleScore(3, math.nan, 1.0), OutOfSampleScore(3, math.nan, -1.0),
    ]
    controlled_results(monkeypatch, OutOfSampleScore(5, 1.0, 3.0), permuted)

    run_test(monkeypatch, patched, wandering_bars(), _split_config(strategies=("test", "other"), oos_permutations=len(permuted)))

    html = (patched / PAGE).read_text(encoding="utf-8")
    assert len(re.findall(r"<figure", html)) == 2
    for strategy in ("test", "other"):
        figure = histogram(html, strategy, "TEST")
        assert histogram_counts(figure) == 3
        assert re.search(r"<title>Real Return / DD 1\.0000</title>", figure)
        assert "3 of 6 permutations drawn, 3 without a score" in text_of(figure)


@pytest.mark.parametrize(
    ("real", "min_trades", "drawn"),
    [(OutOfSampleScore(5, 1.0, 3.0), 500, 0), (OutOfSampleScore(0, math.nan, 0.0), 5, 3), (OutOfSampleScore(4, math.nan, 2.0), 5, 3)],
)
def test_a_real_run_without_a_p_value_draws_no_real_score_line(monkeypatch, patched, real, min_trades, drawn):
    controlled_results(monkeypatch, real, [OutOfSampleScore(3, 2.0, 1.0)] * 3)

    run_test(monkeypatch, patched, wandering_bars(), _config(oos_start=CUTOFF, min_trades=min_trades, oos_permutations=3))

    figure = histogram((patched / PAGE).read_text(encoding="utf-8"), "test", "TEST")
    assert "Real " not in figure
    assert histogram_counts(figure) == drawn
    assert f"{drawn} of 3 permutations drawn" in text_of(figure)


def test_with_costs_a_bid_ask_asset_keeps_its_ask_prices_in_resampled_out_of_sample_permutation_bars(
    monkeypatch, patched, test_asset_cfg
):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours, LOW_TIMEFRAME="1h")
    asset_cfg = replace(
        test_asset_cfg, costs=replace(fixed_costs(), spread=DataSpread.BID_ASK), bars_per_year={"30m": 3_432, "1h": 1_716, "1d": 252}
    )
    for module in (cli, runner, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": asset_cfg})
    history = half_hour_history()
    history = history.assign(**{f"ask_{price}": history[price] + 0.1 for price in ("open", "high", "low", "close")})
    monkeypatch.setattr(cli, "load_data", lambda _asset, cfg, timeframe, _period: resample_data(history, TIMEFRAMES[timeframe], cfg))
    runs = recorded_runs(monkeypatch)
    tables = []

    def results_page(table, *_args):
        tables.append(table)
        return patched / "index.html"

    monkeypatch.setattr(cli, "write_results_html", results_page)

    cli.run(_config(oos_permutations=2, low_timeframe="30m,1h", oos_fraction=0.5, min_trades=1, with_costs=True))

    assert [task["low_timeframe"] for task, _data in runs] == ["1h"] * 3
    assert all(set(ASK_COLUMNS) <= set(data.columns) for _task, data in runs)
    rows = table_rows((patched / PAGE).read_text(encoding="utf-8"), "scorecard")
    (table,) = tables
    rank_one = table[table["IS Rank"] == 1].iloc[0]
    assert rows[0]["Real Return / DD"] == f"{rank_one['_scores']['OOS Return / DD']:.4f}"
