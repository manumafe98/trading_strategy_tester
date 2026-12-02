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
import tester_framework.walk_forward_permutation as walk_forward_permutation
from tester_framework.cli import RunConfig
from tester_framework.data import resample_data
from tester_framework.settings import TIMEFRAMES
from tests.bundle_pages import table_rows, text_of
from tests.test_in_sample_permutation import _InlineExecutor, histogram
from tests.test_walk_forward import daily_trend_signals, trending_bars

PAGE = "walk_forward_permutation.html"
CUTOFF = pd.Timestamp("2025-03-01")
WALK_FORWARD_PERMUTATION_LINK = '<a class="details-link" href="walk_forward_permutation.html">Walk-forward permutation test</a>\n'


def _config(**overrides) -> RunConfig:
    values = dict(
        strategies=("test",), asset="TEST", high_timeframe="1h", sessions=None, time_period="2025", operation="all",
        risk_reward_ratio="1", exit_mode="fixed", risk="1", capital=10_000, with_costs=False, workers=1, trade_html=0,
    )
    return RunConfig(**(values | overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"walk_forward_permutations": 10, "oos_start": "2025-03-01"}, "--walk_forward_permutations needs --walk_forward"),
        (
            {"walk_forward_permutations": 0, "oos_start": "2025-03-01", "walk_forward": "1,1"},
            "--walk_forward_permutations must be a positive integer",
        ),
        (
            {"walk_forward_permutations": 5, "oos_start": "2025-03-01", "walk_forward": "1,1", "permutation_scheme": "dice"},
            "--permutation_scheme must be one of",
        ),
        (
            {"walk_forward_permutations": 5, "oos_start": "2025-03-01", "walk_forward": "1,1", "permutation_seed": -1},
            "--permutation_seed must be a non-negative integer",
        ),
        (
            {"walk_forward_permutations": 5, "oos_start": "2025-03-01", "walk_forward": "0,1"},
            "--walk_forward must be TRAIN,STEP",
        ),
    ],
)
def test_invalid_walk_forward_permutation_flags_fail_before_data_loads(monkeypatch, test_asset_cfg, overrides, message):
    strategy = SimpleNamespace(generate_signals=lambda *_args: None)
    monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(cli, "load_strategy", lambda _name: strategy)
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: pytest.fail("outputs must not be cleared"))
    monkeypatch.setattr(cli, "load_data", lambda *_args: pytest.fail("load_data should not be called"))

    with pytest.raises(ValueError, match=message):
        cli.run(_config(**overrides))


def test_the_walk_forward_permutation_flag_defaults_off_and_shares_scheme_and_seed(monkeypatch):
    configs = []
    monkeypatch.setattr(cli, "run", configs.append)
    monkeypatch.setattr(sys, "argv", ["tester_framework", "--strategies", "ema50"])
    cli.main()
    argv = [
        "tester_framework", "--strategies", "ema50", "--oos_fraction", "0.3", "--walk_forward", "6,2",
        "--walk_forward_permutations", "20", "--permutation_scheme", "free", "--permutation_seed", "7",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()

    assert configs[0].walk_forward_permutations is None
    assert (configs[1].walk_forward_permutations, configs[1].permutation_scheme, configs[1].permutation_seed) == (20, "free", 7)


@pytest.fixture
def patched(monkeypatch, tmp_path, test_asset_cfg):
    strategy = SimpleNamespace(generate_signals=daily_trend_signals, PARAMS={"side": "long"})
    for module in (cli, runner, search, walk_forward_permutation):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: None)
    monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
    monkeypatch.setattr(cli, "write_results_html", lambda *_args: tmp_path / "index.html")
    return tmp_path


def _permutation_config(**overrides) -> RunConfig:
    values = dict(strategy_params="side=long,short", oos_start="2025-03-01", min_trades=5, walk_forward="1,1")
    return _config(**(values | overrides))


def run_test(monkeypatch, folder, config, bars=None) -> list[dict[str, str]]:
    monkeypatch.setattr(cli, "load_data", lambda *_args: trending_bars() if bars is None else bars)
    cli.run(config)
    return table_rows((folder / PAGE).read_text(encoding="utf-8"), "scorecard")


def curve(trades: int, score: float, total_return: float) -> SimpleNamespace:
    return SimpleNamespace(trades=trades, scores={"Return / DD": score, "Return": total_return})


def controlled_curves(monkeypatch, real, permuted):
    curves = iter([real, *permuted])
    monkeypatch.setattr(walk_forward_permutation, "walk_forward_curve", lambda *_args: next(curves))


def test_the_p_value_counts_permuted_walk_forwards_that_reach_the_real_score(monkeypatch, patched):
    permuted = [
        curve(0, math.nan, 2.0), curve(3, 2.0, 1.0), curve(3, 1.0, 1.0), curve(3, 0.5, 1.0), curve(3, math.nan, 1.0),
        curve(3, math.nan, -1.0),
    ]
    controlled_curves(monkeypatch, curve(5, 1.0, 3.0), permuted)

    rows = run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=len(permuted)))

    assert [(row["Strategy"], row["Asset"], row["Real Return / DD"], row["p-value"], row["N"]) for row in rows] == [
        ("test", "TEST", "1.0000", "0.5714", "6"),
    ]


@pytest.mark.parametrize(
    ("real", "reason"),
    [
        (curve(0, math.nan, 0.0), "no p-value: the walk-forward has no trades"),
        (curve(4, math.nan, 2.0), "no p-value: the real walk-forward Return / DD is undefined"),
    ],
)
def test_a_real_walk_forward_without_a_score_gives_no_p_value_and_says_why(monkeypatch, patched, real, reason):
    controlled_curves(monkeypatch, real, [curve(3, 2.0, 1.0)] * 3)

    rows = run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=3))

    assert (rows[0]["Real Return / DD"], rows[0]["p-value"]) == ("", reason)


def recorded_runs(monkeypatch) -> list[tuple[dict, pd.DataFrame]]:
    runs = []

    def recording(task, strategy, data):
        runs.append((task, data))
        return runner.walk_forward_slices(task, strategy, data)

    monkeypatch.setattr(walk_forward_permutation, "walk_forward_slices", recording)
    return runs


def test_in_sample_bars_stay_real_in_every_permutation_while_out_of_sample_bars_change(monkeypatch, patched):
    runs = recorded_runs(monkeypatch)
    bars = trending_bars()

    run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=3), bars)

    cutoff = int(bars.index.searchsorted(CUTOFF))
    real, *permuted = [data for task, data in runs if task["strategy_params"]["side"] == "long"]
    assert len(permuted) == 3
    for data in permuted:
        assert data.iloc[:cutoff].equals(real.iloc[:cutoff])
        assert not data.iloc[cutoff:].equals(real.iloc[cutoff:])
    assert real[["open", "high", "low", "close"]].to_numpy().tolist() == bars[["open", "high", "low", "close"]].to_numpy().tolist()


def test_every_variant_is_backtested_again_and_every_choice_repeated_on_each_permutation(monkeypatch, patched):
    runs = recorded_runs(monkeypatch)
    choices = []

    def recording(slices, score, min_trades):
        result = walk_forward_permutation_curve(slices, score, min_trades)
        choices.append(result.choices)
        return result

    walk_forward_permutation_curve = walk_forward_permutation.walk_forward_curve
    monkeypatch.setattr(walk_forward_permutation, "walk_forward_curve", recording)

    run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=4))

    assert sorted(task["strategy_params"]["side"] for task, _data in runs) == ["long"] * 5 + ["short"] * 5
    assert len(choices) == 5
    assert all(len(window_choices) == 4 for window_choices in choices)
    assert len({tuple(window_choices) for window_choices in choices}) > 1


def test_the_real_score_is_the_score_of_the_walk_forward_page_with_ties_going_to_the_variant_ranked_first(monkeypatch, patched):
    config = _permutation_config(strategy_params="side=short,long", min_trades=1, select_by="return", walk_forward_permutations=2)

    rows = run_test(monkeypatch, patched, config)

    (scores,) = table_rows((patched / "walk_forward.html").read_text(encoding="utf-8"), "scores")
    assert f"{float(rows[0]['Real Return']):.2f}%" == scores["Return"]
    assert rows[0]["Walk-forward Trades"] == scores["Trades"]


def test_any_worker_count_gives_the_same_page(monkeypatch, patched):
    pages = []
    for workers in (1, 3):
        run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=3, workers=workers))
        pages.append((patched / PAGE).read_text(encoding="utf-8"))

    assert pages[0] == pages[1]


def test_the_scorecard_shows_the_test_context(monkeypatch, patched):
    config = _permutation_config(walk_forward_permutations=4, permutation_scheme="free", permutation_seed=11, walk_forward="2,1")

    rows = run_test(monkeypatch, patched, config)

    assert {key: rows[0][key] for key in ("N", "Scheme", "Seed", "Training and walk-forward windows", "Out-of-sample period")} == {
        "N": "4", "Scheme": "free", "Seed": "11", "Training and walk-forward windows": "2 and 1 months",
        "Out-of-sample period": "2025-03-01 00:00 to 2025-06-20 23:00 UTC",
    }
    assert int(rows[0]["Walk-forward Trades"]) > 0


@pytest.mark.parametrize(("count", "warned"), [(99, True), (100, False)])
def test_the_run_prints_the_backtests_it_adds_and_warns_below_100_permutations(monkeypatch, patched, capsys, count, warned):
    controlled_curves(monkeypatch, curve(5, 1.0, 3.0), [curve(3, 2.0, 1.0)] * count)
    monkeypatch.setattr(walk_forward_permutation, "walk_forward_slices", lambda task, *_args: [()] * len(task["variants"]))

    run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=count))

    errors = capsys.readouterr().err
    assert f"walk-forward permutation test: {count} permutations, {2 * (count + 1)} more backtests" in errors
    assert ("warning: fewer than 100 walk-forward permutations give a coarse p-value" in errors) == warned


def histogram_counts(figure: str) -> int:
    return sum(int(count) for count in re.findall(r"<title>(\d+) permutations? from", figure))


def test_the_histogram_draws_the_permuted_scores_with_a_line_at_the_real_score(monkeypatch, patched):
    permuted = [curve(0, math.nan, 2.0), curve(3, 2.0, 1.0), curve(3, 1.0, 1.0), curve(3, math.nan, 1.0)]
    controlled_curves(monkeypatch, curve(5, 1.0, 3.0), permuted)

    run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=len(permuted)))

    figure = histogram((patched / PAGE).read_text(encoding="utf-8"), "test", "TEST")
    assert histogram_counts(figure) == 2
    assert re.search(r"<title>Real Return / DD 1\.0000</title>", figure)
    assert "2 of 4 permutations drawn, 2 without a score" in text_of(figure)


def test_the_walk_forward_permutation_test_adds_only_its_page_and_link(monkeypatch, patched, capsys):
    monkeypatch.setattr(reports, "ROOT", patched)
    monkeypatch.setattr(reports, "RESULTS_DIR", patched / "results")
    monkeypatch.setattr(reports, "TRADES_DIR", patched / "trades")
    monkeypatch.setattr(cli, "write_results_html", reports.write_results_html)
    monkeypatch.setattr(cli, "reset_output_dirs", reports.reset_output_dirs)
    monkeypatch.setattr(cli, "load_data", lambda *_args: trending_bars())

    def outcome(**overrides):
        cli.run(_permutation_config(trade_html=2, **overrides))
        (bundle,) = (patched / "results").iterdir()
        files = {
            path.relative_to(bundle).as_posix(): re.sub(r"generated [\d: -]+", "", path.read_text(encoding="utf-8"))
            for path in bundle.rglob("*.html")
        }
        console = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(("elapsed", "results"))]
        charts = sorted(path.name for path in (patched / "trades").iterdir())
        return files, console, charts

    files, console, charts = outcome()
    files_with_test, console_with_test, charts_with_test = outcome(walk_forward_permutations=2, permutation_seed=4)

    assert files_with_test.pop(PAGE)
    assert files_with_test["index.html"].count(WALK_FORWARD_PERMUTATION_LINK) == 1
    assert "permutation" not in files["index.html"].lower()
    files_with_test["index.html"] = files_with_test["index.html"].replace(WALK_FORWARD_PERMUTATION_LINK, "")
    assert (files_with_test, console_with_test, charts_with_test) == (files, console, charts)


def test_variants_on_different_low_timeframes_give_the_real_score_of_the_walk_forward_page(monkeypatch, patched, test_asset_cfg):
    def short_on_half_hours(df, *, params, **kwargs):
        half_hours = df.index[1] - df.index[0] == pd.Timedelta(minutes=30)
        return daily_trend_signals(df, params={"side": "short" if half_hours else params["side"]}, **kwargs)

    strategy = SimpleNamespace(generate_signals=short_on_half_hours, PARAMS={"side": "long"}, LOW_TIMEFRAME="1h")
    asset_cfg = replace(test_asset_cfg, bars_per_year={"30m": 3_432, "1h": 1_716, "1d": 252})
    for module in (cli, runner, search, walk_forward_permutation):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": asset_cfg})
    history = trending_bars(freq="30min")
    monkeypatch.setattr(cli, "load_data", lambda _asset, cfg, timeframe, _period: resample_data(history, TIMEFRAMES[timeframe], cfg))
    runs = recorded_runs(monkeypatch)

    cli.run(_permutation_config(strategy_params=None, low_timeframe="30m,1h", walk_forward_permutations=2))

    rows = table_rows((patched / PAGE).read_text(encoding="utf-8"), "scorecard")
    (scores,) = table_rows((patched / "walk_forward.html").read_text(encoding="utf-8"), "scores")
    assert sorted(task["low_timeframe"] for task, _data in runs) == ["1h"] * 3 + ["30m"] * 3
    assert f"{float(rows[0]['Real Return / DD']):.2f}" == scores["Score"]
    assert rows[0]["Walk-forward Trades"] == scores["Trades"]


def test_the_walk_forward_permutation_test_runs_with_the_other_permutation_tests(monkeypatch, patched, test_asset_cfg):
    for module in (in_sample_permutation, out_of_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(out_of_sample_permutation, "load_strategy", walk_forward_permutation.load_strategy)

    run_test(monkeypatch, patched, _permutation_config(walk_forward_permutations=2, oos_permutations=2, permutations=2))

    assert all((patched / page).exists() for page in (PAGE, "in_sample_permutation.html", "out_of_sample_permutation.html"))
