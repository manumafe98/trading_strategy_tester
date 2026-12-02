from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace

import math
import re

import numpy as np
import pandas as pd
import pytest

import tester_framework.__main__ as cli
import tester_framework.in_sample_permutation as in_sample_permutation
import tester_framework.reports as reports
import tester_framework.runner as runner
import tester_framework.search as search
from tester_framework.cli import RunConfig
from tester_framework.data import resample_data
from tester_framework.search import BestScore
from tester_framework.settings import TIMEFRAMES
from tests.bundle_pages import table_rows, text_of

CUTOFF = pd.Timestamp("2025-01-08")
PAGE = "in_sample_permutation.html"
PERMUTATION_LINK = '<a class="details-link" href="in_sample_permutation.html">In-sample permutation test</a>\n'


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
        risk_reward_ratio="1,2,3", exit_mode="fixed", risk="1", capital=10_000, with_costs=False, workers=1, trade_html=0,
    )
    return RunConfig(**(values | overrides))


def wandering_bars() -> pd.DataFrame:
    index = pd.date_range("2025-01-01", "2025-01-11", freq="1h", inclusive="left")
    steps = np.random.default_rng(7).choice([-0.6, -0.3, 0.3, 0.7], size=len(index))
    closes = 100 + np.cumsum(steps)
    opens = np.r_[100.0, closes[:-1]]
    return pd.DataFrame(
        {"open": opens, "high": np.maximum(opens, closes) + 0.2, "low": np.minimum(opens, closes) - 0.2, "close": closes, "volume": 1},
        index=index,
    ).round(1)


def longs_every_six_hours(df, **_kwargs) -> pd.DataFrame:
    times = df.index[df.index.hour % 6 == 0][:-1]
    return pd.DataFrame({"time": times, "side": "long", "stop": df.loc[times, "close"].to_numpy() - 1.0})


@pytest.fixture
def patched(monkeypatch, tmp_path, test_asset_cfg):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours)
    for module in (cli, runner, search):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, in_sample_permutation):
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


def controlled_scores(monkeypatch, real, permuted):
    def scores(_config, bars):
        frame = bars["TEST"]["1h"]
        return {("test", "TEST"): real if isinstance(frame, pd.DataFrame) else permuted[frame]}

    monkeypatch.setattr(in_sample_permutation, "permuted_bars", lambda _bars, _cfg, *, number, **_kwargs: number - 1)
    monkeypatch.setattr(in_sample_permutation, "best_scores", scores)


@pytest.mark.parametrize(
    ("permuted", "p_value"),
    [
        (
            [
                None, BestScore(2.0, False), BestScore(1.0, False), BestScore(0.5, False), BestScore(math.nan, True),
                BestScore(math.nan, False), BestScore(0.5, True),
            ],
            "0.6250",
        ),
        ([BestScore(0.99, False), None, BestScore(math.nan, False)], "0.2500"),
    ],
)
def test_the_p_value_counts_permutations_that_reach_the_real_best_score(monkeypatch, patched, permuted, p_value):
    controlled_scores(monkeypatch, BestScore(1.0, False), permuted)

    rows = run_test(monkeypatch, patched, wandering_bars(), _config(permutations=len(permuted)))

    assert [(row["Strategy"], row["Asset"], row["p-value"], row["N"]) for row in rows] == [("test", "TEST", p_value, str(len(permuted)))]


@pytest.mark.parametrize(
    ("real", "reason"),
    [
        (None, "no p-value: no variant has 30 in-sample trades"),
        (BestScore(math.nan, True), "no p-value: the real best Return / DD is undefined"),
    ],
)
def test_an_undefined_real_best_score_gives_no_p_value_and_says_why(monkeypatch, patched, real, reason):
    controlled_scores(monkeypatch, real, [BestScore(2.0, False)] * 3)

    rows = run_test(monkeypatch, patched, wandering_bars(), _config(permutations=3))

    assert (rows[0]["Real best Return / DD"], rows[0]["p-value"]) == ("", reason)


def test_permutation_flags_default_off_and_map_to_config(monkeypatch):
    configs = []
    monkeypatch.setattr(cli, "run", configs.append)
    monkeypatch.setattr(sys, "argv", ["tester_framework", "--strategies", "ema50"])
    cli.main()
    argv = ["tester_framework", "--strategies", "ema50", "--permutations", "20", "--permutation_scheme", "free", "--permutation_seed", "7"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()

    assert (configs[0].permutations, configs[0].permutation_scheme, configs[0].permutation_seed) == (None, None, None)
    assert (configs[1].permutations, configs[1].permutation_scheme, configs[1].permutation_seed) == (20, "free", 7)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"permutations": 0}, "--permutations must be a positive integer"),
        ({"permutations": 10, "permutation_scheme": "dice"}, "--permutation_scheme must be one of time_of_day, free"),
        ({"permutations": 10, "permutation_seed": -1}, "--permutation_seed must be a non-negative integer"),
        ({"permutation_scheme": "free"}, "--permutation_scheme and --permutation_seed need --permutations"),
        ({"permutation_seed": 3}, "--permutation_scheme and --permutation_seed need --permutations"),
        ({"permutations": 10, "select_top": 2}, "--select_top needs --oos_start or --oos_fraction"),
        ({"select_by": "sharpe"}, "--select_by needs --oos_start, --oos_fraction or --permutations"),
        ({"min_trades": 3}, "--min_trades needs --oos_start, --oos_fraction, --bias or --permutations"),
        ({"permutations": 10, "low_timeframe": "10m,15m"}, "Missing bars_per_year for TEST 5m, the permuted timeframe"),
    ],
)
def test_invalid_permutation_flags_fail_before_data_loads(monkeypatch, test_asset_cfg, overrides, message):
    strategy = SimpleNamespace(generate_signals=lambda *_args: None, LOW_TIMEFRAME="1h")
    asset_cfg = replace(test_asset_cfg, bars_per_year={"10m": 10_296, "15m": 6_864, "30m": 3_432, "1h": 1_716, "1d": 252})
    monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": asset_cfg})
    monkeypatch.setattr(cli, "load_strategy", lambda _name: strategy)
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: pytest.fail("outputs must not be cleared"))
    monkeypatch.setattr(cli, "load_data", lambda *_args: pytest.fail("load_data should not be called"))

    with pytest.raises(ValueError, match=message):
        cli.run(_config(**overrides))


def planted_bars() -> pd.DataFrame:
    index = pd.date_range("2025-01-01", "2025-01-11", freq="1h", inclusive="left")
    steps = np.random.default_rng(3).choice([-0.3, 0.3], size=len(index))
    steps[index.hour % 6 == 1] = 2.0
    closes = 100 + np.cumsum(steps)
    opens = np.r_[100.0, closes[:-1]]
    return pd.DataFrame(
        {"open": opens, "high": np.maximum(opens, closes) + 0.1, "low": np.minimum(opens, closes) - 0.1, "close": closes, "volume": 1},
        index=index,
    ).round(1)


def test_a_strategy_exploiting_a_planted_order_gets_a_low_p_value_with_free(monkeypatch, patched):
    config = _config(permutations=19, permutation_scheme="free", select_by="return", min_trades=10, risk_reward_ratio="1")

    rows = run_test(monkeypatch, patched, planted_bars(), config)

    assert float(rows[0]["p-value"]) == pytest.approx(1 / 20)


def test_a_strategy_without_an_edge_gets_a_p_value_that_is_not_low(monkeypatch, patched):
    config = _config(permutations=19, permutation_scheme="free", select_by="return", min_trades=10, risk_reward_ratio="1")

    rows = run_test(monkeypatch, patched, wandering_bars(), config)

    assert float(rows[0]["p-value"]) > 0.2


def test_changing_bars_from_the_cutoff_on_changes_nothing(monkeypatch, patched):
    config = _config(permutations=5, oos_start=str(CUTOFF.date()), min_trades=5)
    bars = wandering_bars()
    changed = pd.concat([bars[bars.index < CUTOFF], planted_bars()[bars.index >= CUTOFF]])

    assert run_test(monkeypatch, patched, changed, config) == run_test(monkeypatch, patched, bars, config)


def test_any_worker_count_gives_the_same_page(monkeypatch, patched):
    pages = []
    for workers in (1, 3):
        run_test(monkeypatch, patched, wandering_bars(), _config(permutations=4, min_trades=5, workers=workers))
        pages.append((patched / PAGE).read_text(encoding="utf-8"))

    assert pages[0] == pages[1]


def test_the_scorecard_shows_the_test_context(monkeypatch, patched):
    config = _config(permutations=4, min_trades=5, permutation_seed=11)

    rows = run_test(monkeypatch, patched, wandering_bars(), config)

    assert {key: rows[0][key] for key in ("Variants tried", "N", "Scheme", "Seed", "In-sample period", "Permuted TF")} == {
        "Variants tried": "3", "N": "4", "Scheme": "time_of_day", "Seed": "11", "In-sample period": "2025-01-01 00:00 to 2025-01-10 23:00 UTC",
        "Permuted TF": "1h",
    }


def test_permutations_add_only_their_page_and_link_and_leave_every_normal_result_unchanged(monkeypatch, tmp_path, test_asset_cfg, capsys):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours)
    for module in (cli, runner, search):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, in_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(cli, "load_data", lambda *_args: wandering_bars())
    monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
    monkeypatch.setattr(reports, "ROOT", tmp_path)
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")

    def outcome(**overrides):
        cli.run(_config(trade_html=None, **overrides))
        (bundle,) = (tmp_path / "results").iterdir()
        files = {
            path.relative_to(bundle).as_posix(): re.sub(r"generated [\d: -]+", "", path.read_text(encoding="utf-8"))
            for path in bundle.rglob("*.html")
        }
        console = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(("elapsed", "results"))]
        charts = sorted(path.name for path in (tmp_path / "trades").iterdir())
        return files, console, charts

    files, console, charts = outcome()
    files_with_test, console_with_test, charts_with_test = outcome(permutations=3, select_by="sharpe", min_trades=5)

    assert files_with_test.pop(PAGE)
    assert files_with_test["index.html"].count(PERMUTATION_LINK) == 1
    assert "permutation" not in files["index.html"].lower()
    files_with_test["index.html"] = files_with_test["index.html"].replace(PERMUTATION_LINK, "")
    assert (files_with_test, console_with_test, charts_with_test) == (files, console, charts)


def half_hour_history() -> pd.DataFrame:
    index = pd.date_range("2025-01-01", "2025-01-11", freq="30min", inclusive="left")
    index = index[(index >= pd.Timestamp("2025-01-06")) | (index.minute == 0)]
    steps = np.random.default_rng(5).choice([-0.4, -0.2, 0.2, 0.5], size=len(index))
    closes = 100 + np.cumsum(steps)
    opens = np.r_[100.0, closes[:-1]]
    return pd.DataFrame(
        {"open": opens, "high": np.maximum(opens, closes) + 0.2, "low": np.minimum(opens, closes) - 0.2, "close": closes, "volume": 1},
        index=index,
    ).round(1)


def test_two_low_timeframes_are_built_from_one_permutation_with_one_cutoff(monkeypatch, patched, test_asset_cfg, capsys):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours, LOW_TIMEFRAME="1h")
    asset_cfg = replace(test_asset_cfg, bars_per_year={"30m": 3_432, "1h": 1_716, "1d": 252})
    for module in (cli, runner, search):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    for module in (cli, search, in_sample_permutation):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": asset_cfg})
    history = half_hour_history()
    monkeypatch.setattr(cli, "load_data", lambda _asset, cfg, timeframe, _period: resample_data(history, TIMEFRAMES[timeframe], cfg))
    seen = []

    def scores(_config, bars):
        seen.append(bars["TEST"])
        return {("test", "TEST"): BestScore(1.0, False)}

    monkeypatch.setattr(in_sample_permutation, "best_scores", scores)
    cli.run(_config(permutations=2, low_timeframe="30m,1h", oos_fraction=0.5, min_trades=1))
    rows = table_rows((patched / PAGE).read_text(encoding="utf-8"), "scorecard")

    out_of_sample_starts = re.findall(r"TEST (\w+) out-of-sample (\S+ \S+)", capsys.readouterr().out)
    assert out_of_sample_starts == [("30m", "2025-01-08 00:00"), ("1h", "2025-01-08 00:00")]
    assert [row["Permuted TF"] for row in rows] == ["30m"]
    assert len(seen) == 3
    assert not seen[1]["30m"].equals(seen[0]["30m"])
    for bars in seen:
        half_hours, hours = bars["30m"], bars["1h"]
        assert half_hours.index[-1] == pd.Timestamp("2025-01-07 23:30")
        assert hours.index[-1] == pd.Timestamp("2025-01-07 23:00")
        hour = pd.Timestamp("2025-01-07 12:00")
        first, second = half_hours.loc[hour], half_hours.loc[hour + pd.Timedelta(minutes=30)]
        assert hours.loc[hour, ["open", "high", "low", "close"]].tolist() == [
            first["open"], max(first["high"], second["high"]), min(first["low"], second["low"]), second["close"],
        ]


def histogram(html: str, strategy: str, asset: str) -> str:
    return re.search(rf'<figure[^>]* aria-label="{strategy} {asset}".*?</figure>', html, re.S).group(0)


def test_each_strategy_and_asset_has_a_histogram_of_permuted_best_scores_with_a_line_at_the_real_score(monkeypatch, patched):
    permuted = [
        None, BestScore(2.0, False), BestScore(1.0, False), BestScore(0.5, False), BestScore(math.nan, True),
        BestScore(math.nan, False), BestScore(0.5, True),
    ]
    controlled_scores(monkeypatch, BestScore(1.0, False), permuted)
    run_test(monkeypatch, patched, wandering_bars(), _config(permutations=len(permuted)))

    figure = histogram((patched / PAGE).read_text(encoding="utf-8"), "test", "TEST")
    counts = [int(count) for count in re.findall(r"<title>(\d+) permutations? from", figure)]
    assert sum(counts) == 4
    assert re.search(r"<title>Real best Return / DD 1\.0000</title>", figure)
    assert "4 of 7 permutations drawn, 3 without a score" in text_of(figure)
    assert not re.search(r"#[0-9a-fA-F]{3,6}\b|rgb", figure)


def test_an_undefined_real_best_score_draws_no_real_score_line(monkeypatch, patched):
    controlled_scores(monkeypatch, None, [BestScore(2.0, False)] * 3)
    run_test(monkeypatch, patched, wandering_bars(), _config(permutations=3))

    figure = histogram((patched / PAGE).read_text(encoding="utf-8"), "test", "TEST")

    assert "Real best" not in figure
    assert sum(int(count) for count in re.findall(r"<title>(\d+) permutations? from", figure)) == 3


def page_text(folder) -> str:
    return text_of((folder / PAGE).read_text(encoding="utf-8"))


def test_the_page_lists_the_variants_covered(monkeypatch, patched):
    run_test(monkeypatch, patched, wandering_bars(), _config(permutations=3, min_trades=5, exit_mode="fixed,trailing"))

    assert "test TEST: High TF 1h | Low TF 1h | RR 1R, 2R, 3R | Exit Mode fixed, trailing" in page_text(patched)


@pytest.mark.parametrize("bias", [None, "close_ema50"])
def test_the_page_notes_that_earlier_searches_and_the_selected_bias_are_not_covered(monkeypatch, patched, bias):
    monkeypatch.setattr(cli, "load_bias", lambda *_args: {})
    monkeypatch.setattr(cli, "write_bias_html", lambda *_args, **_kwargs: None)
    run_test(monkeypatch, patched, wandering_bars(), _config(permutations=3, min_trades=5, bias=bias))

    text = page_text(patched)
    assert "Earlier searches are not included" in text
    assert ("The selected bias is not covered" in text) == (bias is not None)
