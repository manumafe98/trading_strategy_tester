from __future__ import annotations

import math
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
from tester_framework.models import Margin, MarginForm
from tester_framework.split import SELECT_BY

CUTOFF = pd.Timestamp("2025-01-08")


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


def wandering_bars() -> pd.DataFrame:
    index = pd.date_range("2025-01-01", "2025-01-11", freq="1h", inclusive="left")
    steps = np.random.default_rng(7).choice([-0.6, -0.3, 0.3, 0.7], size=len(index))
    closes = 100 + np.cumsum(steps)
    opens = np.r_[100.0, closes[:-1]]
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) + 0.2,
            "low": np.minimum(opens, closes) - 0.2,
            "close": closes,
            "volume": 1,
        },
        index=index,
    ).round(1)


def longs_every_six_hours(df, **_kwargs) -> pd.DataFrame:
    times = df.index[(df.index.hour % 6 == 0) & (df.index < CUTOFF - pd.Timedelta(days=2))]
    return pd.DataFrame({"time": times, "side": "long", "stop": df.loc[times, "close"].to_numpy() - 1.0})


def _config(**overrides) -> RunConfig:
    values = dict(
        strategies=("test",), asset="TEST", high_timeframe="1h", sessions=None, time_period="2025", operation="all",
        risk_reward_ratio="1,2,3", exit_mode="fixed", risk="1", capital=10_000, with_costs=False, workers=1, trade_html=0,
    )
    return RunConfig(**(values | overrides))


@pytest.fixture
def patched(monkeypatch, tmp_path, test_asset_cfg):
    strategy = SimpleNamespace(generate_signals=longs_every_six_hours)
    for module in (cli, runner, search):
        monkeypatch.setattr(module, "load_strategy", lambda _name: strategy)
    monkeypatch.setattr(cli, "load_assets", lambda: {"TEST": test_asset_cfg})
    monkeypatch.setattr(search, "load_assets", lambda: {"TEST": test_asset_cfg})
    return tmp_path


def results_table(monkeypatch, tmp_path, bars, config):
    written = []
    monkeypatch.setattr(cli, "load_data", lambda *_args: bars)
    monkeypatch.setattr(cli, "reset_output_dirs", lambda: None)
    monkeypatch.setattr(cli, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(cli, "wait", lambda futures, **_kwargs: (set(futures), set()))
    monkeypatch.setattr(cli, "write_results_html", lambda *args: written.append(args) or tmp_path / "results.html")
    cli.run(config)
    return written[0][0]


@pytest.mark.parametrize("select_by", list(SELECT_BY))
def test_best_score_on_in_sample_bars_matches_the_rank_1_variant(monkeypatch, patched, select_by):
    bars = wandering_bars()
    config = _config(oos_start=str(CUTOFF.date()), select_by=select_by, min_trades=1)
    table = results_table(monkeypatch, patched, bars, config)
    rank_1 = table[table["IS Rank"] == 1].iloc[0]
    assert table["Spanning"].sum() == 0

    scores = search.best_scores(config, {"TEST": {"1h": bars[bars.index < CUTOFF]}})

    assert list(scores) == [("test", "TEST")]
    expected = rank_1["_scores"][SELECT_BY[select_by]]
    score = scores[("test", "TEST")].score
    assert score == expected or (math.isnan(expected) and math.isnan(score))


def test_a_strategy_and_asset_without_an_eligible_variant_has_no_score(patched):
    bars = wandering_bars()
    config = _config(oos_start=str(CUTOFF.date()), min_trades=1_000)

    assert search.best_scores(config, {"TEST": {"1h": bars[bars.index < CUTOFF]}}) == {("test", "TEST"): None}


def test_the_search_writes_no_files(monkeypatch, patched):
    monkeypatch.chdir(patched)
    monkeypatch.setattr(reports, "ROOT", patched)
    monkeypatch.setattr(reports, "RESULTS_DIR", patched / "results")
    monkeypatch.setattr(reports, "TRADES_DIR", patched / "trades")
    bars = wandering_bars()
    config = _config(oos_start=str(CUTOFF.date()), min_trades=1, trade_html=None)

    scores = search.best_scores(config, {"TEST": {"1h": bars[bars.index < CUTOFF]}})

    assert scores[("test", "TEST")] is not None
    assert list(patched.iterdir()) == []


def rising_bars() -> pd.DataFrame:
    index = pd.date_range("2025-01-01", "2025-01-08", freq="1h", inclusive="left")
    closes = 100 + np.arange(1, len(index) + 1) * 0.5
    opens = closes - 0.5
    return pd.DataFrame({"open": opens, "high": closes + 0.2, "low": opens - 0.2, "close": closes, "volume": 1}, index=index).round(1)


def test_an_eligible_variant_that_made_money_without_a_score_is_marked(patched):
    config = _config(oos_start=str(CUTOFF.date()), select_by="profit_factor", min_trades=1, risk_reward_ratio="1")

    best = search.best_scores(config, {"TEST": {"1h": rising_bars()}})[("test", "TEST")]

    assert math.isnan(best.score)
    assert best.unscored_profit


def test_a_variant_with_a_score_leaves_the_mark_off(patched):
    config = _config(oos_start=str(CUTOFF.date()), select_by="return", min_trades=1, risk_reward_ratio="1")

    best = search.best_scores(config, {"TEST": {"1h": rising_bars()}})[("test", "TEST")]

    assert best.score > 0
    assert not best.unscored_profit


def test_a_run_warns_once_per_variant_that_discards_signals_sized_below_min_qty(monkeypatch, patched, capsys):
    config = _config(risk=None, leverage="0.005", risk_reward_ratio="1,2")
    results_table(monkeypatch, patched, wandering_bars(), config)

    warnings = [line for line in capsys.readouterr().err.splitlines() if "min_qty" in line]
    assert warnings == [
        f"warning: TEST test 1h 1h {rr}R fixed Leverage 0.005x: 20 signals discarded with a size below min_qty; "
        "raise --leverage or --capital, or size by --quantity"
        for rr in (1, 2)
    ]


def test_the_size_warning_advises_the_run_s_own_sizing_flag(monkeypatch, patched, capsys):
    results_table(monkeypatch, patched, wandering_bars(), _config(risk="0.001", risk_reward_ratio="1"))

    warnings = [line for line in capsys.readouterr().err.splitlines() if "min_qty" in line]
    assert len(warnings) == 1
    assert warnings[0].endswith("; raise --risk or --capital, or size by --quantity")


def test_a_quantity_run_is_not_told_to_size_by_quantity(monkeypatch, patched, capsys):
    results_table(monkeypatch, patched, wandering_bars(), _config(risk=None, quantity="1", exit_mode="partial", risk_reward_ratio="2"))

    warnings = [line for line in capsys.readouterr().err.splitlines() if "min_qty" in line]
    assert len(warnings) == 1
    assert warnings[0].endswith("; raise --quantity or --capital")


def _undersized_warnings(monkeypatch, patched, capsys, asset_cfg, config) -> list[str]:
    for module in (cli, search):
        monkeypatch.setattr(module, "load_assets", lambda: {"TEST": asset_cfg})
    results_table(monkeypatch, patched, wandering_bars(), config)
    return [line for line in capsys.readouterr().err.splitlines() if "min_qty" in line]


def test_the_size_warning_leaves_out_quantity_for_an_asset_whose_min_qty_is_not_a_whole_unit(
    monkeypatch, patched, capsys, test_asset_cfg
):
    cfg = replace(test_asset_cfg, qty_step=0.5, min_qty=0.5)
    warnings = _undersized_warnings(monkeypatch, patched, capsys, cfg, _config(risk=None, leverage="0.002", risk_reward_ratio="1"))
    assert warnings == [
        "warning: TEST test 1h 1h 1R fixed Leverage 0.002x: 20 signals discarded with a size below min_qty; raise --leverage or --capital"
    ]


def test_the_size_warning_suggests_only_capital_when_the_margin_check_shrank_every_signal(
    monkeypatch, patched, capsys, test_asset_cfg
):
    cfg = replace(test_asset_cfg, margin=Margin(MarginForm.PER_UNIT, 20_000))
    warnings = _undersized_warnings(monkeypatch, patched, capsys, cfg, _config(risk=None, quantity="1", risk_reward_ratio="1"))
    assert warnings == [
        "warning: TEST test 1h 1h 1R fixed Quantity 1: 20 signals discarded with a size below min_qty, "
        "20 shrunk below it by the margin check; raise --capital"
    ]


def test_a_run_whose_sizes_reach_min_qty_does_not_warn(monkeypatch, patched, capsys):
    results_table(monkeypatch, patched, wandering_bars(), _config(risk=None, risk_reward_ratio="1"))

    assert "min_qty" not in capsys.readouterr().err
