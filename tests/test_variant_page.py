from __future__ import annotations

import re

import pandas as pd
import pytest

import tester_framework.reports as reports
from tester_framework.cli import RunConfig

CUTOFF = 100


def _trade(entry_i, exit_i, entry, side, gross, net, *, gap_exits=0, exit_reason="stop", mfe=0.0, giveback=0.0):
    entry_time = pd.Timestamp(entry)
    fills = [
        {"target_r": None, "realized_r": gross, "qty": 1.0, "exit_reason": exit_reason, "gap_exit": number < gap_exits}
        for number in range(max(1, gap_exits))
    ]
    return {
        "entry_i": entry_i, "exit_i": exit_i, "entry_time": entry_time, "exit_time": entry_time + pd.Timedelta(hours=1),
        "holding_duration": pd.Timedelta(hours=1), "side": side, "outcome": "win" if gross > 0 else "loss", "exits": fills,
        "exit_reason": exit_reason, "risk_reward_ratio": 2.0, "realized_r": gross, "net_realized_r": net, "mfe_r": mfe,
        "giveback_r": giveback, "chart_path": None,
    }


def _trades():
    return [
        _trade(10, 12, "2025-01-06 10:00", "long", 2.0, 1.8, gap_exits=1, exit_reason="target", mfe=2.5, giveback=0.5),
        _trade(50, 52, "2025-01-07 10:00", "short", 0.1, -0.1, mfe=0.5, giveback=0.4),
        _trade(90, 120, "2025-01-31 10:00", "long", -1.0, -1.2, gap_exits=2),
        _trade(130, 132, "2026-02-02 10:00", "short", 1.0, 0.7, exit_reason="target", mfe=1.5, giveback=0.5),
        _trade(140, 142, "2026-02-04 10:00", "long", -1.0, -1.1, gap_exits=1, mfe=0.5, giveback=0.5),
    ]


@pytest.fixture
def variant_page(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)

    def write(trades, *, with_costs=True, cutoff=CUTOFF, exit_mode="fixed", strategy_metrics=None):
        row = {
            "Strategy": "ema50", "Asset": "MGC", "High TF": "1h", "Low TF": "1h", "RR": "2", "Exit Mode": exit_mode,
            "Return": (2.0, 1.5) if with_costs else 2.0, "_analytics": {"trades": trades}, "_strategy_metrics": strategy_metrics or {},
        }
        if cutoff is not None:
            row["_oos_cutoff"] = cutoff
        config = RunConfig(("ema50",), "MGC", "1h", None, "2025", "all", "2", exit_mode, "1", 10_000, with_costs, None)
        index = reports.write_results_html(pd.DataFrame([row]), config)
        return (index.parent / "variants" / "000000.html").read_text(encoding="utf-8")

    return write


def _section(page, heading):
    section = re.search(rf"<section><h2>{re.escape(heading)}</h2>(.*?)</section>", page, re.S)
    assert section is not None, heading
    return [
        [re.sub(r"<[^>]+>", "", cell) for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)]
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", section.group(1), re.S)
    ]


def test_outcomes_show_net_statistics_per_period_with_gross_expectancy_beside_net(variant_page):
    headers, *rows = _section(variant_page(_trades()), "Outcomes")

    assert headers[:11] == [
        "Period", "Group", "Trades", "W", "BE", "L", "Win rate", "Avg win net", "Avg loss net", "Expectancy net", "Expectancy gross",
    ]
    assert [row[:11] for row in rows] == [
        ["In-sample", "All", "3", "1", "0", "2", "33.33%", "+1.80R", "-0.65R", "+0.17R", "+0.37R"],
        ["In-sample", "Long", "2", "1", "0", "1", "50.00%", "+1.80R", "-1.20R", "+0.30R", "+0.50R"],
        ["In-sample", "Short", "1", "0", "0", "1", "0.00%", "+0.00R", "-0.10R", "-0.10R", "+0.10R"],
        ["Out-of-sample", "All", "2", "1", "0", "1", "50.00%", "+0.70R", "-1.10R", "-0.20R", "+0.00R"],
        ["Out-of-sample", "Long", "1", "0", "0", "1", "0.00%", "+0.00R", "-1.10R", "-1.10R", "-1.00R"],
        ["Out-of-sample", "Short", "1", "1", "0", "0", "100.00%", "+0.70R", "+0.00R", "+0.70R", "+1.00R"],
    ]


def test_outcomes_without_a_split_cover_the_whole_period(variant_page):
    _, *rows = _section(variant_page(_trades(), cutoff=None), "Outcomes")

    assert [row[:6] for row in rows] == [
        ["Whole period", "All", "5", "2", "0", "3"],
        ["Whole period", "Long", "3", "1", "0", "2"],
        ["Whole period", "Short", "2", "1", "0", "1"],
    ]
    assert [row[9:11] for row in rows] == [["+0.02R", "+0.22R"], ["-0.17R", "+0.00R"], ["+0.30R", "+0.55R"]]


def test_statistics_without_costs_have_one_value_and_no_net_or_gross_label(variant_page):
    page = variant_page(_trades(), with_costs=False, exit_mode="trailing")
    headers, *rows = _section(page, "Outcomes")

    assert headers[7:11] == ["Avg win", "Avg loss", "Expectancy", "Max losing streak"]
    assert rows[0][:10] == ["In-sample", "All", "3", "2", "0", "1", "66.67%", "+1.05R", "-1.00R", "+0.37R"]
    visible = re.sub(r"<[^>]+>", " ", page.split("<body>")[1]).lower()
    assert "net" not in visible.split()
    assert "gross" not in visible.split()


def test_entry_period_tables_put_in_sample_and_out_of_sample_side_by_side(variant_page):
    page = variant_page(_trades())

    assert _section(page, "Entry weekday (UTC)") == [
        ["", "In-sample", "Out-of-sample"],
        ["Weekday", *["Trades", "W", "BE", "L", "Win rate"] * 2],
        ["Monday", "1", "1", "0", "0", "100.00%", "1", "1", "0", "0", "100.00%"],
        ["Tuesday", "1", "0", "0", "1", "0.00%", "", "", "", "", ""],
        ["Wednesday", "", "", "", "", "", "1", "0", "0", "1", "0.00%"],
        ["Friday", "1", "0", "0", "1", "0.00%", "", "", "", "", ""],
    ]
    assert _section(page, "Entry month (UTC)")[2:] == [
        ["January", "3", "1", "0", "2", "33.33%", "", "", "", "", ""],
        ["February", "", "", "", "", "", "2", "1", "0", "1", "50.00%"],
    ]
    assert _section(page, "Entry year (UTC)")[2:] == [
        ["2025", "3", "1", "0", "2", "33.33%", "", "", "", "", ""],
        ["2026", "", "", "", "", "", "2", "1", "0", "1", "50.00%"],
    ]


def test_entry_period_tables_without_a_split_have_one_whole_period_group(variant_page):
    assert _section(variant_page(_trades(), cutoff=None), "Entry month (UTC)") == [
        ["", "Whole period"],
        ["Month", "Trades", "W", "BE", "L", "Win rate"],
        ["January", "3", "1", "0", "2", "33.33%"],
        ["February", "2", "1", "0", "1", "50.00%"],
    ]


def test_gap_exits_are_counted_per_period_of_their_trades_entry(variant_page):
    assert _section(variant_page(_trades()), "Exits") == [["Period", "Gap exits"], ["In-sample", "3"], ["Out-of-sample", "1"]]
    assert _section(variant_page(_trades(), cutoff=None), "Exits")[1:] == [["Whole period", "4"]]


@pytest.mark.parametrize("exit_mode", ["trailing", "partial"])
def test_managed_summary_is_per_period_with_net_realized_and_gross_mfe_and_giveback(variant_page, exit_mode):
    headers, *rows = _section(variant_page(_trades(), exit_mode=exit_mode), f"{exit_mode.title()} summary")

    assert headers == [
        "Period", "Target completions", "Stop completions", "Session completions", "Roll completions", "End completions",
        "Avg realized net", "Avg MFE gross", "Avg giveback gross",
    ]
    assert rows == [
        ["In-sample", "1", "2", "0", "0", "0", "+0.17R", "+1.00R", "+0.30R"],
        ["Out-of-sample", "1", "1", "0", "0", "0", "-0.20R", "+1.00R", "+0.50R"],
    ]


def test_managed_summary_without_costs_has_no_net_or_gross_label(variant_page):
    headers, row = _section(variant_page(_trades(), with_costs=False, cutoff=None, exit_mode="partial"), "Partial summary")

    assert headers[-3:] == ["Avg realized", "Avg MFE", "Avg giveback"]
    assert row[0] == "Whole period"
    assert row[-3:] == ["+0.22R", "+1.00R", "+0.38R"]


def test_strategy_metrics_are_labelled_whole_period_only_in_split_mode(variant_page):
    metrics = {"Touches": 3}

    assert _section(variant_page(_trades(), strategy_metrics=metrics), "Strategy metrics (Whole period)")[1] == ["Touches", "3"]
    assert _section(variant_page(_trades(), cutoff=None, strategy_metrics=metrics), "Strategy metrics")[1] == ["Touches", "3"]


def test_statistics_count_trades_of_every_page(variant_page, monkeypatch):
    monkeypatch.setattr(reports, "TRADE_ROWS_PER_PAGE", 2)

    _, all_in_sample, *_ = _section(variant_page(_trades()), "Outcomes")

    assert all_in_sample[2] == "3"


def test_a_period_without_trades_keeps_its_rows(variant_page):
    page = variant_page(_trades()[:3], exit_mode="trailing")

    assert [row[2] for row in _section(page, "Outcomes")[1:]] == ["3", "2", "1", "0", "0", "0"]
    assert _section(page, "Exits")[2] == ["Out-of-sample", "0"]
    assert _section(page, "Entry year (UTC)")[2:] == [["2025", "3", "1", "0", "2", "33.33%", "", "", "", "", ""]]
    assert _section(page, "Trailing summary")[2][:3] == ["Out-of-sample", "0", "0"]


def test_a_variant_without_trades_has_no_entry_periods(variant_page):
    page = variant_page([])

    assert [row[2] for row in _section(page, "Outcomes")[1:]] == ["0"] * 6
    assert "No trades" in re.search(r"<section><h2>Entry month \(UTC\)</h2>(.*?)</section>", page, re.S).group(1)
