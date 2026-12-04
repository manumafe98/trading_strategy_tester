from __future__ import annotations

import math
import re
from types import SimpleNamespace

import pandas as pd
import pytest

import tester_framework.reports as reports
import tester_framework.runner as runner
from tester_framework.backtest import result_columns
from tester_framework.cli import RunConfig
from tester_framework.reports import format_metric, metric_class
from tester_framework.runner import cache_data
from tester_framework.models import Sizing, SizingMode
from tester_framework.split import Split
from tests.bundle_pages import header_cells, menu_options, row_cells, text_of


def test_format_metric_return_positive():
    assert format_metric("Return", 1.234) == "+1.23%"


def test_format_metric_return_negative():
    assert format_metric("Return", -1.234) == "-1.23%"


def test_format_metric_max_dd():
    assert format_metric("Max DD", 5.5) == "5.50%"


def test_format_metric_pair():
    assert format_metric("Return", (1.0, 2.0)) == "+1.00% / +2.00%"


def test_format_metric_undefined_and_count_pair():
    assert format_metric("Sharpe Ratio", math.nan) == "N/A"
    assert format_metric("W", (2, 1)) == "2 / 1"


def test_metric_class_return():
    assert metric_class("Return", 1.0) == "good"
    assert metric_class("Return", -1.0) == "bad"
    assert metric_class("Return", 0.0) == ""


def test_results_index_shows_quick_view_headers_sort_buttons_and_run_notes(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    table = pd.DataFrame(
        columns=[
            "Asset",
            "High TF",
            "Low TF",
            "RR",
            "Exit Mode",
            "Trades",
            "Discarded",
            "Long",
            "Short",
            "W",
            "BE",
            "L",
            "Win Rate",
            "Expectancy R",
            "Avg Duration",
            "Return",
            "Max DD",
            "Sharpe Ratio",
            "Return / DD",
        ]
    )
    config = RunConfig(
        ("ema50",), None, None, None, "60d", "all", "1", "all", "1", 10_000, False, None,
        max_trades=2, trade_html=0, days=(2, 0), months=(9, 1),
    )

    html = reports.write_results_html(table, config).read_text(encoding="utf-8")
    header_row = re.search(r"<thead><tr>(.*?)</tr></thead>", html, re.S)

    assert header_row is not None
    assert list(header_cells(html)) == [
        "Variant",
        "Trades",
        "Win Rate",
        "Expectancy R",
        "Return",
        "Max DD",
        "Sharpe",
        "Return / DD",
    ]
    assert header_row.group(1).count('aria-sort="none"') == 8
    assert header_row.group(1).count('class="sort-button"') == 8
    assert "first 2 closed trades per variant" in html
    assert "trade charts off" in html
    assert "days Monday, Wednesday" in html
    assert "months January, September" in html

    capped_config = RunConfig(
        ("ema50",), None, None, None, "60d", "all", "1", "all", "1", 10_000, False, None,
        trade_html=3,
    )
    capped_html = reports.write_results_html(table, capped_config).read_text(encoding="utf-8")
    assert "first 3 trade charts per variant" in capped_html
    assert "session exit on" not in capped_html

    session_exit_config = RunConfig(
        ("ema50",), None, None, "ny_bank", "60d", "all", "1", "all", "1", 10_000, False, None,
        session_exit=True,
    )
    session_exit_html = reports.write_results_html(table, session_exit_config).read_text(encoding="utf-8")
    assert "session exit on" in session_exit_html
    assert "target fill" not in capped_html and "intrabar" not in capped_html

    fill_rules_config = RunConfig(
        ("ema50",), None, None, None, "60d", "all", "1", "all", "1", 10_000, False, None,
        target_fill="touch", intrabar="stop_first",
    )
    fill_rules_html = reports.write_results_html(table, fill_rules_config).read_text(encoding="utf-8")
    assert "target fill touch" in fill_rules_html
    assert "intrabar stop first" in fill_rules_html

    for risk, leverage, tag in ((None, None, "sizing Leverage 1x"), (None, "2,MNQ=5", "sizing Leverage 2x, MNQ=5x")):
        sizing_config = RunConfig(("ema50",), None, None, None, "60d", "all", "1", "all", risk, 10_000, False, None, leverage=leverage)
        assert f'<span class="tag">{tag}</span>' in reports.write_results_html(table, sizing_config).read_text(encoding="utf-8")


def test_gap_exits_are_marked_in_exit_cell_and_counted_per_variant(monkeypatch, tmp_path, test_asset_cfg):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(runner, "write_trade_html", lambda *_args: pytest.fail("trade HTML writer should not be called"))
    idx = pd.date_range("2025-01-06", periods=3, freq="h")
    data = pd.DataFrame(
        {"open": [100.0, 100.0, 97.0], "high": [100.0, 100.5, 98.0], "low": [100.0, 99.5, 96.0], "close": [100.0, 100.0, 97.0], "volume": [0, 0, 0]},
        index=idx,
    )
    monkeypatch.setattr(
        runner,
        "load_strategy",
        lambda _name: SimpleNamespace(
            generate_signals=lambda *_args, **_kwargs: pd.DataFrame([{"time": idx[0], "side": "long", "stop": 99.0}])
        ),
    )
    rows = runner.run_variants(
        {
            "strategy": "ema50", "data_cache": cache_data(data, str(tmp_path), 0),
            "variants": ((3, "fixed", None), (3, "trailing", None)), "asset": "TEST", "asset_cfg": test_asset_cfg, "financing": None,
            "timeframe": "1h", "low_timeframe": "1h", "operation": "all", "sizing": Sizing(SizingMode.RISK, 1), "capital": 10_000,
            "with_costs": False, "time_period": "1d", "max_trades": None, "trade_html": 0,
            "session": None, "days": (), "months": (), "session_exit": False, "oos_cutoff": None,
            "target_fill": "tick_through", "intrabar": "path", "strategy_params": {}, "params_label": "", "min_trades": None,
        }
    )
    config = RunConfig(("ema50",), "TEST", "1h", None, "1d", "all", "3", "fixed,trailing", "1", 10_000, False, None)

    path = reports.write_results_html(pd.DataFrame(rows), config, result_columns("all"))
    fixed_page, trailing_page = (
        (path.parent / "variants" / name).read_text(encoding="utf-8") for name in ("000000.html", "000001.html")
    )

    assert "<th>Gap exits</th></tr></thead><tbody><tr><td>Whole period</td><td>1</td>" in fixed_page
    assert "<th>Gap exits</th></tr></thead><tbody><tr><td>Whole period</td><td>1</td>" in trailing_page
    assert "<td>100 @ -3.00R stop (gap)</td>" in trailing_page


def test_trade_chart_marks_gap_exit(monkeypatch, tmp_path, test_asset_cfg):
    monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")
    idx = pd.date_range("2025-01-06", periods=3, freq="h")
    data = pd.DataFrame(
        {"open": [100.0, 100.0, 97.0], "high": [100.0, 100.5, 98.0], "low": [100.0, 99.5, 96.0], "close": [100.0, 100.0, 97.0], "volume": [0, 0, 0]},
        index=idx,
    )
    monkeypatch.setattr(
        runner,
        "load_strategy",
        lambda _name: SimpleNamespace(
            generate_signals=lambda *_args, **_kwargs: pd.DataFrame([{"time": idx[0], "side": "long", "stop": 99.0}])
        ),
    )
    runner.run_variants(
        {
            "strategy": "ema50", "data_cache": cache_data(data, str(tmp_path), 0),
            "variants": ((3, "fixed", None),), "asset": "TEST", "asset_cfg": test_asset_cfg, "financing": None,
            "timeframe": "1h", "low_timeframe": "1h", "operation": "all", "sizing": Sizing(SizingMode.RISK, 1), "capital": 10_000,
            "with_costs": False, "time_period": "1d", "max_trades": None, "trade_html": 1,
            "session": None, "days": (), "months": (), "session_exit": False, "oos_cutoff": None,
            "target_fill": "tick_through", "intrabar": "path", "strategy_params": {}, "params_label": "", "min_trades": None,
        }
    )

    (chart,) = (tmp_path / "trades").glob("*.html")
    assert '"name":"stop 100 (gap)"' in chart.read_text(encoding="utf-8")


def test_write_results_html_creates_filterable_static_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    table = pd.DataFrame(
        [
            {"Strategy": "ema50", "Asset": "MES", "High TF": "5m", "Low TF": "1m", "Session": "london", "RR": "1", "Exit Mode": "fixed", "Return": 1.0, "Max DD": 2.0, "Sharpe Ratio": 0.5, "Return / DD": 0.5, "Sizing": "Risk 0.5%", "_analytics": {"trades": []}, "_strategy_metrics": {}},
            {"Strategy": "orb_candle", "Asset": "MNQ", "High TF": "10m", "Low TF": "5m", "Session": "ny", "RR": "2", "Exit Mode": "trailing", "Return": 2.0, "Max DD": 1.0, "Sharpe Ratio": 1.5, "Return / DD": 2.0, "Sizing": "Risk 1%", "_analytics": {"trades": []}, "_strategy_metrics": {}},
        ]
    )
    config = RunConfig(
        ("ema50", "orb_candle"), "MES,MNQ", "5m,10m", "london,ny", "60d", "all", "1,2", "fixed,trailing", "MES=0.5,MNQ=1", 10_000, False, None
    )

    path = reports.write_results_html(table, config)
    html = path.read_text(encoding="utf-8")
    fixed = (path.parent / "variants" / "000000.html").read_text(encoding="utf-8")
    trailing = (path.parent / "variants" / "000001.html").read_text(encoding="utf-8")

    assert path.name == "index.html"
    for key in ("strategy", "asset", "high-timeframe", "low-timeframe", "session", "rr", "exit-mode", "sizing"):
        assert f'data-filter-menu="{key}"' in html
    assert re.findall(r'data-variant-id="(\d+)"', html) == ["0", "1"]
    assert 'data-sizing="Risk 0.5%"' in html
    assert '<span class="tag">sizing Risk MES=0.5%, MNQ=1%</span>' in html
    assert 'href="variants/000000.html" target="_blank" rel="noopener"' in html
    assert 'href="variants/000001.html" target="_blank" rel="noopener"' in html
    assert "variant-payload" not in html
    assert "variant-body" not in html
    assert 'class="trade-row"' not in html
    assert "Entry weekday (UTC)" not in html
    assert 'id="filter-match-count" aria-live="polite">2 of 2 variants' in html
    assert "Entry weekday (UTC)" in fixed
    assert "Managed trades" not in fixed
    assert "Trailing summary" not in fixed
    assert "Fixed trades" in fixed
    assert "<title>MES ema50 5m 1m london 1R fixed Risk 0.5%</title>" in fixed
    assert "Trailing summary" in trailing
    summary_headers = [f"{name} completions" for name in ("Target", "Stop", "Session", "Roll", "End")] + ["Avg realized"]
    assert sorted(summary_headers, key=trailing.index) == summary_headers
    assert "Trailing trades" in trailing
    assert "No trades" in trailing
    assert 'href="../index.html"' in fixed


def test_run_notes_name_each_wiped_out_variant_and_its_wipe_out_time(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    row = {"Strategy": "ema50", "Asset": "MES", "High TF": "5m", "Low TF": "1m", "RR": "1", "Exit Mode": "fixed", "Return": 1.0, "Max DD": 2.0, "Sharpe Ratio": 0.5, "Return / DD": 0.5, "Sizing": "Risk 50%", "_analytics": {"trades": []}, "_strategy_metrics": {}}
    table = pd.DataFrame(
        [
            {**row, "_wiped_out": pd.Timestamp("2025-03-04 15:05")},
            {**row, "RR": "2", "_wiped_out": None},
        ]
    )
    config = RunConfig(("ema50",), "MES", "5m", None, "60d", "all", "1,2", "fixed", "50", 10_000, False, None)

    html = reports.write_results_html(table, config).read_text(encoding="utf-8")

    assert re.findall(r'<span class="tag">([^<]*wiped out[^<]*)</span>', html) == [
        "MES ema50 5m 1m 1R fixed Risk 50% wiped out at 2025-03-04 15:05 UTC"
    ]


def test_variant_trade_history_is_paginated_without_data_loss(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    start = pd.Timestamp("2025-01-01 00:00")
    trades = []
    for index in range(2_001):
        entry = start + pd.Timedelta(minutes=index)
        trades.append(
            {
                "chart_path": tmp_path / "chart&1.html" if index == 0 else None,
                "entry_time": entry,
                "exit_time": entry + pd.Timedelta(minutes=5),
                "holding_duration": "0 days 00:05:00",
                "side": "<long>" if index == 0 else "long",
                "outcome": "target_hit",
                "exits": [{"target_r": 2.0, "realized_r": 2.0, "qty": 1.0, "gap_exit": False}],
                "exit_reason": "target",
                "risk_reward_ratio": 2.0,
                "realized_r": 2.0,
                "mfe_r": 2.5,
                "giveback_r": 0.5,
                "leverage_used": 1.0,
                "capped": False,
            }
        )
    table = pd.DataFrame(
        [
            {
                "Strategy": "ema50", "Asset": "M&ES", "High TF": "5m", "Low TF": "5m", "RR": "2", "Exit Mode": "partial",
                "Return": 1.0, "Max DD": 2.0, "Sharpe Ratio": 0.5, "Return / DD": 0.5,
                "_analytics": {"trades": trades}, "_strategy_metrics": {"<metric>": "<value>"},
            }
        ]
    )
    config = RunConfig(
        ("ema50",), "M&ES", "5m", None, "60d", "all", "2", "partial", "1", 10_000,
        False, None,
    )

    path = reports.write_results_html(table, config)
    index_html = path.read_text(encoding="utf-8")
    page_paths = [path.parent / "variants" / name for name in ("000000.html", "000000-p2.html", "000000-p3.html")]
    pages = [page.read_text(encoding="utf-8") for page in page_paths]
    row_counts = [page.count('class="trade-row"') for page in pages]
    entry_times = re.findall(
        r'<tr class="trade-row"><td>.*?</td><td[^>]*>(.*?)</td>',
        "".join(pages),
        re.S,
    )

    assert row_counts == [1_000, 1_000, 1]
    assert len(entry_times) == len(set(entry_times)) == 2_001
    assert entry_times[0] == "2025-01-01 00:00"
    assert entry_times[-1] == "2025-01-02 09:20"
    assert 'rel="next" href="000000-p2.html"' in pages[0]
    assert 'rel="prev" href="000000.html"' in pages[1]
    assert 'rel="next" href="000000-p3.html"' in pages[1]
    assert 'rel="prev" href="000000-p2.html"' in pages[2]
    assert 'rel="next"' not in pages[2]
    assert "Page 3 of 3 | trades 2001-2001 of 2001" in pages[2]
    assert 'href="../../../trades/chart&amp;1.html"' in pages[0]
    assert "&lt;long&gt;" in pages[0]
    assert "&lt;metric&gt;" in pages[0]
    assert "&lt;value&gt;" in pages[0]
    assert "Entry weekday (UTC)" in pages[0]
    assert "Entry weekday (UTC)" not in pages[1]
    assert "M&amp;ES" in index_html
    assert "variant-payload" not in index_html
    assert 'class="trade-row"' not in index_html


def test_write_results_html_replaces_same_named_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        reports,
        "datetime",
        SimpleNamespace(now=lambda: pd.Timestamp("2025-01-02 03:04:05")),
    )
    table = pd.DataFrame(columns=["Asset", "High TF", "Low TF", "RR", "Exit Mode", *reports.FINANCIAL_COLUMNS])
    config = RunConfig(
        ("ema50",), None, None, None, "60d", "all", "1", "fixed", "1", 10_000,
        False, None,
    )

    first = reports.write_results_html(table, config)
    stale = first.parent / "variants" / "stale.html"
    stale.write_text("stale", encoding="utf-8")
    second = reports.write_results_html(table, config)

    assert second == first
    assert not stale.exists()


def test_filter_options_use_domain_order():
    table = pd.DataFrame(
        {
            "Strategy": ["orb_fvg", "ema50", "orb_candle", "ema50", "ema50"],
            "Asset": ["MNQ", "MES", "MGC", "MES", "MES"],
            "High TF": ["15m", "10m", "30m", "5m", "1h"],
            "Low TF": ["1m", "5m", "1m", "1m", "2m"],
            "Session": ["ny", "london", "asia", "ny", "sydney"],
            "RR": ["5", "4", "3", "1", "2"],
            "Exit Mode": ["partial", "trailing", "fixed", "fixed", "fixed"],
            "Sizing": ["Risk 2%", "Risk 10%", "Risk 0.5%", "Risk 1%", "Risk 1%"],
        }
    )

    html = reports.render_filters(table)

    assert menu_options(html, "strategy") == ["ema50", "orb_candle", "orb_fvg"]
    assert menu_options(html, "asset") == ["MES", "MGC", "MNQ"]
    assert menu_options(html, "high-timeframe") == ["5m", "10m", "15m", "30m", "1h"]
    assert menu_options(html, "low-timeframe") == ["1m", "2m", "5m"]
    assert menu_options(html, "session") == ["sydney", "asia", "london", "ny"]
    assert menu_options(html, "rr") == ["1", "2", "3", "4", "5"]
    assert menu_options(html, "exit-mode") == ["fixed", "trailing", "partial"]
    assert menu_options(html, "sizing") == ["Risk 0.5%", "Risk 1%", "Risk 2%", "Risk 10%"]


def test_results_index_shows_session_window_and_gross_net_pairs(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    table = pd.DataFrame(
        [
            {
                "Strategy": "orb_candle",
                "Asset": "MNQ",
                "High TF": "5m",
                "Low TF": "1m",
                "Session": "ny=09:30-12:00",
                "RR": "2",
                "Exit Mode": "fixed",
                "Return": (9.0, 1.25),
                "Max DD": (8.0, 2.5),
                "Sharpe Ratio": (7.0, math.nan),
                "Return / DD": (6.0, 4.5),
                "_analytics": {"trades": []},
                "_strategy_metrics": {},
            }
        ]
    )
    config = RunConfig(
        ("orb_candle",), "MNQ", "5m", "ny=09:30-12:00", "5d", "all", "2", "fixed", "1", 10_000, True, None
    )

    path = reports.write_results_html(table, config, columns=["Strategy", "Asset", "High TF", "Low TF", "Session", "RR", "Exit Mode", "Return", "Max DD", "Sharpe Ratio", "Return / DD"])
    html = path.read_text(encoding="utf-8")
    details = (path.parent / "variants" / "000000.html").read_text(encoding="utf-8")

    assert '<span class="shared-value">Session ny=09:30-12:00</span>' in html
    assert "Entry year (UTC)" not in html
    assert "Entry year (UTC)" in details
    text = text_of(html)
    assert "+9.00% / +1.25%" in text
    assert "7.00 / N/A" in text
    assert 'id="filter-bar"' not in html


def _split_table():
    return pd.DataFrame(
        [
            {
                "Strategy": "ema50", "Asset": "MGC", "High TF": "1h", "Low TF": "1h", "RR": "1", "Exit Mode": "fixed",
                "Trades": 12, "Capped": 0, "Win Rate": (50.0, 41.67), "Expectancy R": (0.2, 0.1),
                "Return": (2.0, 1.5), "Max DD": (1.0, 1.25), "Sharpe Ratio": (0.5, 0.25), "Return / DD": (2.0, 1.2),
                "Profit Factor": (1.75, 1.5),
                "OOS Trades": 7, "OOS Return": (-3.0, -4.5), "OOS Max DD": (5.0, 6.0), "OOS Sharpe": (math.nan, -1.0),
                "OOS Return / DD": (-0.6, -0.75), "OOS Profit Factor": (math.nan, 0.5), "Spanning": 2, "WFE": (120.5, math.nan),
                "IS Rank": 1, "OOS Rank": 2, "Selected": True,
                "_analytics": {"trades": []}, "_strategy_metrics": {},
            }
        ]
    )


def test_results_page_shows_split_columns_and_period_ranges_only_in_split_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    config = RunConfig(
        ("ema50",), "MGC", "1h", None, "2021", "all", "1", "fixed", "1", 10_000, True, None,
        oos_start="2021-07-01", select_by="return_dd", select_top=5, min_trades=30,
    )
    index = pd.DatetimeIndex(["2021-01-03 23:00", "2021-06-30 20:00", "2021-07-01 22:00", "2021-12-30 21:00"])
    split = Split.from_index("MGC", "1h", index, 2)

    html = reports.write_results_html(_split_table(), config, result_columns("all", split=True), [split]).read_text(encoding="utf-8")
    plain = reports.write_results_html(_split_table(), config, result_columns("all")).read_text(encoding="utf-8")

    header_row = re.search(r"<thead><tr>(.*?)</tr></thead>", html, re.S).group(1)
    headers = list(header_cells(html))
    assert headers[:5] == ["Variant", "Selected", "IS Rank", "Trades", "Capped"]
    assert headers[-9:] == [
        "OOS Trades",
        "OOS Return Gross / Net",
        "OOS Max DD Gross / Net",
        "OOS Sharpe Gross / Net",
        "OOS Return / DD Gross / Net",
        "OOS Profit Factor Gross / Net",
        "OOS Rank",
        "WFE Gross / Net",
        "Spanning",
    ]
    assert header_row.count('class="sort-button"') == len(headers)
    text = text_of(html)
    assert "N/A / -1.00" in text
    assert "-3.00% / -4.50%" in text
    assert "MGC 1h in-sample 2021-01-03 23:00 to 2021-06-30 20:00 UTC" in html
    assert "MGC 1h out-of-sample 2021-07-01 22:00 to 2021-12-30 21:00 UTC" in html
    assert "120.50% / " in text
    assert '<td data-sort-value="1.0">yes</td>' in html
    assert "ranked by in-sample Return / DD" in html
    assert "top 5 selected per strategy and asset" in html
    assert '<span class="tag">1 variant</span>' in html
    assert "ema50 MGC: Tried 1, OOS profitable 0/1 (0.0%), Equal-weight OOS -4.50%" in html
    assert "Tried" not in plain and "Equal-weight" not in plain
    assert "OOS" not in plain and "in-sample" not in plain and "selected per strategy" not in plain


def test_results_page_shows_profit_factor_after_return_dd_outside_essential_with_undefined_as_na_sorting_blank(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    config = RunConfig(
        ("ema50",), "MGC", "1h", None, "2021", "all", "1", "fixed", "1", 10_000, True, None,
        oos_start="2021-07-01", select_by="profit_factor", select_top=5,
    )
    index = pd.DatetimeIndex(["2021-01-03 23:00", "2021-06-30 20:00", "2021-07-01 22:00", "2021-12-30 21:00"])

    html = reports.write_results_html(
        _split_table(), config, result_columns("all", split=True), [Split.from_index("MGC", "1h", index, 2)]
    ).read_text(encoding="utf-8")

    headers = list(header_cells(html))
    assert headers[headers.index("Return / DD Gross / Net") + 1] == "Profit Factor Gross / Net"
    assert headers[headers.index("OOS Return / DD Gross / Net") + 1] == "OOS Profit Factor Gross / Net"
    assert (
        '<td class="extra" data-sort-value="1.5" data-gross-sort-value="1.75">'
        '<span class="gross">1.75</span><span class="separator"> / </span><span class="net">1.50</span></td>'
    ) in html
    assert (
        '<td class="extra" data-sort-value="0.5" data-gross-sort-value="">'
        '<span class="gross">N/A</span><span class="separator"> / </span><span class="net">0.50</span></td>'
    ) in html
    assert "ranked by in-sample Profit Factor" in html


def test_results_page_shows_the_break_even_cost_multiplier_unpaired_only_with_costs(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    config = RunConfig(("ema50",), "MGC", "1h", None, "2021", "all", "1", "fixed", "1", 10_000, True, None)
    table = _split_table().assign(**{"Break-even Cost Multiplier": 1.5})

    html = reports.write_results_html(table, config, result_columns("all", with_costs=True)).read_text(encoding="utf-8")
    missing = reports.write_results_html(
        table.assign(**{"Break-even Cost Multiplier": math.nan}), config, result_columns("all", with_costs=True)
    ).read_text(encoding="utf-8")
    without_costs = reports.write_results_html(table, config, result_columns("all")).read_text(encoding="utf-8")

    assert ">Break-even Cost Multiplier</button>" in html
    assert '<td class="extra" data-sort-value="1.5">1.50x</td>' in html
    assert '<td class="extra" data-sort-value=""></td>' in missing
    assert "Break-even" not in without_costs


def test_results_page_shows_estimated_ask_trades_as_a_whole_number(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    config = RunConfig(("ema50",), "MGC", "1h", None, "2021", "all", "1", "fixed", "1", 10_000, True, None)
    columns = result_columns("all", with_costs=True, include_estimated_ask=True)
    shown, missing = (
        reports.write_results_html(_split_table().assign(**{"Break-even Cost Multiplier": 1.5, "Estimated Ask Trades": count}), config, columns).read_text(encoding="utf-8")
        for count in (3.0, math.nan)
    )
    assert ">Estimated Ask</button>" in shown
    assert '<td class="extra" data-sort-value="3.0">3</td>' in shown
    assert '<td class="extra" data-sort-value=""></td>' in missing
    assert "Estimated Ask Trades" not in result_columns("all", with_costs=True)


def test_results_page_header_names_the_chosen_ranking_metric_top_n_and_trade_floor(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    config = RunConfig(
        ("ema50",), "MGC", "1h", None, "2021", "all", "1", "fixed", "1", 10_000, True, None,
        oos_start="2021-07-01", select_by="sharpe", select_top=2, min_trades=12,
    )
    index = pd.DatetimeIndex(["2021-01-03 23:00", "2021-06-30 20:00", "2021-07-01 22:00", "2021-12-30 21:00"])
    table = pd.concat([_split_table(), _split_table()], ignore_index=True)

    html = reports.write_results_html(table, config, result_columns("all", split=True), [Split.from_index("MGC", "1h", index, 2)])

    text = html.read_text(encoding="utf-8")
    assert "ranked by in-sample Sharpe Ratio" in text
    assert "top 2 selected per strategy and asset" in text
    assert "trade floor 12 in-sample trades" in text
    assert "2 variants" in text


def test_results_page_shows_stop_distance_limits_in_the_variant_and_each_variant_page_names_its_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    table = pd.concat([_split_table(), _split_table()], ignore_index=True)
    table["Stop Distance"] = ["0.1-0.5%", ""]
    config = RunConfig(
        ("ema50",), "MGC", "1h", None, "2021", "all", "1", "fixed", "1", 10_000, True, None, stop_distance="0.1-0.5%"
    )

    path = reports.write_results_html(table, config, result_columns("all", include_stop_distance=True))

    html = path.read_text(encoding="utf-8")
    variants = [text_of(row["Variant"]) for row in row_cells(html)]
    assert variants == ["MGC ema50 0.1-0.5%", "MGC ema50"]
    assert '<span class="tag">stop distance 0.1-0.5%</span>' in html
    limited, unlimited = ((path.parent / "variants" / f"00000{i}.html").read_text(encoding="utf-8") for i in (0, 1))
    assert "<title>MGC ema50 1h 1h 1R fixed 0.1-0.5%</title>" in limited
    assert "<title>MGC ema50 1h 1h 1R fixed</title>" in unlimited


def test_reset_output_dirs_empties_folders_inside_root(monkeypatch, tmp_path):
    results_dir = tmp_path / "results"
    (results_dir / "old_bundle").mkdir(parents=True)
    monkeypatch.setattr(reports, "ROOT", tmp_path)
    monkeypatch.setattr(reports, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(reports, "TRADES_DIR", tmp_path / "trades")

    reports.reset_output_dirs()

    assert list(results_dir.iterdir()) == []
    assert (tmp_path / "trades").is_dir()


@pytest.mark.parametrize("target", ["root", "outside"])
def test_reset_output_dirs_refuses_folder_not_strictly_inside_root(monkeypatch, tmp_path, target):
    root = tmp_path / "repo"
    project_file = root / "keep.txt"
    root.mkdir()
    project_file.write_text("project")
    folder = root if target == "root" else tmp_path / "elsewhere"
    monkeypatch.setattr(reports, "ROOT", root)
    monkeypatch.setattr(reports, "RESULTS_DIR", folder)
    monkeypatch.setattr(reports, "TRADES_DIR", root / "trades")

    with pytest.raises(RuntimeError, match="Refusing to clear"):
        reports.reset_output_dirs()

    assert project_file.read_text() == "project"
