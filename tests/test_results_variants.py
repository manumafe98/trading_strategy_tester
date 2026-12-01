from __future__ import annotations

import re
from html import unescape

import pandas as pd
import pytest

import tester_framework.reports as reports
from tester_framework.cli import RunConfig

ANALYTICS = {
    "outcomes": [
        {
            "Group": "All", "Trades": 0, "Wins": 0, "BE": 0, "Losses": 0, "Win Rate": 0.0, "Avg Win R": 0.0, "Avg Loss R": 0.0,
            "Expectancy R": 0.0, "Max Losing Streak": 0, "Avg Duration": "0 days 00:00:00", "Median Duration": "0 days 00:00:00",
        }
    ],
    "weekday": [], "month": [], "year": [], "Gap Exits": 0, "trades": [],
    "managed": {
        "Mode": "partial", "Target Completions": 0, "Stop Completions": 0, "Session Completions": 0, "Roll Completions": 0,
        "End Completions": 0, "Avg Realized R": 0.0, "Avg MFE R": 0.0, "Avg Giveback R": 0.0,
    },
}
VARIANT = {
    "Strategy": "ema50", "Asset": "MGC", "High TF": "1h", "Low TF": "5m", "Session": "ny", "RR": "2", "Exit Mode": "fixed",
    "Stop Distance": "", "Params": "", "Return": 1.0, "Max DD": 2.0, "Sharpe Ratio": 0.5, "Return / DD": 0.5, "_risk_pct": 1,
    "_analytics": ANALYTICS, "_strategy_metrics": {}, "_strategy_params": {}, "_param_defaults": {},
}


@pytest.fixture
def results_page(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    config = RunConfig(("ema50",), None, None, None, "2021", "all", "1", "fixed", "1", 10_000, False, None)

    def write(*variants):
        path = reports.write_results_html(pd.DataFrame([VARIANT | variant for variant in variants]), config)
        return path.read_text(encoding="utf-8")

    return write


def text_of(markup):
    return " ".join(unescape(re.sub(r"<[^>]+>", "", markup)).split())


def headers(page):
    return [text_of(cell) for cell in re.findall(r"<th[^>]*>(.*?)</th>", page, re.S)]


def variant_cells(page):
    return re.findall(r"<tr data-variant-id[^>]*><td[^>]*>(.*?)</td>", page, re.S)


def variants(page):
    return [text_of(cell) for cell in variant_cells(page)]


def shared_values(page):
    before_table = page.partition("<table")[0]
    listed = re.search(r'<p class="shared-values">(.*?)</p>', before_table, re.S)
    return [text_of(value) for value in re.findall(r'<span class="shared-value">(.*?)</span>', listed.group(1), re.S)] if listed else []


def test_a_run_of_one_variant_names_its_asset_and_strategy_and_links_to_its_variant_page(results_page):
    page = results_page({"Asset": "M&ES"})

    assert headers(page) == ["Variant", "Return", "Max DD", "Sharpe", "Return / DD"]
    assert variants(page) == ["M&ES ema50"]
    assert re.findall(r'href="(variants/[^"]+)" target="_blank" rel="noopener"', variant_cells(page)[0]) == ["variants/000000.html"]
    assert shared_values(page) == ["High TF 1h", "Low TF 5m", "Session ny", "RR 2", "Exit Mode fixed"]


def test_a_variant_lists_its_differing_fields_in_order(results_page):
    page = results_page(
        {"_strategy_params": {"length": 10}, "_param_defaults": {"length": 10}},
        {
            "Strategy": "orb_fvg", "Asset": "MNQ", "High TF": "15m", "Low TF": "1m", "Session": "london=09:00-11:00", "RR": "2.5",
            "Exit Mode": "partial", "Stop Distance": "0.1-0.5%", "_strategy_params": {"length": 20}, "_param_defaults": {"length": 20},
        },
    )

    assert variants(page) == [
        "MGC ema50 1h 5m ny 2R fixed length=10",
        "MNQ orb_fvg 15m 1m london=09:00-11:00 2.5R partial 0.1-0.5% length=20",
    ]
    assert shared_values(page) == []


def test_each_asset_keeps_its_own_colour(results_page):
    page = results_page({"Asset": "MGC"}, {"Asset": "MNQ"}, {"Asset": "MGC", "RR": "3"})

    colours = [re.search(r"color:(#\w+)[^>]*>(\w+)<", cell).groups() for cell in variant_cells(page)]
    assert colours == [("#f9c22e", "MGC"), ("#ff922b", "MNQ"), ("#f9c22e", "MGC")]


def test_fields_with_one_value_are_listed_above_the_table_except_asset_and_strategy(results_page):
    page = results_page({"RR": "1"}, {"RR": "2"})

    assert variants(page) == ["MGC ema50 1R", "MGC ema50 2R"]
    assert shared_values(page) == ["High TF 1h", "Low TF 5m", "Session ny", "Exit Mode fixed"]


def test_stop_distance_limits_every_variant_shares_are_listed_above_the_table(results_page):
    page = results_page({"Stop Distance": "0.2%+"}, {"Stop Distance": "0.2%+", "High TF": "15m"})

    assert variants(page) == ["MGC ema50 1h", "MGC ema50 15m"]
    assert "Stop Distance 0.2%+" in shared_values(page)


def test_a_run_without_sessions_or_stop_distance_limits_lists_neither(results_page):
    page = results_page({"Session": None})

    assert shared_values(page) == ["High TF 1h", "Low TF 5m", "RR 2", "Exit Mode fixed"]


def test_a_differing_parameter_shows_on_every_variant_its_default_included(results_page):
    defaults = {"length": 20, "limit": None, "retest": True}
    page = results_page(
        {"_strategy_params": defaults, "_param_defaults": defaults},
        {"_strategy_params": {"length": 20, "limit": 15, "retest": False}, "_param_defaults": defaults, "Params": "limit=15 retest=false"},
    )

    assert variants(page) == ["MGC ema50 limit=none retest=true", "MGC ema50 limit=15 retest=false"]
    assert not any("length" in value for value in shared_values(page))


def test_a_parameter_with_one_value_is_listed_above_the_table_only_when_it_is_not_its_default(results_page):
    page = results_page({"_strategy_params": {"length": 30, "mode": "a b"}, "_param_defaults": {"length": 20, "mode": "a b"}})

    assert variants(page) == ["MGC ema50"]
    assert shared_values(page)[-1] == "length 30"
    assert not any("mode" in value for value in shared_values(page))


def test_with_several_strategies_a_variant_lists_only_its_own_parameters(results_page):
    page = results_page(
        {"_strategy_params": {"length": 10}, "_param_defaults": {"length": 10}},
        {"_strategy_params": {"length": 20}, "_param_defaults": {"length": 10}},
        {"Strategy": "orb_fvg", "_strategy_params": {"gap": 1}, "_param_defaults": {"gap": 1}},
        {"Strategy": "orb_fvg", "_strategy_params": {"gap": 2}, "_param_defaults": {"gap": 1}},
        {"Strategy": "orb_candle"},
    )

    assert variants(page) == [
        "MGC ema50 length=10", "MGC ema50 length=20", "MGC orb_fvg gap=1", "MGC orb_fvg gap=2", "MGC orb_candle",
    ]


def test_with_several_strategies_a_shared_parameter_is_named_with_the_strategies_that_changed_it(results_page):
    page = results_page(
        {"_strategy_params": {"length": 30, "width": 5}, "_param_defaults": {"length": 20, "width": 4}},
        {"Strategy": "orb_fvg", "_strategy_params": {"length": 30, "gap": 2}, "_param_defaults": {"length": 30, "gap": 1}},
    )

    assert variants(page) == ["MGC ema50", "MGC orb_fvg"]
    assert shared_values(page)[-3:] == ["ema50 length 30", "ema50 width 5", "orb_fvg gap 2"]


def test_a_parameter_two_strategies_declare_differs_when_their_values_do(results_page):
    page = results_page(
        {"_strategy_params": {"length": 20}, "_param_defaults": {"length": 20}},
        {"Strategy": "orb_fvg", "_strategy_params": {"length": 30}, "_param_defaults": {"length": 30}},
    )

    assert variants(page) == ["MGC ema50 length=20", "MGC orb_fvg length=30"]


def test_parameter_values_are_escaped(results_page):
    page = results_page(
        {"Asset": "M<E>S", "_strategy_params": {"mode": "<a>", "kind": "<c>"}, "_param_defaults": {"mode": "", "kind": ""}},
        {"_strategy_params": {"mode": "<b>", "kind": "<c>"}, "_param_defaults": {"mode": "", "kind": ""}},
    )

    assert variants(page) == ["M<E>S ema50 mode=<a>", "MGC ema50 mode=<b>"]
    assert shared_values(page)[-1] == "kind <c>"
