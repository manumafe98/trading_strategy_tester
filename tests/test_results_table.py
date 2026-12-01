from __future__ import annotations

import math
import re

import pandas as pd
import pytest

import tester_framework.reports as reports
from tester_framework.backtest import result_columns
from tester_framework.cli import RunConfig

from .test_results_variants import VARIANT, text_of


SPLIT = {
    "Trades": 40, "OOS Trades": 7, "OOS Return": -4.5, "OOS Max DD": 6.0, "OOS Sharpe": -1.0, "OOS Return / DD": -0.75,
    "IS Rank": 1, "OOS Rank": 2, "WFE": 20.5, "Spanning": 2, "Selected": True, "Break-even Cost Multiplier": 1.5, "Estimated Ask Trades": 3.0,
}

COUNTS = {
    "Trades": 40, "W": 12, "BE": 8, "L": 20, "Win Rate": 37.5, "Expectancy R": 0.25, "Avg Duration": "0 days 01:00:00", "Discarded": 3,
    "Long": 21, "Short": 19,
}


@pytest.fixture
def results_page(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)

    def write(*variants, with_costs=False, columns=None):
        config = RunConfig(("ema50",), None, None, None, "2021", "all", "1", "fixed", "1", 10_000, with_costs, None)
        path = reports.write_results_html(pd.DataFrame([VARIANT | variant for variant in variants]), config, columns)
        return path.read_text(encoding="utf-8")

    return write


def attribute(markup, name):
    found = re.search(rf'{name}="([^"]*)"', markup.partition(">")[0])
    return found.group(1) if found else None


def header_markup(page):
    return {text_of(markup): markup for markup in re.findall(r"<th[ >].*?</th>", page, re.S)}


def cells(page):
    names = list(header_markup(page))
    rows = re.findall(r"<tr data-variant-id[^>]*>(.*?)</tr>", page, re.S)
    return [dict(zip(names, re.findall(r"<td.*?</td>", row, re.S), strict=True)) for row in rows]


def sort_values(page, column):
    return [attribute(row[column], "data-sort-value") for row in cells(page)]


def texts(page, column):
    return [text_of(row[column]) for row in cells(page)]


def is_essential(markup):
    return "extra" not in (attribute(markup, "class") or "").split()


@pytest.fixture
def run_columns(results_page):
    def write(split=False, with_costs=False):
        columns = result_columns(
            "all", include_session=True, split=split, include_params=True, with_costs=with_costs, include_estimated_ask=with_costs
        )
        return list(header_markup(results_page(SPLIT | COUNTS, with_costs=with_costs, columns=columns)))

    return write


def test_columns_follow_one_order_and_leave_out_the_ones_a_run_lacks(run_columns):
    with_split_and_costs = run_columns(split=True, with_costs=True)
    assert [name.removesuffix(" Gross / Net") for name in with_split_and_costs] == [
        "Variant", "Selected", "IS Rank", "Trades", "Win Rate", "Expectancy R", "Return", "Max DD", "Sharpe", "Return / DD",
        "Break-even Cost Multiplier", "Estimated Ask", "OOS Trades", "OOS Return", "OOS Max DD", "OOS Sharpe", "OOS Return / DD",
        "OOS Rank", "WFE", "Spanning",
    ]
    assert run_columns(split=True) == [
        "Variant", "Selected", "IS Rank", "Trades", "Win Rate", "Expectancy R", "Return", "Max DD", "Sharpe", "Return / DD",
        "OOS Trades", "OOS Return", "OOS Max DD", "OOS Sharpe", "OOS Return / DD", "OOS Rank", "WFE", "Spanning",
    ]
    assert run_columns(with_costs=True) == [
        "Variant", "Trades", "Win Rate Gross / Net", "Expectancy R Gross / Net", "Return Gross / Net", "Max DD Gross / Net",
        "Sharpe Gross / Net", "Return / DD Gross / Net", "Break-even Cost Multiplier", "Estimated Ask",
    ]
    assert run_columns() == ["Variant", "Trades", "Win Rate", "Expectancy R", "Return", "Max DD", "Sharpe", "Return / DD"]


def test_essential_keeps_the_same_columns_in_the_header_and_in_every_row(results_page):
    page = results_page(SPLIT | COUNTS, SPLIT | COUNTS | {"Return": -1.0})

    for row in (header_markup(page), *cells(page)):
        assert [name for name, markup in row.items() if is_essential(markup)] == [
            "Variant", "Selected", "IS Rank", "Trades", "Win Rate", "Expectancy R", "Return", "Max DD", "Return / DD", "OOS Trades",
            "OOS Return", "OOS Return / DD", "OOS Rank",
        ]


def test_the_columns_switch_starts_on_all(results_page):
    page = results_page(SPLIT | COUNTS)

    switch = re.search(r'<div[^>]*aria-label="Columns".*?</div>', page, re.S).group(0)
    buttons = re.findall(r"<button.*?</button>", switch, re.S)
    assert [(text_of(button), attribute(button, "aria-pressed")) for button in buttons] == [("All", "true"), ("Essential", "false")]


def test_trades_win_rate_and_expectancy_show_their_values(results_page):
    page = results_page(COUNTS | {"Expectancy R": -0.126}, COUNTS | {"Win Rate": (50.0, 37.5), "Expectancy R": (0.25, 0.1)})

    assert texts(page, "Trades") == ["40", "40"]
    assert texts(page, "Win Rate") == ["37.50%", "50.00% / 37.50%"]
    assert texts(page, "Expectancy R") == ["-0.13R", "+0.25R / +0.10R"]
    assert sort_values(page, "Expectancy R") == ["-0.126", "0.1"]


def test_every_column_sorts_highest_first_except_drawdowns_and_ranks(results_page):
    headers = header_markup(results_page(SPLIT))

    assert all("<button" in markup and attribute(markup, "aria-sort") == "none" for markup in headers.values())
    lowest_first = [name for name, markup in headers.items() if attribute(markup, "data-first-sort") == "ascending"]
    assert lowest_first == ["IS Rank", "Max DD", "OOS Max DD", "OOS Rank"]


def test_only_the_variant_column_sorts_as_text(results_page):
    headers = header_markup(results_page(SPLIT))

    assert [name for name, markup in headers.items() if attribute(markup, "data-sort-type") == "text"] == ["Variant"]


def test_cells_carry_unrounded_sort_values(results_page):
    page = results_page(SPLIT | {"Return": 1.23456, "Selected": False}, SPLIT | {"Return": -0.5})

    assert texts(page, "Return") == ["+1.23%", "-0.50%"]
    assert sort_values(page, "Return") == ["1.23456", "-0.5"]
    assert [float(value) for value in sort_values(page, "Selected")] == [0, 1]
    assert [float(value) for value in sort_values(page, "OOS Trades")] == [7, 7]
    assert [float(value) for value in sort_values(page, "Break-even Cost Multiplier")] == [1.5, 1.5]


def test_the_sort_value_of_a_gross_and_net_pair_is_net(results_page):
    page = results_page({"Return": (9.0, 1.25), "Sharpe Ratio": (7.0, math.nan)}, with_costs=True)

    assert sort_values(page, "Return Gross / Net") == ["1.25"]
    assert sort_values(page, "Sharpe Gross / Net") == [""]


def test_missing_values_are_empty_and_undefined_ratios_stay_na(results_page):
    undefined = dict.fromkeys(("Sharpe Ratio", "Return / DD", "OOS Sharpe", "OOS Return / DD"), math.nan)
    missing = dict.fromkeys(("Max DD", "OOS Return", "WFE", "Break-even Cost Multiplier", "Estimated Ask Trades"), math.nan)
    page = results_page(SPLIT | undefined | missing)

    for column in ("Sharpe", "Return / DD", "OOS Sharpe", "OOS Return / DD"):
        assert (texts(page, column), sort_values(page, column)) == (["N/A"], [""])
    for column in ("Max DD", "OOS Return", "WFE", "Break-even Cost Multiplier", "Estimated Ask"):
        assert (texts(page, column), sort_values(page, column)) == ([""], [""])


def test_infinite_values_sort_as_blank(results_page):
    assert sort_values(results_page({"Return / DD": math.inf}), "Return / DD") == [""]


def test_without_in_sample_trades_the_in_sample_statistics_sort_as_blank(results_page):
    page = results_page(SPLIT | COUNTS | {"Trades": 0, "Win Rate": 0.0, "Expectancy R": 0.0, "Return": 0.0, "Max DD": 0.0})

    assert texts(page, "Return") == ["0.00%"]
    for column in ("Win Rate", "Expectancy R", "Return", "Max DD", "Sharpe", "Return / DD", "Break-even Cost Multiplier", "WFE"):
        assert sort_values(page, column) == [""]
    for column in ("Trades", "OOS Trades", "OOS Return", "IS Rank", "Selected", "Spanning"):
        assert sort_values(page, column) != [""]


def test_without_out_of_sample_trades_the_out_of_sample_statistics_sort_as_blank(results_page):
    page = results_page(SPLIT | COUNTS | {"OOS Trades": 0, "OOS Return": 0.0})

    assert texts(page, "OOS Return") == ["0.00%"]
    for column in ("OOS Return", "OOS Max DD", "OOS Sharpe", "OOS Return / DD", "WFE"):
        assert sort_values(page, column) == [""]
    for column in ("OOS Trades", "Win Rate", "Expectancy R", "Return", "Max DD", "OOS Rank"):
        assert sort_values(page, column) != [""]


def test_the_variant_sorts_by_what_it_shows_with_timeframes_by_duration(results_page):
    page = results_page(
        {"High TF": "1h", "Low TF": "1m"}, {"High TF": "15m", "Low TF": "5m"}, {"High TF": "5m", "Asset": "M&ES", "RR": "2.5"}
    )

    one_hour, fifteen_minutes, five_minutes = (value.split() for value in sort_values(page, "Variant"))
    assert one_hour[:2] == ["MGC", "ema50"] and five_minutes[:2] == ["M&amp;ES", "ema50"]
    assert int(five_minutes[2]) < int(fifteen_minutes[2]) < int(one_hour[2])
    assert int(one_hour[3]) < int(fifteen_minutes[3])
    assert (one_hour[4:], five_minutes[4:]) == (["2R"], ["2.5R"])


def test_gains_and_losses_are_coloured_text(results_page):
    page = results_page(SPLIT | {"Return": 1.0}, SPLIT | {"Return": 0.0, "OOS Return": math.nan}, SPLIT | {"Return": (1.0, -1.0)})

    assert [attribute(row["Return"], "class") for row in cells(page)] == ["good", None, "bad"]
    assert [attribute(row["OOS Return"], "class") for row in cells(page)] == ["bad", None, "bad"]
    assert all(attribute(row["Max DD"], "class") is None for row in cells(page))
    assert "pill" not in page
