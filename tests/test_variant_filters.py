from __future__ import annotations

import re
from html import unescape

import pandas as pd
import pytest

import tester_framework.reports as reports
from tester_framework.bias_page import write_bias_html
from tester_framework.cli import RunConfig

from .test_bias_page import group, variant
from .test_results_table import SPLIT
from .test_results_variants import VARIANT, text_of

COLUMNS = ["Strategy", "Asset", "High TF", "Low TF", "RR", "Exit Mode", "Stop Distance"]


@pytest.fixture
def results_page(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)
    config = RunConfig(("ema50",), None, None, None, "2021", "all", "1", "fixed", "1", 10_000, False, None)

    def write(*identities) -> str:
        path = reports.write_results_html(pd.DataFrame([VARIANT | identity for identity in identities]), config)
        return path.read_text(encoding="utf-8")

    return write


@pytest.fixture
def bias_page(tmp_path):
    def write(*identities) -> str:
        table = pd.DataFrame([variant(group("15m", "rsi50", "close_ema50"), **{"Stop Distance": ""} | identity) for identity in identities])
        return write_bias_html(table, COLUMNS, tmp_path).read_text(encoding="utf-8")

    return write


@pytest.fixture(params=["results", "bias"])
def page(request):
    return request.getfixturevalue(f"{request.param}_page")


def menus(html) -> dict[str, str]:
    markups = re.findall(r'<details class="filter-menu".*?</details>', html, re.S)
    return {text_of(re.search(r"<summary><span>(.*?)</span>", markup, re.S).group(1)): markup for markup in markups}


def options(html, label) -> list[str]:
    return [unescape(value) for value in re.findall(r'<input[^>]+value="([^"]*)"', menus(html)[label])]


def option_labels(html, label) -> list[str]:
    return [text_of(markup) for markup in re.findall(r"<label.*?</label>", menus(html)[label], re.S)]


def row_values(html, label) -> list[str]:
    key = re.search(r'data-filter-menu="([^"]+)"', menus(html)[label]).group(1)
    body = html.partition("<tbody>")[2]
    return list(dict.fromkeys(unescape(value) for value in re.findall(rf'<tr[^>]* data-{key}="([^"]*)"', body)))


def with_params(strategy="ema50", **params) -> dict:
    return {"Strategy": strategy, "_strategy_params": params, "_param_defaults": params}


def bias_row_menus(html) -> list[str]:
    return ["Method", "Row"] if "Bias comparison" in html else []


def test_stop_distance_limits_have_a_menu_where_no_limits_match_none(page):
    html = page({"Stop Distance": "10-20pips"}, {"Stop Distance": ""}, {"Stop Distance": "2-10pips"})

    assert options(html, "Stop Distance") == ["2-10pips", "10-20pips", "None"]
    assert row_values(html, "Stop Distance") == ["10-20pips", "None", "2-10pips"]


def test_each_differing_parameter_has_a_menu(page):
    html = page(with_params(length=100, retest=True, width=3), with_params(length=20, retest=False, width=3))

    assert list(menus(html)) == ["length", "retest", *bias_row_menus(html)]
    assert options(html, "length") == ["20", "100"]
    assert options(html, "retest") == ["false", "true"]
    assert row_values(html, "length") == ["100", "20"]


def test_parameter_values_are_listed_in_number_order(page):
    html = page(*(with_params(step=step) for step in (10, 1e-05, None, -5, 0.5, 2)))

    assert options(html, "step") == ["-5", "1e-05", "0.5", "2", "10", "none"]


def test_a_variant_whose_strategy_lacks_a_parameter_matches_none(page):
    html = page(with_params(limit=None), with_params(limit=15), with_params("orb_candle"))

    assert sorted(options(html, "limit")) == ["15", "None", "none"]
    assert row_values(html, "limit") == ["none", "15", "None"]


def test_a_parameter_with_one_value_has_no_menu_when_a_strategy_lacks_it(page):
    html = page(with_params(length=10), with_params("orb_candle"))

    assert list(menus(html)) == ["Strategy", *bias_row_menus(html)]


def test_a_parameter_two_strategies_declare_has_one_menu(page):
    html = page(with_params(length=10), with_params("orb_fvg", length=20), with_params("orb_fvg", length=10))

    assert options(html, "length") == ["10", "20"]
    assert html.count("<summary><span>length</span>") == 1


def test_a_parameter_named_as_another_filter_keeps_both_menus(page):
    html = page({**with_params(rr=7, row="a"), "RR": "1"}, {**with_params(rr=8, row="b"), "RR": "2"})

    assert (options(html, "RR"), options(html, "rr")) == (["1", "2"], ["7", "8"])
    assert (row_values(html, "RR"), row_values(html, "rr")) == (["1", "2"], ["7", "8"])
    assert options(html, "row") == ["a", "b"]


def test_a_parameter_value_with_a_comma_is_one_option_matched_whole(page):
    html = page(with_params(mode="a,b"), with_params(mode="a"), with_params(mode="b"))

    assert options(html, "mode") == ["a", "a,b", "b"]
    assert row_values(html, "mode") == ["a,b", "a", "b"]
    matched_as_lists = [label for label, markup in menus(html).items() if "data-filter-list" in markup]
    assert matched_as_lists == bias_row_menus(html)[:1]


def test_parameter_names_and_values_are_escaped_and_an_empty_value_is_named(page):
    html = page(with_params(**{"a<b": '"<x>"'}), with_params(**{"a<b": ""}))

    menu = next(markup for markup in menus(html).values() if "a&lt;b" in markup)
    assert "<x>" not in menu and "a<b" not in menu
    assert option_labels(html, "a<b") == ["(empty)", '"<x>"']
    assert options(html, "a<b") == ["", '"<x>"']
    assert row_values(html, "a<b") == ['"<x>"', ""]


def test_the_results_page_filters_by_selected(results_page):
    html = results_page(SPLIT, SPLIT | {"Selected": False})

    assert list(menus(html)) == ["Selected"]
    assert options(html, "Selected") == ["no", "yes"]
    assert row_values(html, "Selected") == ["yes", "no"]


def test_filters_with_one_value_have_no_menu(results_page):
    html = results_page(SPLIT | {"RR": "1", "Stop Distance": "0.2%+"}, SPLIT | {"RR": "2", "Stop Distance": "0.2%+"})

    assert list(menus(html)) == ["RR"]


def test_the_bias_page_has_no_selected_menu(bias_page):
    html = bias_page(SPLIT | {"RR": "1"}, SPLIT | {"RR": "2", "Selected": False})

    assert list(menus(html)) == ["RR", "Method", "Row"]


def test_a_new_menu_alone_brings_the_match_count_and_reset(results_page):
    html = results_page(with_params(length=10), with_params(length=20))

    assert list(menus(html)) == ["length"]
    assert ">2 of 2 variants<" in html
    assert 'id="reset-filters"' in html
