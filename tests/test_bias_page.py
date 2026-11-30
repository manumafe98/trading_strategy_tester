from __future__ import annotations

import math
import re

import pandas as pd
import pytest

from tester_framework.bias_page import write_bias_html
from tester_framework.bias_rows import BASELINE, BiasRelation
from tester_framework.settings import BREAK_EVEN_COLUMN, ESTIMATED_ASK_COLUMN

COLUMNS = ["Strategy", "Asset", "High TF", "Low TF", "RR", "Exit Mode"]
VARIANT = {"Strategy": "ema50", "Asset": "MNQ", "High TF": "5m", "Low TF": "1m", "RR": "1", "Exit Mode": "fixed", "_risk_pct": 1.0}


def bias_row(method, bias_timeframe, row, **values) -> dict:
    defaults = {
        "Method": method, "Bias TF": bias_timeframe, "Row": str(row), "Signals": 50, "Trades": 40, "Discarded": 10, "Win Rate": 55.0,
        "Expectancy R": 0.1, "Std Error": 0.16, "Return": 4.0, "Return / DD": 1.5, "Long": 30, "Long Expectancy R": 0.2,
        "Short": 10, "Short Expectancy R": -0.2, "Unavailable": 3,
    }
    return defaults | values


def group(bias_timeframe, *methods, **values) -> list[dict]:
    rows = [bias_row(method, bias_timeframe, relation, **values) for method in methods for relation in BiasRelation]
    return [bias_row("", bias_timeframe, BASELINE, **values), *rows]


def variant(*groups, **identity) -> dict:
    return VARIANT | identity | {"_bias": [row for rows in groups for row in rows]}


@pytest.fixture
def page(tmp_path):
    def write(*variants, columns=COLUMNS) -> str:
        return write_bias_html(pd.DataFrame(variants), columns, tmp_path).read_text(encoding="utf-8")

    return write


def table_rows(html) -> list[dict[str, str]]:
    headers = re.findall(r"<th>(.*?)</th>", html)
    rows = re.findall(r"<tr([^>]*)>(<td>.*?)</tr>", html)
    return [dict(zip(headers, re.findall(r"<td>(.*?)</td>", cells))) | dict(re.findall(r'data-([\w-]+)="(.*?)"', tag)) for tag, cells in rows]


def menu_options(html, key) -> list[str]:
    menu = re.search(rf'data-filter-menu="{key}".*?</details>', html, re.S)
    return re.findall(r'<input[^>]+value="([^"]+)"', menu.group(0)) if menu else []


def test_each_row_shows_its_identity_statistics_and_difference_from_its_own_baseline(page):
    near, far = group("15m", "close_ema50"), group("1h", "close_ema50")
    near[1] |= {"Expectancy R": 0.35}
    far[0] |= {"Expectancy R": -0.1}

    rows = table_rows(page(variant(near, far)))

    assert [row["Vs Baseline R"] for row in rows] == ["+0.00R", "+0.25R", "+0.00R", "+0.00R", "+0.00R", "+0.00R", *["+0.20R"] * 4]
    shown = {key: value for key, value in rows[1].items() if key[0].isupper()}
    assert shown == {
        "Strategy": "ema50", "Asset": "MNQ", "High TF": "5m", "Low TF": "1m", "RR": "1", "Exit Mode": "fixed", "Method": "close_ema50",
        "Bias TF": "15m", "Row": "With", "Signals": "50", "Trades": "40", "Win Rate": "55.00%", "Expectancy R": "+0.35R",
        "Vs Baseline R": "+0.25R", "Std Error": "0.16R", "Return": "+4.00%", "Return / DD": "1.50", "Long": "30",
        "Long Expectancy R": "+0.20R", "Short": "10", "Short Expectancy R": "-0.20R", "Unavailable": "3",
    }


def test_statistics_without_enough_trades_are_blank(page):
    blank = {column: math.nan for column in ("Win Rate", "Expectancy R", "Std Error", "Long Expectancy R", "Short Expectancy R")}
    rows = group("15m", "close_ema50")
    rows[4] |= blank

    flat_row = table_rows(page(variant(rows)))[4]

    assert {flat_row[column] for column in (*blank, "Vs Baseline R")} == {""}


def test_rows_of_variants_that_differ_only_in_session_params_or_stop_distance_are_told_apart(page):
    identities = [
        {"Session": session, "Params": params, "Stop Distance": limits}
        for session in ("ny", "london") for params in ("", "length=10") for limits in ("", "0.1%-0.5%")
    ]
    variants = [variant(group("15m", "close_ema50"), **identity) for identity in identities]

    rows = table_rows(page(*variants, columns=[*COLUMNS, "Session", "Params", "Stop Distance"]))

    assert [{column: row[column] for column in identities[0]} for row in rows[::5]] == identities


def test_a_variant_without_a_session_is_labelled_as_on_the_results_page(page):
    variants = [variant(group("15m", "close_ema50"), **identity) for identity in ({"Session": "ny"}, {})]

    rows = table_rows(page(*variants, columns=[*COLUMNS, "Session"]))

    assert [(row["Session"], row["session"]) for row in rows[::5]] == [("ny", "ny"), ("N/A", "None")]


def test_rows_filter_by_variant_method_bias_timeframe_and_row(page):
    groups = group("15m", "rsi50", "close_ema50"), group("1h", "rsi50", "close_ema50")

    html = page(variant(*groups), variant(*groups, RR="2", Asset="MES"))

    assert {key: menu_options(html, key) for key in ("asset", "rr", "strategy", "method", "bias-timeframe", "row")} == {
        "asset": ["MES", "MNQ"],
        "rr": ["1", "2"],
        "strategy": [],
        "method": ["rsi50", "close_ema50"],
        "bias-timeframe": ["15m", "1h"],
        "row": ["Baseline", "With", "With + flat", "Against", "Flat"],
    }
    assert 'id="filter-match-count" aria-live="polite">36 of 36 rows' in html
    row = table_rows(html)[-1]
    assert {key: row[key] for key in ("strategy", "asset", "rr", "risk", "method", "bias-timeframe", "row")} == {
        "strategy": "ema50", "asset": "MES", "rr": "2", "risk": "1%", "method": "close_ema50", "bias-timeframe": "1h", "row": "Flat",
    }


def test_bias_timeframes_are_listed_from_the_shortest(page):
    html = page(
        variant(group("15m", "close_ema50"), group("1h", "close_ema50")),
        variant(group("5m", "close_ema50"), group("15m", "close_ema50"), **{"High TF": "1m"}),
    )

    assert menu_options(html, "bias-timeframe") == ["5m", "15m", "1h"]


def test_a_baseline_belongs_to_every_method_of_its_bias_timeframe(page):
    html = page(variant(group("15m", "rsi50", "previous_range"), group("1h", "rsi50")))

    baselines = [row for row in table_rows(html) if row["Row"] == "Baseline"]
    assert [(row["Bias TF"], row["method"]) for row in baselines] == [("15m", "rsi50,previous_range"), ("1h", "rsi50")]
    assert menu_options(html, "method") == ["rsi50", "previous_range"]


@pytest.mark.parametrize(
    ("variants", "statement"),
    [
        ([variant(group("15m", "rsi50"))], "1 method and bias timeframe pair compared per variant"),
        ([variant(group("15m", "rsi50", "previous_range"), group("1h", "rsi50"))] * 2, "3 method and bias timeframe pairs compared per variant"),
        (
            [variant(group("1w", "rsi50"), group("1mo", "rsi50")), variant(group("15m", "rsi50"), group("1h", "rsi50"), group("4h", "rsi50"))],
            "2 to 3 method and bias timeframe pairs compared per variant",
        ),
    ],
)
def test_the_page_counts_the_pairs_compared_per_variant_from_the_rows(page, variants, statement):
    assert f">{statement}<" in page(*variants)


def test_a_run_without_variants_still_writes_the_page(page):
    html = page()

    assert table_rows(html) == []
    assert ">0 method and bias timeframe pairs compared per variant<" in html


def test_break_even_and_estimated_ask_columns_stay_on_the_results_page(page):
    html = page(variant(group("15m", "rsi50")), columns=[*COLUMNS, BREAK_EVEN_COLUMN, ESTIMATED_ASK_COLUMN])

    assert BREAK_EVEN_COLUMN not in html
    assert ESTIMATED_ASK_COLUMN not in html
