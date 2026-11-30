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
        "Method": method, "Bias TF": bias_timeframe, "Row": str(row), "Signals": 50, "Trades": 40, "Win Rate": 55.0,
        "Expectancy R": 0.1, "Std Error": 0.16, "Return": 4.0, "Return / DD": 1.5, "Long": 30, "Long Expectancy R": 0.2,
        "Short": 10, "Short Expectancy R": -0.2, "Unavailable": 3, "_expectancy": 0.1,
    }
    return defaults | values


def group(bias_timeframe, *methods, **values) -> list[dict]:
    rows = [bias_row(method, bias_timeframe, relation, **values) for method in methods for relation in BiasRelation]
    return [bias_row("", bias_timeframe, BASELINE, **values), *rows]


def variant(*groups, **identity) -> dict:
    return VARIANT | identity | {"_bias": [row for rows in groups for row in rows]}


@pytest.fixture
def page(tmp_path):
    def write(*variants, columns=COLUMNS, split=False) -> str:
        return write_bias_html(pd.DataFrame(variants), columns, tmp_path, split=split).read_text(encoding="utf-8")

    return write


def table_rows(html, table_id="bias-table") -> list[dict[str, str]]:
    table = re.search(rf'id="{table_id}".*?</table>', html, re.S).group(0)
    headers = re.findall(r"<th>(.*?)</th>", table)
    rows = re.findall(r"<tr([^>]*)>(<td>.*?)</tr>", table)
    return [dict(zip(headers, re.findall(r"<td>(.*?)</td>", cells))) | dict(re.findall(r'data-([\w-]+)="(.*?)"', tag)) for tag, cells in rows]


def menu_options(html, key) -> list[str]:
    menu = re.search(rf'data-filter-menu="{key}".*?</details>', html, re.S)
    return re.findall(r'<input[^>]+value="([^"]+)"', menu.group(0)) if menu else []


def test_each_row_shows_its_identity_statistics_and_difference_from_its_own_baseline(page):
    near, far = group("15m", "close_ema50"), group("1h", "close_ema50")
    near[1] |= {"Expectancy R": 0.35, "_expectancy": 0.35}
    far[0] |= {"Expectancy R": -0.1, "_expectancy": -0.1}

    rows = table_rows(page(variant(near, far)))

    assert [row["Vs Baseline R"] for row in rows] == ["+0.00R", "+0.25R", "+0.00R", "+0.00R", "+0.00R", "+0.00R", *["+0.20R"] * 4]
    shown = {key: value for key, value in rows[1].items() if key[0].isupper()}
    assert shown == {
        "Strategy": "ema50", "Asset": "MNQ", "High TF": "5m", "Low TF": "1m", "RR": "1", "Exit Mode": "fixed", "Method": "close_ema50",
        "Bias TF": "15m", "Row": "With", "Signals": "50", "Trades": "40", "Win Rate": "55.00%", "Expectancy R": "+0.35R",
        "Vs Baseline R": "+0.25R", "Std Error": "0.16R", "Return": "+4.00%", "Return / DD": "1.50", "Long": "30",
        "Long Expectancy R": "+0.20R", "Short": "10", "Short Expectancy R": "-0.20R", "Unavailable": "3",
    }


def test_the_difference_from_the_baseline_is_of_unrounded_expectancies(page):
    rows = group("15m", "close_ema50")
    rows[0] |= {"Expectancy R": 0.1, "_expectancy": 0.09996}
    rows[1] |= {"Expectancy R": 0.1049, "_expectancy": 0.10494}

    assert table_rows(page(variant(rows)))[1]["Vs Baseline R"] == "+0.01R"


def test_statistics_without_enough_trades_are_blank(page):
    blank = {column: math.nan for column in ("Win Rate", "Expectancy R", "Std Error", "Long Expectancy R", "Short Expectancy R")}
    rows = group("15m", "close_ema50")
    rows[4] |= blank | {"_expectancy": math.nan}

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


OOS_COLUMNS = ("OOS Trades", "OOS Expectancy R", "OOS Return", "OOS Return / DD")


def oos(expectancy, trades=12) -> dict:
    return {
        "OOS Trades": trades, "OOS Expectancy R": expectancy, "OOS Return": 7.77, "OOS Return / DD": 1.11, "_oos_expectancy": expectancy,
    }


def selecting(selected, baseline) -> list[dict]:
    rows = group("15m", "close_ema50")
    rows[0] |= baseline
    rows[1] |= {"_expectancy": 0.4, "Expectancy R": 0.4} | selected
    return rows


def gaining_nothing() -> list[dict]:
    return group("15m", "close_ema50")


def top_count(html) -> str:
    return re.search(r"Selected bias beat its baseline out-of-sample, by expectancy, in ([^<]*)<", html).group(1)


def test_the_selected_row_and_its_baseline_show_their_out_of_sample_values_and_no_other_row_does(page):
    html = page(variant(selecting(oos(0.5), oos(0.25)), group("1h", "close_ema50")), split=True)

    rows = table_rows(html)
    assert [tuple(row[column] for column in OOS_COLUMNS) for row in rows] == [
        ("12", "+0.25R", "+7.77%", "1.11"), ("12", "+0.50R", "+7.77%", "1.11"), *[("", "", "", "")] * 8
    ]
    assert [row["Selection"] for row in rows] == ["", "selected", *[""] * 8]
    assert re.findall(r'<tr class="selected-bias"', html) == ['<tr class="selected-bias"']
    assert "Counts and statistics are in-sample" in html
    assert "exploratory" not in html.lower()


def test_rows_under_thirty_trades_are_marked(page):
    rows = gaining_nothing()
    rows[1] |= {"Trades": 29}
    rows[2] |= {"Trades": 30}

    marks = [row["Selection"] for row in table_rows(page(variant(rows), split=True))]

    assert marks == ["", "too few trades", "", "", ""]


def test_each_variant_shows_its_selected_bias_or_the_reason_it_has_none(page):
    too_few = group("15m", "close_ema50", Trades=3)

    html = page(
        variant(selecting(oos(0.5), oos(0.25))), variant(selecting(oos(0.1), oos(0.25)), RR="2"), variant(gaining_nothing(), RR="3"),
        variant(too_few, RR="4"), split=True,
    )

    assert [tuple(row.values())[4:] for row in table_rows(html, "selection-table")] == [
        ("1", "fixed", "close_ema50 15m With", "yes"),
        ("2", "fixed", "close_ema50 15m With", "no"),
        ("3", "fixed", "none: no gain over baseline", ""),
        ("4", "fixed", "none: too few trades", ""),
    ]
    assert top_count(html) == "1 of 2 variants with a selected bias"


@pytest.mark.parametrize(
    ("selected", "baseline", "count"),
    [
        (oos(0.2500001), oos(0.25), "1 of 1 variant with a selected bias"),
        (oos(0.25), oos(0.25), "0 of 1 variant with a selected bias"),
        (oos(math.nan, 0), oos(-0.25), "0 of 1 variant with a selected bias"),
        (oos(0.5), oos(math.nan, 0), "0 of 1 variant with a selected bias"),
    ],
)
def test_a_selected_row_beats_its_baseline_by_strictly_more_unrounded_expectancy(page, selected, baseline, count):
    assert top_count(page(variant(selecting(selected, baseline)), split=True)) == count


def test_a_run_without_a_split_is_exploratory_and_selects_nothing(page):
    rows = selecting({}, {})
    rows[2] |= {"Trades": 3}

    html = page(variant(rows))

    assert "Exploratory" in html
    assert not any(column in row for row in table_rows(html) for column in ("Selection", *OOS_COLUMNS))
    assert not re.search("selected|in-sample|out-of-sample|too few", re.sub("<style>.*?</style>|<script>.*?</script>", "", html, flags=re.S).replace("no bias is selected", ""))
    assert "selection-table" not in html


def test_a_split_run_without_variants_still_writes_the_page(page):
    assert top_count(page(split=True)) == "0 of 0 variants with a selected bias"
