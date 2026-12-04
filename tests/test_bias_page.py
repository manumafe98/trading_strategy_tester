from __future__ import annotations

import math
import re

import pandas as pd
import pytest

from tester_framework.bias_page import write_bias_html
from tester_framework.bias_rows import BASELINE, BiasRelation
from tests.bundle_pages import (
    attribute, bias_row, group, has_class, header_cells, menu_options, row_cells, sort_values, table_markup, table_rows, text_of, variant,
    variant_groups,
)


@pytest.fixture
def page(tmp_path):
    def write(*variants, split=False, with_costs=False, min_trades=None) -> str:
        floor = 30 if split and min_trades is None else min_trades
        return write_bias_html(pd.DataFrame(variants), tmp_path, split=split, with_costs=with_costs, min_trades=floor).read_text(
            encoding="utf-8"
        )

    return write


def test_each_row_shows_its_statistics_and_difference_from_its_own_baseline(page):
    near, far = group("15m", "close_ema50"), group("1h", "close_ema50")
    near[1] |= {"Expectancy R": 0.35, "_expectancy": 0.35}
    far[0] |= {"Expectancy R": -0.1, "_expectancy": -0.1}

    rows = table_rows(page(variant(near, far)))

    assert [row["Vs Baseline R"] for row in rows] == ["+0.00R", "+0.25R", "+0.00R", "+0.00R", "+0.00R", "+0.00R", *["+0.20R"] * 4]
    shown = {key: value for key, value in rows[1].items() if key[0].isupper()}
    assert shown == {
        "Method": "close_ema50", "Bias TF": "15m", "Row": "With", "Signals": "50", "Trades": "40", "Win Rate": "55.00%", "Expectancy R": "+0.35R",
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


def test_each_variants_rows_follow_its_own_heading(page):
    html = page(variant(group("15m", "rsi50")), variant(group("1h", "rsi50"), RR="2", Asset="M&ES"))

    (first, first_rows), (second, second_rows) = variant_groups(html)
    assert (first, second) == ("MNQ ema50 1R", "M&ES ema50 2R")
    assert [row[:3] for row in first_rows] == [["", "15m", "Baseline"], *(["rsi50", "15m", relation] for relation in BiasRelation)]
    assert [row[:3] for row in second_rows] == [["", "1h", "Baseline"], *(["rsi50", "1h", relation] for relation in BiasRelation)]


def test_headings_of_variants_that_differ_only_in_session_window_params_or_stop_distance_are_told_apart(page):
    identities = [
        {"Session": session, "Stop Distance": limits, "_strategy_params": {"length": length}, "_param_defaults": {"length": 20}}
        for session in ("ny", "london") for length in (20, 10) for limits in ("", "0.1%-0.5%")
    ]

    html = page(*(variant(group("15m", "close_ema50"), **identity) for identity in identities))

    assert [heading for heading, _ in variant_groups(html)] == [
        "MNQ ema50 ny length=20", "MNQ ema50 ny 0.1%-0.5% length=20", "MNQ ema50 ny length=10", "MNQ ema50 ny 0.1%-0.5% length=10",
        "MNQ ema50 london length=20", "MNQ ema50 london 0.1%-0.5% length=20", "MNQ ema50 london length=10",
        "MNQ ema50 london 0.1%-0.5% length=10",
    ]


def test_values_identical_across_the_run_are_listed_above_the_table(page):
    html = page(variant(group("15m", "rsi50")), variant(group("15m", "rsi50"), RR="2"))

    listed = re.search(r'<p class="shared-values">.*?</p>', html.partition('id="bias-table"')[0], re.S).group(0)
    assert text_of(listed) == "Shared values: High TF 5m | Low TF 1m | Exit Mode fixed | Sizing Risk 1%"


def test_method_bias_timeframe_and_row_are_the_first_columns_and_pinned(page):
    for html in (page(variant(gaining_nothing())), page(variant(gaining_nothing()), split=True)):
        for row in (header_cells(html), *row_cells(html)):
            assert [name for name, cell in row.items() if has_class(cell, "pinned")] == list(row)[:3] == ["Method", "Bias TF", "Row"]


def test_essential_keeps_the_same_columns_in_the_header_and_in_every_row(page):
    html = page(variant(selecting(oos(0.5), oos(0.25))), split=True)

    for row in (header_cells(html), *row_cells(html)):
        assert [name for name, cell in row.items() if not has_class(cell, "extra")] == [
            "Method", "Bias TF", "Row", "Selection", "Trades", "Win Rate", "Expectancy R", "Vs Baseline R", "Std Error", "Return",
            "Return / DD", "OOS Trades", "OOS Expectancy R", "OOS Return",
        ]


def test_only_the_bias_rows_have_a_columns_switch(page):
    html = page(variant(selecting(oos(0.5), oos(0.25))), split=True)

    assert html.count('aria-label="Columns"') == 1
    assert html.index('id="selection-table"') < html.index('aria-label="Columns"') < html.index('id="bias-table"')


def test_statistics_are_labelled_net_only_with_costs(page):
    rows = variant(selecting(oos(0.5), oos(0.25)))

    names = list(header_cells(page(rows, split=True, with_costs=True)))
    assert [name.removesuffix(" Net") for name in names if name.endswith(" Net")] == [
        "Win Rate", "Expectancy R", "Vs Baseline R", "Std Error", "Return", "Return / DD", "Long Expectancy R", "Short Expectancy R",
        "OOS Expectancy R", "OOS Return", "OOS Return / DD",
    ]
    assert [name for name in header_cells(page(rows, split=True)) if "Net" in name] == []


def test_every_column_sorts_highest_first(page):
    headers = header_cells(page(variant(gaining_nothing()), split=True))

    assert all("<button" in cell and attribute(cell, "aria-sort") == "none" for cell in headers.values())
    assert [name for name, cell in headers.items() if attribute(cell, "data-first-sort")] == []
    assert [name for name, cell in headers.items() if attribute(cell, "data-sort-type") == "text"] == ["Method", "Row", "Selection"]


def test_cells_carry_unrounded_sort_values(page):
    rows = group("15m", "close_ema50", **{"Return": 1.23456, "Return / DD": -0.126, "Std Error": 0.1667})

    html = page(variant(rows))

    assert set(sort_values(html, "Return")) == {"1.23456"}
    assert set(sort_values(html, "Return / DD")) == {"-0.126"}
    assert set(sort_values(html, "Std Error")) == {"0.1667"}
    assert sort_values(html, "Method") == ["", *["close_ema50"] * 4]
    assert sort_values(html, "Row") == ["Baseline", "With", "With + flat", "Against", "Flat"]


def test_infinite_values_sort_as_blank(page):
    assert set(sort_values(page(variant(group("15m", "rsi50", **{"Return / DD": math.inf}))), "Return / DD")) == {""}


def test_bias_timeframes_sort_by_duration(page):
    timeframes = ["1mo", "15m", "1w", "4h", "5m", "1d", "1h"]
    html = page(variant([bias_row("", timeframe, BASELINE) for timeframe in timeframes]))

    ordered = sorted(zip(map(float, sort_values(html, "Bias TF")), timeframes))
    assert [timeframe for _, timeframe in ordered] == ["5m", "15m", "1h", "4h", "1d", "1w", "1mo"]


def test_statistics_of_a_row_without_trades_sort_as_blank(page):
    rows = gaining_nothing()
    rows[1] |= {"Trades": 0, "Return": 0.0, "Long": 0, "Short": 0}

    html = page(variant(rows))

    assert table_rows(html)[1]["Return"] == "0.00%"
    for column in (
        "Win Rate", "Expectancy R", "Vs Baseline R", "Std Error", "Return", "Return / DD", "Long Expectancy R", "Short Expectancy R",
    ):
        assert sort_values(html, column)[1] == ""
    for column in ("Signals", "Trades", "Long", "Short", "Unavailable"):
        assert sort_values(html, column)[1] != ""


def test_the_expectancy_of_a_side_without_trades_sorts_as_blank(page):
    rows = gaining_nothing()
    rows[1] |= {"Short": 0}

    html = page(variant(rows))

    assert sort_values(html, "Short Expectancy R")[1] == ""
    assert sort_values(html, "Long Expectancy R")[1] == "0.2"


def test_out_of_sample_statistics_without_out_of_sample_trades_sort_as_blank(page):
    html = page(variant(selecting(oos(math.nan, 0), oos(0.25))), split=True)

    assert [table_rows(html)[1][column] for column in OOS_COLUMNS] == ["0", "", "+7.77%", "1.11"]
    assert [sort_values(html, column)[1] for column in OOS_COLUMNS] == ["0.0", "", "", ""]
    assert [sort_values(html, column)[2] for column in OOS_COLUMNS] == [""] * 4


def test_an_undefined_return_over_drawdown_stays_na_and_a_missing_one_is_empty(page):
    undefined = {"Return / DD": math.nan}
    html = page(variant(selecting(oos(0.5) | {"OOS Return / DD": math.nan}, oos(0.25) | undefined)), split=True)

    assert [row["Return / DD"] for row in table_rows(html)] == ["N/A", "1.50", "1.50", "1.50", "1.50"]
    assert [row["OOS Return / DD"] for row in table_rows(html)] == ["1.11", "N/A", "", "", ""]
    assert sort_values(html, "Return / DD")[0] == sort_values(html, "OOS Return / DD")[1] == ""


def test_gains_and_losses_are_coloured_text(page):
    rows = gaining_nothing()
    rows[1] |= {"Return": -1.0}
    rows[2] |= {"Return": 0.0}

    classes = [attribute(cells["Return"], "class") for cells in row_cells(page(variant(rows)))]

    assert classes == ["good", "bad", None, "good", "good"]


def test_every_expectancy_is_coloured(page):
    html = page(variant(selecting(oos(-0.5), oos(0.25))), split=True)

    columns = ("Expectancy R", "Long Expectancy R", "Short Expectancy R", "OOS Expectancy R")
    coloured = [[column for column in columns if has_class(cells[column], tone)] for cells in row_cells(html)[:2] for tone in ("good", "bad")]

    assert coloured == [
        ["Expectancy R", "Long Expectancy R", "OOS Expectancy R"], ["Short Expectancy R"],
        ["Expectancy R", "Long Expectancy R"], ["Short Expectancy R", "OOS Expectancy R"],
    ]


def test_a_variant_without_a_session_window_is_filtered_as_none(page):
    variants = [variant(group("15m", "close_ema50"), **identity) for identity in ({"Session": "ny"}, {})]

    assert [row["session"] for row in table_rows(page(*variants))[::5]] == ["ny", "None"]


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
    assert {key: row[key] for key in ("strategy", "asset", "rr", "sizing", "method", "bias-timeframe", "row")} == {
        "strategy": "ema50", "asset": "MES", "rr": "2", "sizing": "Risk 1%", "method": "close_ema50", "bias-timeframe": "1h", "row": "Flat",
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


@pytest.mark.parametrize(("floor", "trades"), [({}, (29, 30)), ({"min_trades": 12}, (11, 12))])
def test_rows_under_the_trade_floor_are_marked(page, floor, trades):
    rows = gaining_nothing()
    rows[1] |= {"Trades": trades[0]}
    rows[2] |= {"Trades": trades[1]}

    marks = [row["Selection"] for row in table_rows(page(variant(rows), split=True, **floor))]

    assert marks == ["", "too few trades", "", "", ""]


def test_a_run_without_a_split_marks_rows_under_the_trade_floor_and_selects_nothing(page):
    rows = selecting({}, {})
    rows[2] |= {"Trades": 11}

    html = page(variant(rows), min_trades=12)

    assert [row["Selection"] for row in table_rows(html)] == ["", "", "too few trades", "", ""]
    assert not any(column in row for row in table_rows(html) for column in OOS_COLUMNS)
    assert "Exploratory" in html
    assert '<tr class="selected-bias"' not in html and "selection-table" not in html


@pytest.mark.parametrize(("floor", "reason"), [(3, "no gain over baseline"), (4, "too few trades")])
def test_the_reason_for_no_selected_bias_follows_the_trade_floor(page, floor, reason):
    html = page(variant(group("15m", "close_ema50", Trades=3)), split=True, min_trades=floor)

    ((heading, _),) = variant_groups(html)
    assert heading.endswith(f"Selected bias none: {reason}")


def test_each_variant_shows_its_selected_bias_or_the_reason_it_has_none(page):
    too_few = group("15m", "close_ema50", Trades=3)

    html = page(
        variant(selecting(oos(0.5), oos(0.25))), variant(selecting(oos(0.1), oos(0.25)), RR="2"), variant(gaining_nothing(), RR="3"),
        variant(too_few, RR="4"), split=True,
    )

    assert [heading for heading, _ in variant_groups(html)] == [
        "MNQ ema50 1R Selected bias close_ema50 15m With | Beat baseline out-of-sample yes",
        "MNQ ema50 2R Selected bias close_ema50 15m With | Beat baseline out-of-sample no",
        "MNQ ema50 3R Selected bias none: no gain over baseline",
        "MNQ ema50 4R Selected bias none: too few trades",
    ]
    assert [tuple(row.values()) for row in table_rows(html, "selection-table")] == [
        ("MNQ ema50 1R", "close_ema50 15m With", "yes"),
        ("MNQ ema50 2R", "close_ema50 15m With", "no"),
        ("MNQ ema50 3R", "none: no gain over baseline", ""),
        ("MNQ ema50 4R", "none: too few trades", ""),
    ]
    assert top_count(html) == "1 of 2 variants with a selected bias"


def test_the_selection_table_is_in_a_closed_disclosure_under_its_summary(page):
    html = page(variant(selecting(oos(0.5), oos(0.25))), split=True)

    (disclosure,) = re.findall(r'<details class="selection">.*?</details>', html, re.S)
    summary = text_of(re.search(r"<summary.*?</summary>", disclosure, re.S).group(0))
    assert summary == "Selected bias beat its baseline out-of-sample, by expectancy, in 1 of 1 variant with a selected bias"
    assert table_markup(html, "selection-table") in disclosure
    assert 'id="bias-table"' not in disclosure


def test_the_selection_table_sorts_under_a_pinned_variant_column(page):
    html = page(
        variant(selecting(oos(0.5), oos(0.25))), variant(selecting(oos(0.1), oos(0.25)), **{"High TF": "15m"}),
        variant(gaining_nothing(), **{"High TF": "1h"}), split=True,
    )

    headers = header_cells(html, "selection-table")
    assert list(headers) == ["Variant", "Selected Bias", "Beat Baseline Out-of-sample"]
    assert all("<button" in cell and attribute(cell, "aria-sort") == "none" for cell in headers.values())
    assert [name for name, cell in headers.items() if attribute(cell, "data-sort-type") == "text"] == ["Variant", "Selected Bias"]
    for row in (headers, *row_cells(html, "selection-table")):
        assert [name for name, cell in row.items() if has_class(cell, "pinned")] == ["Variant"]
    five_minutes, fifteen_minutes, _ = (value.split()[2] for value in sort_values(html, "Variant", "selection-table"))
    assert int(five_minutes) < int(fifteen_minutes)
    assert sort_values(html, "Selected Bias", "selection-table") == ["close_ema50 15m With", "close_ema50 15m With", ""]
    beat, not_beaten, none_selected = sort_values(html, "Beat Baseline Out-of-sample", "selection-table")
    assert float(beat) > float(not_beaten)
    assert none_selected == ""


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


def test_a_split_page_without_a_trade_floor_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="a split bias page needs a trade floor"):
        write_bias_html(pd.DataFrame([variant(gaining_nothing())]), tmp_path, split=True, min_trades=None)
