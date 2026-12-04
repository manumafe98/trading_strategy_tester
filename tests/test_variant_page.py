from __future__ import annotations

import re
from html import unescape

import pandas as pd
import pytest

import tester_framework.reports as reports
from tester_framework.cli import RunConfig
from tests.bundle_pages import text_of

CUTOFF = 100


def _trade(
    entry_i, exit_i, entry, side, gross, net, *, gap_exits=0, exit_reason="stop", mfe=0.0, giveback=0.0, leverage=1.0, capped=False
):
    entry_time = pd.Timestamp(entry)
    fills = [
        {"target_r": None, "realized_r": gross, "qty": 1.0, "exit_reason": exit_reason, "gap_exit": number < gap_exits}
        for number in range(max(1, gap_exits))
    ]
    return {
        "entry_i": entry_i, "exit_i": exit_i, "entry_time": entry_time, "exit_time": entry_time + pd.Timedelta(hours=1),
        "holding_duration": pd.Timedelta(hours=1), "side": side, "outcome": "win" if gross > 0 else "loss",
        "net_outcome": "win" if net > 0 else "loss", "exits": fills,
        "exit_reason": exit_reason, "risk_reward_ratio": 2.0, "realized_r": gross, "net_realized_r": net, "mfe_r": mfe,
        "giveback_r": giveback, "leverage_used": leverage, "capped": capped, "chart_path": None,
    }


def _trades():
    return [
        _trade(10, 12, "2025-01-06 10:00", "long", 2.0, 1.8, gap_exits=1, exit_reason="target", mfe=2.5, giveback=0.5),
        _trade(50, 52, "2025-01-07 10:00", "short", 0.1, -0.1, mfe=0.5, giveback=0.4, leverage=4.996, capped=True),
        _trade(90, 120, "2025-01-31 10:00", "long", -1.0, -1.2, gap_exits=2),
        _trade(130, 132, "2026-02-02 10:00", "short", 1.0, 0.7, exit_reason="target", mfe=1.5, giveback=0.5),
        _trade(140, 142, "2026-02-04 10:00", "long", -1.0, -1.1, gap_exits=1, mfe=0.5, giveback=0.5),
    ]


def _returns(with_costs):
    pairs = {"Return": (2.0, 1.5), "Max DD": (1.0, 1.25), "Sharpe Ratio": (0.5, 0.25), "Return / DD": (2.0, 1.2)}
    return pairs if with_costs else {column: gross for column, (gross, _) in pairs.items()}


def _split_values(with_costs):
    pairs = {"OOS Return": (-3.0, -4.5), "OOS Max DD": (5.0, 6.0), "OOS Sharpe": (-0.5, -1.0), "OOS Return / DD": (-0.6, -0.75)}
    return {
        "_oos_cutoff": CUTOFF, "IS Rank": 3, "OOS Rank": 7, "Selected": True, "Spanning": 1,
        **(pairs if with_costs else {column: gross for column, (gross, _) in pairs.items()}),
    }


def _row(trades, *, with_costs=True, split=True, exit_mode="fixed", **values):
    return {
        "Strategy": "ema50", "Asset": "MGC", "High TF": "1h", "Low TF": "1h", "RR": "2", "Exit Mode": exit_mode,
        **_returns(with_costs), **(_split_values(with_costs) if split else {}),
        "_analytics": {"trades": trades}, "_strategy_metrics": {}, **values,
    }


@pytest.fixture
def write_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)

    def write(*rows, with_costs=True):
        config = RunConfig(("ema50",), "MGC", "1h", None, "2025", "all", "2", "fixed", "1", 10_000, with_costs, None)
        return reports.write_results_html(pd.DataFrame(rows), config).parent

    return write


@pytest.fixture
def variant_page(write_bundle):
    def write(trades, *, with_costs=True, **values):
        bundle = write_bundle(_row(trades, with_costs=with_costs, **values), with_costs=with_costs)
        return (bundle / "variants" / "000000.html").read_text(encoding="utf-8")

    return write


def _header(page):
    return re.search(r"<header.*?</header>", page, re.S).group(0)


def _title(page):
    return text_of(re.search(r"<h1>(.*?)</h1>", page, re.S).group(1))


def _boxes(page):
    boxes = re.findall(r'<div class="period-box([^"]*)"><h2>(.*?)</h2><dl>(.*?)</dl>', _header(page), re.S)
    return [
        (name, "main" in kind.split(), dict(zip(re.findall(r"<dt>(.*?)</dt>", values), re.findall(r"<dd[^>]*>(.*?)</dd>", values))))
        for kind, name, values in boxes
    ]


def _section(page, heading):
    section = re.search(rf"<section><h2>{re.escape(heading)}</h2>(.*?)</section>", page, re.S)
    assert section is not None, heading
    return [
        [re.sub(r"<[^>]+>", "", cell) for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)]
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", section.group(1), re.S)
    ]


def _trade_cells(page, *headers):
    columns, *rows = _section(page, "Fixed trades")
    return [[row[columns.index(header)] for header in headers] for row in rows]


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
    _, *rows = _section(variant_page(_trades(), split=False), "Outcomes")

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
    assert _section(variant_page(_trades(), split=False), "Entry month (UTC)") == [
        ["", "Whole period"],
        ["Month", "Trades", "W", "BE", "L", "Win rate"],
        ["January", "3", "1", "0", "2", "33.33%"],
        ["February", "2", "1", "0", "1", "50.00%"],
    ]


def test_gap_exits_are_counted_per_period_of_their_trades_entry(variant_page):
    assert _section(variant_page(_trades()), "Exits") == [["Period", "Gap exits"], ["In-sample", "3"], ["Out-of-sample", "1"]]
    assert _section(variant_page(_trades(), split=False), "Exits")[1:] == [["Whole period", "4"]]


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
    headers, row = _section(variant_page(_trades(), with_costs=False, split=False, exit_mode="partial"), "Partial summary")

    assert headers[-3:] == ["Avg realized", "Avg MFE", "Avg giveback"]
    assert row[0] == "Whole period"
    assert row[-3:] == ["+0.22R", "+1.00R", "+0.38R"]


def test_strategy_metrics_are_labelled_whole_period_only_in_split_mode(variant_page):
    metrics = {"Touches": 3}

    assert _section(variant_page(_trades(), _strategy_metrics=metrics), "Strategy metrics (Whole period)")[1] == ["Touches", "3"]
    assert _section(variant_page(_trades(), split=False, _strategy_metrics=metrics), "Strategy metrics")[1] == ["Touches", "3"]


def test_a_strategy_metric_without_a_value_is_blank(variant_page):
    metrics = {"Trades 0-5m": 0, "Avg R 0-5m": float("nan"), "Last touch": None}

    page = variant_page(_trades(), _strategy_metrics=metrics)

    assert _section(page, "Strategy metrics (Whole period)")[1:] == [["Trades 0-5m", "0"], ["Avg R 0-5m", ""], ["Last touch", ""]]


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


def test_the_title_is_the_full_variant_even_when_the_run_has_only_that_one(variant_page):
    params = {"length": 20, "mode": "<a>", "limit": None}
    page = variant_page(
        _trades(), exit_mode="partial", _strategy_params=params, _param_defaults=params,
        **{"Low TF": "5m", "Session": "ny", "Stop Distance": "0.1-0.5%"},
    )

    title = "MGC ema50 1h 5m ny 2R partial 0.1-0.5% length=20 mode=<a> limit=none"
    assert _title(page) == title
    assert unescape(re.search(r"<title>(.*?)</title>", page).group(1)) == title
    assert "<a>" not in _header(page)


def test_the_title_leaves_out_a_session_window_and_stop_distance_limits_the_variant_lacks(variant_page):
    page = variant_page(_trades(), **{"Session": None, "Stop Distance": ""})

    assert _title(page) == "MGC ema50 1h 1h 2R fixed"
    assert "<title>MGC ema50 1h 1h 2R fixed</title>" in page


def test_each_period_has_a_header_box_and_the_in_sample_one_is_the_main_one(variant_page):
    assert _boxes(variant_page(_trades())) == [
        ("In-sample", True, {
            "Expectancy net": "+0.17R", "Expectancy gross": "+0.37R", "Trades": "3", "W / BE / L": "1 / 0 / 2",
            "Return net": "+1.50%", "Max DD net": "1.25%", "Return / DD net": "1.20",
        }),
        ("Out-of-sample", False, {
            "Expectancy net": "-0.20R", "Expectancy gross": "+0.00R", "Trades": "2", "W / BE / L": "1 / 0 / 1",
            "Return net": "-4.50%", "Max DD net": "6.00%", "Return / DD net": "-0.75",
        }),
    ]


@pytest.mark.parametrize(("net", "headline"), [(0.5, 'class="good">+0.50R'), (0.0, ">+0.00R"), (-0.5, 'class="bad">-0.50R')])
def test_the_headline_expectancy_is_coloured_like_the_results_page(variant_page, net, headline):
    page = variant_page([_trade(10, 12, "2025-01-06 10:00", "long", 1.0, net)], split=False)

    assert re.findall(r'<div class="headline">.*?<dd ?(.*?)</dd>', _header(page)) == [headline]


def test_without_a_split_there_is_one_whole_period_box_and_no_ranks_or_selected(variant_page):
    page = variant_page(_trades(), split=False)

    assert _boxes(page) == [
        ("Whole period", True, {
            "Expectancy net": "+0.02R", "Expectancy gross": "+0.22R", "Trades": "5", "W / BE / L": "2 / 0 / 3",
            "Return net": "+1.50%", "Max DD net": "1.25%", "Return / DD net": "1.20",
        }),
    ]
    assert "Rank" not in _header(page)
    assert "Selected" not in _header(page)


def test_header_boxes_without_costs_have_one_expectancy_and_the_single_return_figures(variant_page):
    in_sample, out_of_sample = (values for _, _, values in _boxes(variant_page(_trades(), with_costs=False)))

    assert in_sample == {
        "Expectancy": "+0.37R", "Trades": "3", "W / BE / L": "2 / 0 / 1", "Return": "+2.00%", "Max DD": "1.00%", "Return / DD": "2.00",
    }
    assert (out_of_sample["Return"], out_of_sample["Max DD"], out_of_sample["Return / DD"]) == ("-3.00%", "5.00%", "-0.60")


def test_an_undefined_return_over_drawdown_is_na_as_on_the_results_page(variant_page):
    (_, _, values), _ = _boxes(variant_page(_trades(), **{"Return / DD": (float("nan"), float("nan"))}))

    assert values["Return / DD net"] == "N/A"


@pytest.mark.parametrize(("selected", "shown"), [(True, "yes"), (False, "no")])
def test_split_mode_shows_selected_and_both_ranks(variant_page, selected, shown):
    header = text_of(_header(variant_page(_trades(), Selected=selected)))

    assert f"Selected {shown} | IS Rank 3 | OOS Rank 7" in header


@pytest.mark.parametrize(
    ("spanning", "counted", "owner"), [(1, "1 spanning trade counts", "its"), (2, "2 spanning trades count", "their")]
)
def test_spanning_trades_are_noted(variant_page, spanning, counted, owner):
    header = text_of(_header(variant_page(_trades(), Spanning=spanning)))

    assert f"{counted} as in-sample while {owner} P&L is in the out-of-sample return." in header


def test_there_is_no_spanning_note_without_spanning_trades_or_without_a_split(variant_page):
    for page in (variant_page(_trades(), Spanning=0), variant_page(_trades(), split=False)):
        assert "spanning" not in _header(page).lower()


def test_variant_pages_link_to_no_other_variant(write_bundle):
    bundle = write_bundle(*(_row(_trades(), RR=rr) for rr in ("1", "2", "3")))

    page = (bundle / "variants" / "000001.html").read_text(encoding="utf-8")
    assert set(re.findall(r'href="([^"]+)"', page)) == {"../index.html"}


def test_every_trade_page_has_the_same_title_and_boxes(write_bundle, monkeypatch):
    monkeypatch.setattr(reports, "TRADE_ROWS_PER_PAGE", 3)

    variants_dir = write_bundle(_row(_trades())) / "variants"
    first, second = ((variants_dir / name).read_text(encoding="utf-8") for name in ("000000.html", "000000-p2.html"))
    assert _title(first) == _title(second)
    assert _boxes(first) == _boxes(second)


def test_each_trade_shows_its_net_outcome_and_net_beside_gross_realized_r(variant_page):
    headers, *rows = _section(variant_page(_trades()), "Fixed trades")

    assert headers == [
        "Trade", "Entry UTC", "Exit UTC", "Duration", "Side", "Outcome net", "Exit path gross", "Target", "Realized net",
        "Realized gross", "MFE gross", "Giveback gross", "Leverage used", "Capped", "Sample",
    ]
    assert [row[1:2] + row[5:6] + row[8:] for row in rows] == [
        ["2025-01-06 10:00", "Win", "+1.80R", "+2.00R", "+2.50R", "+0.50R", "1.00x", "", "in-sample"],
        ["2025-01-07 10:00", "Loss", "-0.10R", "+0.10R", "+0.50R", "+0.40R", "5.00x", "capped", "in-sample"],
        ["2025-01-31 10:00", "Loss", "-1.20R", "-1.00R", "+0.00R", "+0.00R", "1.00x", "", "in-sample"],
        ["2026-02-02 10:00", "Win", "+0.70R", "+1.00R", "+1.50R", "+0.50R", "1.00x", "", "out-of-sample"],
        ["2026-02-04 10:00", "Loss", "-1.10R", "-1.00R", "+0.50R", "+0.50R", "1.00x", "", "out-of-sample"],
    ]
    assert rows[1][6] == "1 @ +0.10R stop"


def test_trades_without_costs_have_one_realized_r_and_the_gross_outcome(variant_page):
    headers, *rows = _section(variant_page(_trades(), with_costs=False, split=False), "Fixed trades")

    assert headers == [
        "Trade", "Entry UTC", "Exit UTC", "Duration", "Side", "Outcome", "Exit path", "Target", "Realized", "MFE", "Giveback",
        "Leverage used", "Capped",
    ]
    assert rows[1][5:] == ["Win", "1 @ +0.10R stop", "2R", "+0.10R", "+0.50R", "+0.40R", "5.00x", "capped"]


def test_split_trade_pages_hold_every_trade_once_with_its_sample(write_bundle, monkeypatch):
    monkeypatch.setattr(reports, "TRADE_ROWS_PER_PAGE", 2)

    variants_dir = write_bundle(_row(_trades())) / "variants"
    pages = [(variants_dir / name).read_text(encoding="utf-8") for name in ("000000.html", "000000-p2.html", "000000-p3.html")]

    assert [_trade_cells(page, "Entry UTC", "Sample") for page in pages] == [
        [["2025-01-06 10:00", "in-sample"], ["2025-01-07 10:00", "in-sample"]],
        [["2025-01-31 10:00", "in-sample"], ["2026-02-02 10:00", "out-of-sample"]],
        [["2026-02-04 10:00", "out-of-sample"]],
    ]


def test_the_trade_table_is_boxed_and_keeps_its_chart_links(variant_page):
    charted, uncharted = {**_trades()[0], "chart_path": "chart&1.html"}, _trades()[1]
    section = re.search(r"<section><h2>Fixed trades</h2>(.*?)</section>", variant_page([charted, uncharted]), re.S).group(1)

    assert re.match(r'<div class="table-frame"><div class="table-box"[^>]*><table class="data-table">', section)
    assert re.findall(r"<tr class=\"trade-row\"><td>(.*?)</td>", section) == [
        '<a href="../../../trades/chart&amp;1.html" target="_blank" rel="noopener">chart</a>', "-",
    ]
