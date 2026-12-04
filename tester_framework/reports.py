from __future__ import annotations

import math
import re
import shutil
import types
from collections.abc import Mapping
from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from string import Template
from typing import TypeAlias

import pandas as pd

from .analytics import analyze_trades, decode_analytics, period_stats
from .cli import DAY_NAMES, MONTH_NAMES, RunConfig
from .models import DEFAULT_SIZING_VALUE, AssetConfig, ExitReason, IntrabarRule, Side, Sizing, SizingMode, TargetFill
from .settings import (
    BREAK_EVEN_COLUMN, COST_PAIR_COLUMNS, ESTIMATED_ASK_COLUMN, FINANCIAL_COLUMNS, OOS_FINANCIAL_COLUMNS, RESULTS_DIR, ROOT, TRADES_DIR,
)
from .split import (
    OUT_OF_SAMPLE, WHOLE_PERIOD, Split, entered_in_sample, ranking_tags, selection_tags, split_tags, trades_by_period,
)
from .strategy_params import format_param_value
from .sessions import SESSION_PRESETS
from .utils import clean_exit_name, csv_items, net_value, variant_count, variant_parts
from .variant_text import TIMEFRAME_ORDER, Variant, describe_variants


MetricValue: TypeAlias = float | int | tuple[float | int, ...] | list[float | int] | str


RESULTS_COLUMNS = (
    "Selected", "IS Rank", "Trades", "Capped", "Win Rate", "Expectancy R", *FINANCIAL_COLUMNS, BREAK_EVEN_COLUMN, ESTIMATED_ASK_COLUMN,
    "OOS Trades", *OOS_FINANCIAL_COLUMNS, "OOS Rank", "WFE", "Spanning",
)
RESULTS_EXTRA_COLUMNS = (
    "Capped", "Sharpe Ratio", "Profit Factor", BREAK_EVEN_COLUMN, ESTIMATED_ASK_COLUMN, "OOS Max DD", "OOS Sharpe", "OOS Profit Factor", "WFE",
    "Spanning",
)
HTML_LABELS = {"Sharpe Ratio": "Sharpe", ESTIMATED_ASK_COLUMN: "Estimated Ask"}
LOWEST_FIRST_COLUMNS = ("Max DD", "OOS Max DD", "IS Rank", "OOS Rank")
UNDEFINED_RATIO_COLUMNS = ("Sharpe Ratio", "Return / DD", "Profit Factor", "OOS Sharpe", "OOS Return / DD", "OOS Profit Factor")
TRADE_COUNTS_BY_DEPENDENT_COLUMN = {
    **dict.fromkeys(("Win Rate", "Expectancy R", *FINANCIAL_COLUMNS, BREAK_EVEN_COLUMN), ("Trades",)),
    **dict.fromkeys(OOS_FINANCIAL_COLUMNS, ("OOS Trades",)),
    "WFE": ("Trades", "OOS Trades"),
}
FILTER_SPECS = (
    ("strategy", "Strategy", "Strategy"),
    ("asset", "Asset", "Asset"),
    ("high-timeframe", "High TF", "High TF"),
    ("low-timeframe", "Low TF", "Low TF"),
    ("session", "Session", "Session"),
    ("rr", "RR", "RR"),
    ("exit-mode", "Exit Mode", "Exit Mode"),
    ("stop-distance", "Stop Distance", "Stop Distance"),
    ("sizing", "Sizing", "Sizing"),
)
SELECTED_FILTER_SPEC = ("selected", "Selected", "Selected")
NUMBER_IN_TEXT = re.compile(r"((?:(?<!\w)-)?\d+(?:\.\d+)?(?:e[+-]?\d+)?)")
FILTER_ORDERS = {
    "high-timeframe": TIMEFRAME_ORDER,
    "low-timeframe": TIMEFRAME_ORDER,
    "session": {value: index for index, value in enumerate(SESSION_PRESETS)},
    "exit-mode": {value: index for index, value in enumerate(("fixed", "trailing", "partial"))},
}
FILTER_STYLES = Path(__file__).resolve().parent / "templates" / "filters.css"
FILTER_SCRIPT = Path(__file__).resolve().parent / "templates" / "filters.js"
TABLE_STYLES = Path(__file__).resolve().parent / "templates" / "table.css"
TABLE_SCRIPT = Path(__file__).resolve().parent / "templates" / "table.js"
COLUMNS_SWITCH = Path(__file__).resolve().parent / "templates" / "columns_switch.html"
COSTS_SWITCH = Path(__file__).resolve().parent / "templates" / "costs_switch.html"
RESULTS_TEMPLATE = Path(__file__).resolve().parent / "templates" / "results.html"
VARIANT_TEMPLATE = Path(__file__).resolve().parent / "templates" / "variant.html"
HEADER_RETURN_COLUMNS = ("Return", "Max DD", "Return / DD")
ENTRY_PERIOD_HEADERS = ("Trades", "W", "BE", "L", "Win rate")
NO_TRADES = '<p class="empty">No trades</p>'
TRADE_ROWS_PER_PAGE = 1_000
TRADE_CHART_BEFORE_BARS = 20
TRADE_CHART_AFTER_BARS = 20
__all__ = [
    "COLUMNS_SWITCH", "FILTER_ORDERS", "FILTER_SPECS", "UNDEFINED_RATIO_COLUMNS", "add_param_filters", "class_attribute", "fill_rule_tags",
    "filter_assets", "filter_attrs", "format_metric", "metric_class", "render_filters", "reset_output_dirs", "size_warnings", "sort_header", "table_assets",
    "write_results_html", "write_trade_html",
]


def reset_output_dirs() -> None:
    root = ROOT.resolve()
    for folder in (RESULTS_DIR, TRADES_DIR):
        resolved = folder.resolve()
        if root not in resolved.parents:
            raise RuntimeError(f"Refusing to clear outside workspace: {resolved}")
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)


def write_trade_html(data: pd.DataFrame, trade: dict, strategy: types.ModuleType, strategy_params: dict) -> Path | None:
    import plotly.graph_objects as go

    TRADES_DIR.mkdir(exist_ok=True)
    start = max(0, trade["entry_i"] - TRADE_CHART_BEFORE_BARS)
    if pd.notna(trade.get("plot_start_time")):
        plot_i = data.index.searchsorted(pd.Timestamp(trade["plot_start_time"]), side="left")
        start = min(max(0, plot_i), trade["entry_i"])
    end = min(len(data), trade["exit_i"] + TRADE_CHART_AFTER_BARS + 1)
    view = data.iloc[start:end]
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=view.index,
                open=view["open"],
                high=view["high"],
                low=view["low"],
                close=view["close"],
                name="price",
            )
        ]
    )
    plot_indicators = getattr(strategy, "plot_indicators", None)
    if callable(plot_indicators):
        plot_indicators(
            fig,
            data=data,
            view=view,
            asset=trade["asset"],
            timeframe=trade["timeframe"],
            params={**strategy_params, "trade": trade, "tick_size": trade["tick_size"]},
        )
    color = "green" if trade["side"] == Side.LONG else "red"
    fig.add_trace(go.Scatter(x=[trade["entry_time"]], y=[trade["entry"]], mode="markers", name="entry", marker={"color": color, "size": 10}))
    for fill in trade["exits"]:
        gap = " (gap)" if fill["gap_exit"] else ""
        name = f'{fill["exit_reason"]} {fill["qty"]:g}{gap}'
        fig.add_trace(go.Scatter(x=[fill["exit_time"]], y=[fill["exit"]], mode="markers", name=name, marker={"color": "black", "size": 10}))
    fig.add_hline(y=trade["stop"], line_dash="dot", line_color="red", annotation_text="stop")
    for target in trade["targets"]:
        fig.add_hline(y=target["price"], line_dash="dot", line_color="green", annotation_text=f'{target["r"]:g}R target')
    labels = (trade["strategy"], trade["asset"], trade["timeframe"], trade["low_timeframe"])
    params_label = trade.get("params_label", "")
    stop_distance_limits = [trade["stop_distance_limits"]] if trade.get("stop_distance_limits") else []
    title = " ".join([*variant_parts(*labels, trade.get("session"), params_label), str(trade["side"]), trade["exit_mode"], *stop_distance_limits])
    fig.update_layout(title=title, xaxis_rangeslider_visible=False, xaxis_title="time (UTC)")

    stamp = pd.Timestamp(trade["entry_time"]).strftime("%Y-%m-%d_%H%M")
    rr = clean_exit_name(f"{trade['risk_reward_ratio']:g}RR")
    session = clean_exit_name(str(trade["session"])) if trade.get("session") else None
    params = clean_exit_name(params_label)
    limits = [clean_exit_name(limit) for limit in stop_distance_limits]
    base = "_".join([*variant_parts(*labels, session, params), rr, trade["exit_mode"], *limits, stamp, str(trade["side"])])
    path = TRADES_DIR / f"{base}.html"
    n = 2
    while path.exists():
        path = TRADES_DIR / f"{base}_{n}.html"
        n += 1
    try:
        fig.write_html(path, include_plotlyjs="cdn")
    except Exception as exc:
        print(f"warning: could not write trade chart {path}: {exc}")
        return None
    return path


def format_metric(column: str, value: MetricValue) -> str:
    if isinstance(value, (tuple, list)):
        return " / ".join(format_metric(column, item) for item in value)
    column = OOS_FINANCIAL_COLUMNS.get(column, column)
    if column == "Selected":
        return "yes" if value else ""
    if isinstance(value, (float, int)) and not math.isfinite(float(value)):
        return "" if column == "WFE" else "N/A"
    if column == "WFE":
        return f"{float(value):.2f}%"
    if column in {"Return", "Max DD"}:
        prefix = "+" if column == "Return" and float(value) > 0 else ""
        return f"{prefix}{float(value):.2f}%"
    if column in {"Return / DD", "Sharpe Ratio", "Profit Factor"}:
        return f"{float(value):.2f}"
    if column == BREAK_EVEN_COLUMN:
        return f"{float(value):.2f}x"
    if column == ESTIMATED_ASK_COLUMN:
        return f"{int(value)}"
    if column == "Win Rate":
        return f"{float(value):.2f}%"
    if column.endswith(" R"):
        return f"{float(value):+.2f}R"
    return str(value)


def metric_class(column: str, value: float) -> str:
    column = OOS_FINANCIAL_COLUMNS.get(column, column)
    if column == "Return" or column.endswith("Expectancy R"):
        return "good" if float(value) > 0 else "bad" if float(value) < 0 else ""
    return ""


def _detail_table(headers: list[str], rows: list[list[object]]) -> str:
    head = "".join(f"<th>{html_escape(header)}</th>" for header in headers)
    body = "\n".join("<tr>" + "".join(f"<td>{html_escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="detail-scroll"><table class="detail-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _r(value) -> str:
    return f"{float(value):+.2f}R"


def _outcome_table(periods: dict[str, dict], with_costs: bool) -> str:
    rows = [
        [
            period,
            stats["Group"],
            stats["Trades"],
            stats["Wins"],
            stats["BE"],
            stats["Losses"],
            f'{stats["Win Rate"]:.2f}%',
            _r(stats["Avg Win R"]),
            _r(stats["Avg Loss R"]),
            _r(stats["Expectancy R"]),
            *([_r(stats["Gross Expectancy R"])] if with_costs else []),
            stats["Max Losing Streak"],
            stats["Avg Duration"],
            stats["Median Duration"],
        ]
        for period, analytics in periods.items()
        for stats in analytics["outcomes"]
    ]
    net = " net" if with_costs else ""
    headers = [
        "Period", "Group", "Trades", "W", "BE", "L", "Win rate", f"Avg win{net}", f"Avg loss{net}", f"Expectancy{net}",
        *(["Expectancy gross"] if with_costs else []), "Max losing streak", "Avg duration", "Median duration",
    ]
    return _detail_table(headers, rows)


def _entry_period_cells(stats: dict | None) -> str:
    values = [""] * len(ENTRY_PERIOD_HEADERS)
    if stats is not None:
        values = [stats["Trades"], stats["Wins"], stats["BE"], stats["Losses"], f'{stats["Win Rate"]:.2f}%']
    first, *others = values
    return f'<td class="group-start">{first}</td>' + "".join(f"<td>{value}</td>" for value in others)


def _entry_period_table(name: str, trades: list[dict], periods: dict[str, dict]) -> str:
    entry_periods = [stats["Period"] for stats in period_stats(trades, name)]
    if not entry_periods:
        return NO_TRADES
    groups = [{stats["Period"]: stats for stats in analytics[name]} for analytics in periods.values()]
    first, *others = ENTRY_PERIOD_HEADERS
    group_headers = f'<th class="group-start">{first}</th>' + "".join(f"<th>{header}</th>" for header in others)
    group_titles = "".join(
        f'<th class="group-start" colspan="{len(ENTRY_PERIOD_HEADERS)}" scope="colgroup">{html_escape(period)}</th>' for period in periods
    )
    body = "\n".join(
        f"<tr><td>{html_escape(entry_period)}</td>"
        + "".join(_entry_period_cells(group.get(entry_period)) for group in groups)
        + "</tr>"
        for entry_period in entry_periods
    )
    return (
        '<div class="detail-scroll"><table class="detail-table entry-periods"><thead>'
        f"<tr><td></td>{group_titles}</tr><tr><th>{name.title()}</th>{group_headers * len(groups)}</tr>"
        f"</thead><tbody>{body}</tbody></table></div>"
    )


def _entry_period_section(name: str, trades: list[dict], periods: dict[str, dict]) -> str:
    return f"<section><h2>Entry {name} (UTC)</h2>{_entry_period_table(name, trades, periods)}</section>"


def _exit_path(trade: dict) -> str:
    parts = []
    for fill in trade["exits"]:
        label = f'{fill["target_r"]:g}R' if fill["target_r"] is not None else f'{fill["realized_r"]:+.2f}R {fill["exit_reason"]}'
        gap = " (gap)" if fill["gap_exit"] else ""
        parts.append(f'{fill["qty"]:g} @ {label}{gap}')
    return ", ".join(parts)


def _managed_summary(periods: dict[str, dict], exit_mode: str, with_costs: bool) -> str:
    net, gross = (" net", " gross") if with_costs else ("", "")
    rows = [
        [
            period,
            *(analytics["managed"][f"{reason.title()} Completions"] for reason in ExitReason),
            *(_r(analytics["managed"][f"Avg {name} R"]) for name in ("Realized", "MFE", "Giveback")),
        ]
        for period, analytics in periods.items()
    ]
    headers = [
        "Period", *(f"{reason.title()} completions" for reason in ExitReason), f"Avg realized{net}", f"Avg MFE{gross}", f"Avg giveback{gross}",
    ]
    return f"<section><h2>{html_escape(exit_mode.title())} summary</h2>{_detail_table(headers, rows)}</section>"


def _trade_row(trade: dict, oos_cutoff: int | None, with_costs: bool) -> str:
    chart_path = trade.get("chart_path")
    chart = "-"
    if chart_path:
        name = html_escape(Path(chart_path).name, quote=True)
        chart = f'<a href="../../../trades/{name}" target="_blank" rel="noopener">chart</a>'
    outcome, realized_keys = ("net_outcome", ("net_realized_r", "realized_r")) if with_costs else ("outcome", ("realized_r",))
    realized = "".join(f"<td>{_r(trade[key])}</td>" for key in realized_keys)
    sample = ""
    if oos_cutoff is not None:
        sample = f'<td>{"in-sample" if entered_in_sample(trade, oos_cutoff) else "out-of-sample"}</td>'
    return (
        '<tr class="trade-row">'
        f"<td>{chart}</td>"
        f'<td class="pinned">{html_escape(pd.Timestamp(trade["entry_time"]).strftime("%Y-%m-%d %H:%M"))}</td>'
        f'<td>{html_escape(pd.Timestamp(trade["exit_time"]).strftime("%Y-%m-%d %H:%M"))}</td>'
        f'<td>{html_escape(str(trade["holding_duration"]))}</td>'
        f'<td>{html_escape(str(trade["side"]))}</td>'
        f'<td>{html_escape(str(trade[outcome]).replace("_", " ").title())}</td>'
        f'<td>{html_escape(_exit_path(trade))}</td>'
        f'<td>{float(trade["risk_reward_ratio"]):g}R</td>'
        f"{realized}"
        f'<td>{_r(trade["mfe_r"])}</td>'
        f'<td>{_r(trade["giveback_r"])}</td>'
        f'<td>{trade["leverage_used"]:.2f}x</td>'
        f'<td>{"capped" if trade["capped"] else ""}</td>'
        f"{sample}</tr>"
    )


def _trade_table(trades: list[dict], oos_cutoff: int | None = None, with_costs: bool = False) -> str:
    if not trades:
        return NO_TRADES
    net, gross = (" net", " gross") if with_costs else ("", "")
    headers = [
        "Exit UTC", "Duration", "Side", f"Outcome{net}", f"Exit path{gross}", "Target", f"Realized{net}",
        *(["Realized gross"] if with_costs else []), f"MFE{gross}", f"Giveback{gross}", "Leverage used", "Capped", *([] if oos_cutoff is None else ["Sample"]),
    ]
    head = '<th scope="col">Trade</th><th scope="col" class="pinned">Entry UTC</th>' + "".join(
        f'<th scope="col">{header}</th>' for header in headers
    )
    rows = "".join(_trade_row(trade, oos_cutoff, with_costs) for trade in trades)
    return (
        '<div class="table-frame"><div class="table-box" role="region" aria-label="Trades" tabindex="0"><table class="data-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div></div>"
    )


def _period_box(row: pd.Series, period: str, stats: dict, with_costs: bool) -> str:
    net = " net" if with_costs else ""
    expectancy = float(stats["Expectancy R"])
    tone = class_attribute(metric_class("Expectancy R", expectancy))
    main, oos = ("", "OOS ") if period == OUT_OF_SAMPLE else (" main", "")
    values = [
        *([("Expectancy gross", _r(stats["Gross Expectancy R"]))] if with_costs else []),
        ("Trades", stats["Trades"]),
        ("W / BE / L", f'{stats["Wins"]} / {stats["BE"]} / {stats["Losses"]}'),
        *((f"{column}{net}", format_metric(column, net_value(row[f"{oos}{column}"]))) for column in HEADER_RETURN_COLUMNS),
    ]
    details = "".join(f"<div><dt>{label}</dt><dd>{html_escape(str(value))}</dd></div>" for label, value in values)
    return (
        f'<div class="period-box{main}"><h2>{period}</h2><dl>'
        f'<div class="headline"><dt>Expectancy{net}</dt><dd{tone}>{_r(expectancy)}</dd></div>{details}</dl></div>'
    )


def _selected_and_ranks(row: pd.Series) -> str:
    selected = format_metric("Selected", row["Selected"]) or "no"
    return f'<p class="selected-and-ranks">Selected {selected} | IS Rank {row["IS Rank"]} | OOS Rank {row["OOS Rank"]}</p>'


def _spanning_note(row: pd.Series) -> str:
    spanning = int(row["Spanning"])
    if not spanning:
        return ""
    counted, owner = ("1 spanning trade counts", "its") if spanning == 1 else (f"{spanning} spanning trades count", "their")
    return f'<p class="spanning-note">{counted} as in-sample while {owner} P&amp;L is in the out-of-sample return.</p>'


def _variant_summary(row: pd.Series, periods: dict[str, dict], oos_cutoff: int | None, with_costs: bool) -> str:
    boxes = "".join(_period_box(row, period, analytics["outcomes"][0], with_costs) for period, analytics in periods.items())
    selected_and_ranks, spanning_note = ("", "") if oos_cutoff is None else (_selected_and_ranks(row), _spanning_note(row))
    return f'{selected_and_ranks}<div class="period-boxes">{boxes}</div>{spanning_note}'


def _quarter_section(quarters: list[dict], with_costs: bool) -> str:
    net = " net" if with_costs else ""
    rows = [
        [
            f'{quarter["Quarter"]} (partial)' if quarter["Partial"] else quarter["Quarter"],
            format_metric("Return", quarter["Return"]),
            quarter["Trades"],
            _r(quarter["Expectancy R"]) if quarter["Trades"] else "",
        ]
        for quarter in quarters
    ]
    headers = ["Quarter", f"Return{net}", "Trades", f"Expectancy{net}"]
    return f"<section><h2>{OUT_OF_SAMPLE} quarters</h2>{_detail_table(headers, rows)}</section>"


def _variant_sections(row: pd.Series, trades: list[dict], periods: dict[str, dict], oos_cutoff: int | None, with_costs: bool) -> str:
    exit_mode = str(row["Exit Mode"])
    gap_exits = _detail_table(["Period", "Gap exits"], [[period, analytics["Gap Exits"]] for period, analytics in periods.items()])
    weekday, month, year = (_entry_period_section(name, trades, periods) for name in ("weekday", "month", "year"))
    sections = [
        f"<section><h2>Outcomes</h2>{_outcome_table(periods, with_costs)}</section>",
        f"<section><h2>Exits</h2>{gap_exits}</section>",
        f'<div class="detail-grid">{weekday}{month}</div>',
        year,
    ]
    if row.get("IS Rank") == 1 and isinstance(row.get("_oos_quarters"), list):
        sections.insert(1, _quarter_section(row["_oos_quarters"], with_costs))
    if exit_mode != "fixed":
        sections.append(_managed_summary(periods, exit_mode, with_costs))
    custom_metrics = row.get("_strategy_metrics", {})
    if custom_metrics:
        whole_period = "" if oos_cutoff is None else f" ({WHOLE_PERIOD})"
        sections.append(f'<section><h2>Strategy metrics{whole_period}</h2>{_detail_table(["Metric", "Value"], [[name, "" if pd.isna(value) else value] for name, value in custom_metrics.items()])}</section>')
    strategy_params = row.get("_strategy_params", {})
    if strategy_params:
        param_rows = [[name, format_param_value(value)] for name, value in strategy_params.items()]
        sections.append(f'<section><h2>Strategy parameters</h2>{_detail_table(["Parameter", "Value"], param_rows)}</section>')
    return "".join(sections)


def _variant_filename(variant_id: int, page: int = 1) -> str:
    stem = f"{variant_id:06d}"
    return f"{stem}.html" if page == 1 else f"{stem}-p{page}.html"


def _pagination(variant_id: int, page: int, page_count: int, start: int, stop: int, total: int) -> str:
    previous = (
        f'<a rel="prev" href="{_variant_filename(variant_id, page - 1)}">Previous</a>' if page > 1 else "<span></span>"
    )
    next_page = (
        f'<a rel="next" href="{_variant_filename(variant_id, page + 1)}">Next</a>'
        if page < page_count
        else "<span></span>"
    )
    range_text = f"trades {start + 1}-{stop} of {total}" if total else "0 trades"
    return (
        f'<nav class="pagination">{previous}<span>Page {page} of {page_count} | '
        f"{range_text}</span>{next_page}</nav>"
    )


def _write_variant_pages(
    row: pd.Series,
    variant: Variant,
    variant_id: int,
    variants_dir: Path,
    template: Template,
    generated: str,
    with_costs: bool,
    assets: dict[str, str],
) -> None:
    trades = decode_analytics(row["_analytics"])["trades"]
    oos_cutoff = row.get("_oos_cutoff")
    oos_cutoff = int(oos_cutoff) if oos_cutoff is not None and pd.notna(oos_cutoff) else None
    exit_mode = str(row["Exit Mode"])
    value_key = "net_realized_r" if with_costs else "realized_r"
    periods = {
        period: analyze_trades(period_trades, exit_mode, value_key)
        for period, period_trades in trades_by_period(trades, oos_cutoff).items()
    }
    summary = _variant_summary(row, periods, oos_cutoff, with_costs)
    mode = html_escape(exit_mode.title())
    page_count = max(1, (len(trades) + TRADE_ROWS_PER_PAGE - 1) // TRADE_ROWS_PER_PAGE)
    for page in range(1, page_count + 1):
        start = (page - 1) * TRADE_ROWS_PER_PAGE
        stop = min(start + TRADE_ROWS_PER_PAGE, len(trades))
        pagination = _pagination(variant_id, page, page_count, start, stop, len(trades))
        trade_section = f'<section><h2>{mode} trades</h2>{_trade_table(trades[start:stop], oos_cutoff, with_costs)}</section>'
        html = template.substitute(
            title=html_escape(variant.full_text()),
            heading=variant.full_html(),
            summary=summary,
            page_note=f"Trade page {page} of {page_count}" if page_count > 1 else "Variant details",
            sections=_variant_sections(row, trades, periods, oos_cutoff, with_costs) if page == 1 else "",
            trade_section=trade_section,
            pagination=pagination,
            generated=generated,
            **assets,
        )
        (variants_dir / _variant_filename(variant_id, page)).write_text(html, encoding="utf-8")


def size_warnings(table: pd.DataFrame, asset_configs: Mapping[str, AssetConfig], mode: SizingMode) -> list[str]:
    if "_undersized" not in table:
        return []
    return [
        f"warning: {variant.full_text()}: {_size_warning(row, asset_configs[row['Asset']], mode)}"
        for (_, row), variant in zip(table.iterrows(), describe_variants(table).variants)
        if row["_undersized"] > 0
    ]


def _size_warning(row: pd.Series, asset_cfg: AssetConfig, mode: SizingMode) -> str:
    undersized, over_margin = row["_undersized"], row["_over_margin"]
    text = f"{undersized} signals discarded with a size below min_qty"
    if over_margin:
        text += f", {over_margin} shrunk below it by the margin check"
    if over_margin == undersized:
        return f"{text}; raise --capital"
    text += f"; raise --{mode} or --capital"
    whole_units = mode != SizingMode.QUANTITY and float(asset_cfg.min_qty).is_integer()
    return f"{text}, or size by --quantity" if whole_units else text


def _sizing_tag(config: RunConfig) -> str:
    mode, text = config.sizing_flag()
    amounts = []
    for item in csv_items(text) or [f"{DEFAULT_SIZING_VALUE:g}"]:
        asset, _, value = item.rpartition("=")
        amount = Sizing(mode, float(value)).amount()
        amounts.append(f"{asset.strip().upper()}={amount}" if asset else amount)
    return f"sizing {mode.title()} {', '.join(amounts)}"


def _filter_text(column: str, value) -> str:
    if pd.isna(value) or (column == "Stop Distance" and not value):
        return "None"
    if column == "Selected":
        return "yes" if value else "no"
    return str(value)


def _filter_values(column: str, value) -> list[str]:
    return [_filter_text(column, item) for item in (value if isinstance(value, tuple) else (value,))]


def add_param_filters(table: pd.DataFrame, variants: tuple[Variant, ...]) -> tuple[pd.DataFrame, tuple[tuple[str, str, str], ...]]:
    names = dict.fromkeys(param.name for variant in variants for param in variant.params if param.differs)
    specs = tuple((f"param-{index}", name, f"_param_filter_{index}") for index, name in enumerate(names))
    values = [{param.name: param.value for param in variant.params} for variant in variants]
    return table.assign(**{column: [params.get(name) for params in values] for _, name, column in specs}), specs


def filter_assets() -> dict[str, str]:
    return {
        "filter_styles": FILTER_STYLES.read_text(encoding="utf-8"),
        "filter_script": FILTER_SCRIPT.read_text(encoding="utf-8"),
    }


def filter_attrs(row: Mapping[str, object] | pd.Series, specs: tuple[tuple[str, str, str], ...]) -> str:
    attrs = []
    for key, _, column in specs:
        value = ",".join(_filter_values(column, row.get(column)))
        attrs.append(f'data-{key}="{html_escape(value, quote=True)}"')
    return " ".join(attrs)


def _natural_parts(text: str) -> list[str | float]:
    return [float(part) if index % 2 else part for index, part in enumerate(NUMBER_IN_TEXT.split(text.casefold()))]


def _filter_sort_key(key: str, value: str, orders: dict[str, dict[str, int]]) -> tuple:
    order = orders.get(key, {})
    base = value.partition("=")[0]
    return order.get(base, len(order)), _natural_parts(value)


def render_filters(
    table: pd.DataFrame,
    specs: tuple[tuple[str, str, str], ...] = FILTER_SPECS,
    orders: dict[str, dict[str, int]] = FILTER_ORDERS,
    counted: str = "variants",
) -> str:
    menus = []
    for key, label, column in specs:
        if column not in table:
            continue
        values = sorted(
            dict.fromkeys(option for value in table[column] for option in _filter_values(column, value)),
            key=lambda value: _filter_sort_key(key, value, orders),
        )
        if len(values) < 2:
            continue
        options = []
        for index, value in enumerate(values):
            safe_value = html_escape(value, quote=True)
            option_id = f"filter-{key}-{index}"
            options.append(
                f'<label class="filter-option" for="{option_id}"><input id="{option_id}" type="checkbox" '
                f'data-filter-key="{key}" value="{safe_value}" checked><span>{html_escape(value) or "(empty)"}</span></label>'
            )
        count = len(values)
        list_attr = " data-filter-list" if any(isinstance(value, tuple) for value in table[column]) else ""
        menus.append(
            f'<details class="filter-menu" data-filter-menu="{key}"{list_attr}><summary><span>{html_escape(label)}</span>'
            f'<span class="filter-selection">{count}/{count}</span></summary><div class="filter-options">'
            f'{"".join(options)}</div></details>'
        )
    if not menus:
        return ""
    count = len(table)
    return (
        '<section class="filter-bar" id="filter-bar" aria-label="Variant filters">'
        f'<div class="filter-menus">{"".join(menus)}</div><div class="filter-status">'
        f'<span id="filter-match-count" aria-live="polite">{count} of {count} {counted}</span>'
        '<button type="button" id="reset-filters">Reset filters</button></div></section>'
    )


def table_assets() -> dict[str, str]:
    return {
        "table_styles": TABLE_STYLES.read_text(encoding="utf-8"),
        "table_script": TABLE_SCRIPT.read_text(encoding="utf-8"),
    }


def sort_header(label: str, attributes: str = "") -> str:
    return f'<th scope="col" aria-sort="none"{attributes}><button type="button" class="sort-button">{label}</button></th>'


def class_attribute(*names: str) -> str:
    present = " ".join(filter(None, names))
    return f' class="{present}"' if present else ""


def _extra_class(column: str) -> str:
    return "extra" if column in RESULTS_EXTRA_COLUMNS else ""


def _render_header(column: str, with_costs: bool) -> str:
    label = html_escape(HTML_LABELS.get(column, column))
    paired = with_costs and column in COST_PAIR_COLUMNS
    suffix = f' <span class="pair-label">{_pair_html("Gross", "Net")}</span>' if paired else ""
    first_sort = ' data-first-sort="ascending"' if column in LOWEST_FIRST_COLUMNS else ""
    return sort_header(label + suffix, class_attribute(_extra_class(column)) + first_sort)


def _variant_cell(variant: Variant, variant_id: int) -> str:
    return (
        f'<td class="variant pinned" data-sort-value="{html_escape(variant.sort_text, quote=True)}">'
        f'<a href="variants/{_variant_filename(variant_id)}" target="_blank" rel="noopener">'
        f"{variant.html()}</a></td>"
    )


def _pair_html(gross: str, net: str, gross_class: str = "", net_class: str = "") -> str:
    separator = '<span class="separator"> / </span>' if gross or net else ""
    return (
        f'<span{class_attribute("gross", gross_class)}>{html_escape(gross)}</span>{separator}'
        f'<span{class_attribute("net", net_class)}>{html_escape(net)}</span>'
    )


def _sort_value(column: str, value: float, row: pd.Series) -> str:
    if any(row.get(count) == 0 for count in TRADE_COUNTS_BY_DEPENDENT_COLUMN.get(column, ())):
        return ""
    return str(float(value)) if math.isfinite(float(value)) else ""


def _cell_text(column: str, value: float) -> str:
    if column not in UNDEFINED_RATIO_COLUMNS and not math.isfinite(float(value)):
        return ""
    return format_metric(column, value)


def _render_cell(column: str, row: pd.Series) -> str:
    value = row[column]
    extra = _extra_class(column)
    if isinstance(value, (tuple, list)):
        gross, net = value
        content = _pair_html(*(_cell_text(column, half) for half in value), *(metric_class(column, half) for half in value))
        return (
            f'<td{class_attribute(extra)} data-sort-value="{_sort_value(column, net, row)}" '
            f'data-gross-sort-value="{_sort_value(column, gross, row)}">{content}</td>'
        )
    class_attr = class_attribute(metric_class(column, value), extra)
    return f'<td{class_attr} data-sort-value="{_sort_value(column, value, row)}">{html_escape(_cell_text(column, value))}</td>'


def fill_rule_tags(config: RunConfig) -> list[str]:
    tags = []
    if config.target_fill != TargetFill.TICK_THROUGH:
        tags.append(f"target fill {config.target_fill.replace('_', ' ')}")
    if config.intrabar != IntrabarRule.PATH:
        tags.append(f"intrabar {config.intrabar.replace('_', ' ')}")
    return tags


def _detail_links(config: RunConfig) -> str:
    pages = (
        (config.permutations, "in_sample_permutation.html", "In-sample permutation test"),
        (config.oos_permutations, "out_of_sample_permutation.html", "Out-of-sample permutation test"),
        (config.walk_forward, "walk_forward.html", "Walk-forward"),
        (config.walk_forward_permutations, "walk_forward_permutation.html", "Walk-forward permutation test"),
    )
    return "".join(f'<a class="details-link" href="{page}">{label}</a>\n' for written, page, label in pages if written)


def _wipe_out_tags(table: pd.DataFrame, variants: tuple[Variant, ...]) -> list[str]:
    if "_wiped_out" not in table:
        return []
    return [
        f"{variant.full_text()} wiped out at {pd.Timestamp(wiped_out).strftime('%Y-%m-%d %H:%M')} UTC"
        for wiped_out, variant in zip(table["_wiped_out"], variants)
        if pd.notna(wiped_out)
    ]


def write_results_html(
    table: pd.DataFrame, config: RunConfig, columns: list[str] | None = None, splits: list[Split] | None = None
) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    columns = columns or [column for column in table.columns if not column.startswith("_") and column not in {"Gross", "Net"}]
    columns = [column for column in RESULTS_COLUMNS if column in columns]
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "_".join(config.strategies)
    bundle_dir = RESULTS_DIR / f"{safe_name}_results_{stamp}"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    variants_dir = bundle_dir / "variants"
    variants_dir.mkdir(parents=True)
    assets = table_assets()
    variant_template = Template(VARIANT_TEMPLATE.read_text(encoding="utf-8"))
    described = describe_variants(table)
    table, param_specs = add_param_filters(table, described.variants)
    filter_specs = (*FILTER_SPECS, SELECTED_FILTER_SPEC, *param_specs)
    rows = []
    for variant_id, ((_, row), variant) in enumerate(zip(table.iterrows(), described.variants)):
        rows.append(
            f'<tr data-variant-id="{variant_id}" {filter_attrs(row, filter_specs)}>'
            + _variant_cell(variant, variant_id)
            + "".join(_render_cell(col, row) for col in columns)
            + "</tr>"
        )
        _write_variant_pages(row, variant, variant_id, variants_dir, variant_template, generated, config.with_costs, assets)
    tags = [
        f'<span class="tag">{html_escape(tag)}</span>'
        for tag in (
            f"{config.time_period} period",
            f"{config.operation.replace('_', ' ')} operations",
            f"RR {config.risk_reward_ratio}",
            f"exit modes {config.exit_mode}",
            *([f"stop distance {config.stop_distance}"] if config.stop_distance else []),
            _sizing_tag(config),
            f"${config.capital:,.0f} capital",
            f"costs {'on' if config.with_costs else 'off'}",
        )
    ]
    if config.session_exit:
        tags.append('<span class="tag">session exit on</span>')
    tags.extend(f'<span class="tag">{html_escape(tag)}</span>' for tag in fill_rule_tags(config))
    if config.sessions and config.sessions.lower() != "none":
        tags.append(f'<span class="tag">sessions {html_escape(config.sessions)}</span>')
    if config.days:
        tags.append(f'<span class="tag">days {html_escape(", ".join(DAY_NAMES[day] for day in sorted(config.days)))}</span>')
    if config.months:
        tags.append(
            f'<span class="tag">months {html_escape(", ".join(MONTH_NAMES[month - 1] for month in sorted(config.months)))}</span>'
        )
    if config.max_trades is not None:
        tags.append(f'<span class="tag">first {config.max_trades} closed trades per variant</span>')
    for split in splits or ():
        tags.extend(f'<span class="tag">{html_escape(tag)}</span>' for tag in split_tags(split))
    if splits:
        tags.extend(
            f'<span class="tag">{html_escape(tag)}</span>'
            for tag in (*ranking_tags(config.select_by, config.select_top, config.min_trades), variant_count(len(table)))
        )
        tags.extend(f'<span class="tag">{html_escape(tag)}</span>' for tag in selection_tags(table))
    tags.extend(f'<span class="tag">{html_escape(tag)}</span>' for tag in _wipe_out_tags(table, described.variants))
    if config.trade_html == 0:
        tags.append('<span class="tag">trade charts off</span>')
    elif config.trade_html is not None:
        tags.append(f'<span class="tag">first {config.trade_html} trade charts per variant</span>')
    strategy_label = ", ".join(config.strategies)
    template = Template(RESULTS_TEMPLATE.read_text(encoding="utf-8"))
    html = template.substitute(
        title=f"{html_escape(strategy_label)} results",
        strategy=html_escape(strategy_label),
        tags="\n".join(tags),
        bias_link='<a class="details-link" href="bias.html">Bias</a>\n' if config.bias else "",
        detail_links=_detail_links(config),
        filters=render_filters(table, filter_specs),
        **filter_assets(),
        **assets,
        columns_switch=COLUMNS_SWITCH.read_text(encoding="utf-8"),
        costs_switch=COSTS_SWITCH.read_text(encoding="utf-8") if config.with_costs else "",
        costs_attr=' data-costs="net"' if config.with_costs else "",
        shared_values=described.shared_html(),
        columns=sort_header("Variant", ' class="pinned" data-sort-type="text"')
        + "".join(_render_header(col, config.with_costs) for col in columns),
        rows="\n".join(rows),
        generated=generated,
    )
    path = bundle_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
