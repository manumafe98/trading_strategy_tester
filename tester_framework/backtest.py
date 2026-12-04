from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

import numpy as np
import pandas as pd

from .analytics import classify_outcome, daily_sharpe, profit_factor, return_over_drawdown, trade_stats
from .costs import CostsPaid, Financing
from .data import BAR_DURATIONS, bar_closes, market_session_starts, reject_ask_below_bid, require_ask_columns, session_labels
from .financing import NO_FINANCING, BarFinancing, FinancingSchedule, OpenTradeFinancing
from .models import DEFAULT_SIZING_VALUE, OPERATIONS, AssetConfig, ExitReason, IntrabarRule, Side, Sizing, SizingMode, StopDistanceLimits, TargetFill
from .sessions import SessionSpec, session_exit_bars
from .split import entered_in_sample, out_of_sample_quarters, walk_forward_efficiency
from .settings import BREAK_EVEN_COLUMN, ESTIMATED_ASK_COLUMN, FINANCIAL_COLUMNS, OOS_FINANCIAL_COLUMNS, SPLIT_COLUMNS
from .utils import csv_items, decimal_places
from .walk_forward import WindowBars, WindowSlice, market_session_curve


CORE_SIGNAL_COLUMNS = frozenset({"time", "side", "stop", "entry", "stop_entry", "setup_time"})
ROLL_ENTRY_BLOCK = pd.Timedelta(minutes=60)
TICK_UNIT_PRECISION = Decimal("1e-6")
UNDERSIZED = "undersized"
OVER_MARGIN = "over margin"
QTY_STEP_TOLERANCE = 1e-9
TARGET_FILLS = tuple(rule.value for rule in TargetFill)
INTRABAR_RULES = tuple(rule.value for rule in IntrabarRule)

__all__ = ["INTRABAR_RULES", "TARGET_FILLS", "add_trade_counts", "result_columns", "risk_reward_ratios", "run_backtest", "sizing_value_for", "validate_quantity"]


def risk_reward_ratios(value: str | None) -> list[float]:
    ratios = []
    for part in csv_items(value) or ["1"]:
        try:
            rr = float(part)
        except ValueError:
            raise ValueError(f"--risk_reward_ratio must be numeric, got: {part}") from None
        if not math.isfinite(rr) or rr <= 0:
            raise ValueError("--risk_reward_ratio must be positive")
        ratios.append(rr)
    return ratios


def sizing_value_for(
    asset: str, mode: SizingMode, text: str, assets: tuple[str, ...] | list[str], fallback: float | None = DEFAULT_SIZING_VALUE
) -> float:
    flag = f"--{mode}"
    default = fallback
    overrides = {}
    for part in csv_items(text):
        if "=" in part:
            key, value = part.split("=", 1)
            key = key.strip().upper()
            if not key:
                raise ValueError(f"{flag} asset override must have a name")
            if key not in {name.upper() for name in assets}:
                raise ValueError(f"{flag} override for unknown asset: {key}")
        else:
            value = part
            key = None
        try:
            parsed = float(value)
        except ValueError:
            raise ValueError(f"{flag} must be numeric, got: {value}") from None
        if not math.isfinite(parsed) or parsed <= 0:
            raise ValueError(f"{flag} must be finite and positive")
        if key is None:
            default = parsed
        else:
            overrides[key] = parsed
    value = overrides.get(asset.upper(), default)
    if value is None:
        raise ValueError(f"{flag} has no value for {asset}")
    return value


def validate_quantity(asset: str, quantity: float, asset_cfg: AssetConfig) -> None:
    if quantity < asset_cfg.min_qty:
        raise ValueError(f"--quantity {quantity:.12g} for {asset} is below its min_qty {asset_cfg.min_qty:.12g}")
    steps = quantity / asset_cfg.qty_step
    if abs(steps - round(steps)) > QTY_STEP_TOLERANCE * steps:
        raise ValueError(f"--quantity {quantity:.12g} for {asset} is not a multiple of its qty_step {asset_cfg.qty_step:.12g}")


def normalize_signals(signals: pd.DataFrame) -> pd.DataFrame:
    signals = pd.DataFrame(signals).copy()
    if signals.empty:
        return pd.DataFrame(columns=["time", "side", "stop"])
    if "time" not in signals.columns:
        signals = signals.reset_index().rename(columns={signals.index.name or "index": "time"})
    signals.columns = [str(c).lower() for c in signals.columns]
    missing = {"side", "stop"} - set(signals.columns)
    if missing:
        raise ValueError(f"Signals missing columns: {', '.join(sorted(missing))}")
    signals["side"] = signals["side"].astype("string").str.lower()
    valid_sides = {Side.LONG.value, Side.SHORT.value}
    invalid = sorted(set(signals["side"].dropna()) - valid_sides)
    if invalid:
        raise ValueError(f"Signals side must be long or short, got: {', '.join(invalid)}")
    signals["time"] = pd.to_datetime(signals["time"])
    signals["stop"] = pd.to_numeric(signals["stop"], errors="coerce")
    if "entry" in signals.columns:
        signals["entry"] = pd.to_numeric(signals["entry"], errors="coerce")
    if "stop_entry" in signals.columns:
        signals["stop_entry"] = pd.to_numeric(signals["stop_entry"], errors="coerce")
        if "entry" in signals.columns and (signals["entry"].notna() & signals["stop_entry"].notna()).any():
            raise ValueError("Signals must not set both entry and stop_entry")
    if "setup_time" in signals.columns:
        signals["setup_time"] = pd.to_datetime(signals["setup_time"])
        if (signals["setup_time"] > signals["time"]).any():
            raise ValueError("Signals setup_time must not be after time")
    if "plot_start_time" in signals.columns:
        signals["plot_start_time"] = pd.to_datetime(signals["plot_start_time"])
    signals = signals.dropna(subset=["time", "side", "stop"]).copy()
    signals["side"] = signals["side"].map(Side)
    return signals.sort_values("time", kind="stable")


def signal_entry_bars(signals: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    times = pd.DatetimeIndex(signals["time"])
    fills_on_signal_bar = signals.reindex(columns=["entry", "stop_entry"]).notna().any(axis=1)
    return np.where(fills_on_signal_bar, index.searchsorted(times, side="left"), index.searchsorted(times, side="right"))


def entries_in_calendar(
    entry_bars: np.ndarray, index: pd.DatetimeIndex, days: tuple[int, ...], months: tuple[int, ...]
) -> np.ndarray:
    if not days and not months:
        return np.full(len(entry_bars), True)
    in_data = entry_bars < len(index)
    times = index[np.minimum(entry_bars, len(index) - 1)]
    on_day = np.isin(times.weekday, days) if days else in_data
    in_month = np.isin(times.month, months) if months else in_data
    return in_data & on_day & in_month


def rounded_qty(qty: float, step: float) -> float:
    places = decimal_places(step)
    return round(math.floor(qty / step) * step, places)


def margin_capped_qty(qty: float, equity: float, fill_price: float, asset_cfg: AssetConfig) -> float:
    margin = asset_cfg.margin
    if margin is None or margin.needed(qty, fill_price, asset_cfg.point_value) <= equity:
        return qty
    affordable = rounded_qty(equity / margin.needed(1.0, fill_price, asset_cfg.point_value), asset_cfg.qty_step)
    while affordable > 0 and margin.needed(affordable, fill_price, asset_cfg.point_value) > equity:
        affordable = rounded_qty(affordable - asset_cfg.qty_step, asset_cfg.qty_step)
    return affordable


def tick_price(price: float, tick_size: float, direction: int) -> float:
    tick = Decimal(str(tick_size))
    units = (Decimal(str(price)) / tick).quantize(TICK_UNIT_PRECISION)
    rounding = ROUND_CEILING if direction > 0 else ROUND_FLOOR
    return float(units.to_integral_value(rounding=rounding) * tick)


def partial_targets(qty: float, risk_reward_ratio: float, step: float, min_qty: float) -> list[tuple[float, float]]:
    stages = math.floor(risk_reward_ratio)
    if stages < 2:
        return []
    units = round(qty / step)
    base, extras = divmod(units, stages)
    quantities = [base] * stages
    for i in range(stages - 1, stages - extras - 1, -1):
        quantities[i] += 1
    quantities = [round(units * step, 8) for units in quantities]
    if any(quantity < min_qty for quantity in quantities):
        return []
    target_rs = [float(r) for r in range(1, stages)] + [risk_reward_ratio]
    return list(zip(target_rs, quantities))


def _prepare_trade(
    signal: pd.Series,
    fill_price: float,
    quoted_spread: float,
    entry_time,
    asset_cfg: AssetConfig,
    current_net: float,
    sizing: Sizing,
    risk_reward_ratio: float,
    exit_mode: str,
    asset: str,
    timeframe: str,
    strategy: str,
    entry_i: int,
    stop_distance_limits: StopDistanceLimits | None,
) -> dict | str | None:
    side = Side(signal["side"])
    raw_entry = float(fill_price)
    stop = float(signal["stop"])
    if not math.isfinite(raw_entry) or not math.isfinite(stop):
        return None
    stop = tick_price(stop, asset_cfg.tick_size, -1 if side == Side.LONG else 1)
    ask = raw_entry + quoted_spread
    if (side == Side.LONG and stop >= raw_entry) or (side == Side.SHORT and stop <= raw_entry):
        return None
    if side == Side.SHORT and round((stop - ask) / asset_cfg.tick_size, 6) <= 0:
        return None
    risk_points = abs(raw_entry - stop)
    if round(risk_points / asset_cfg.tick_size, 6) < asset_cfg.min_risk_ticks:
        return None
    if stop_distance_limits is not None and not stop_distance_limits.within(risk_points, raw_entry, asset_cfg.pip_size):
        return None
    raw_qty = sizing.raw_qty(current_net, raw_entry, risk_points, asset_cfg.point_value)
    sized_qty = raw_qty if sizing.mode == SizingMode.QUANTITY else rounded_qty(raw_qty, asset_cfg.qty_step)
    qty = margin_capped_qty(sized_qty, current_net, raw_entry, asset_cfg)
    if qty < asset_cfg.min_qty:
        return UNDERSIZED if sized_qty < asset_cfg.min_qty else OVER_MARGIN

    direction = 1 if side == Side.LONG else -1
    target_specs = partial_targets(qty, risk_reward_ratio, asset_cfg.qty_step, asset_cfg.min_qty) if exit_mode == "partial" else [(risk_reward_ratio, qty)]
    if not target_specs:
        return UNDERSIZED if risk_reward_ratio >= 2 else None
    targets = [
        {
            "r": target_r,
            "price": tick_price(raw_entry + direction * risk_points * target_r, asset_cfg.tick_size, direction),
            "qty": target_qty,
        }
        for target_r, target_qty in target_specs
    ]
    trade = {
        "strategy": strategy,
        "asset": asset,
        "timeframe": timeframe,
        "risk_reward_ratio": risk_reward_ratio,
        "exit_mode": exit_mode,
        "signal_time": signal["time"],
        "entry_i": entry_i,
        "entry_time": entry_time,
        "side": side,
        "raw_entry": raw_entry,
        "entry": raw_entry,
        "stop": stop,
        "target": targets[-1]["price"],
        "targets": targets,
        "initial_risk": risk_points,
        "point_value": asset_cfg.point_value,
        "tick_size": asset_cfg.tick_size,
        "qty": qty,
        "capped": qty < sized_qty,
        "leverage_used": qty * raw_entry * asset_cfg.point_value / current_net,
        "mfe_r": 0.0,
    }
    for column, value in signal.items():
        if column not in CORE_SIGNAL_COLUMNS and column not in trade and pd.notna(value):
            trade[column] = value
    return trade


@dataclass
class _OpenTrade:
    trade: dict
    cfg: AssetConfig
    with_costs: bool
    financing: OpenTradeFinancing
    target_fill: TargetFill = TargetFill.TICK_THROUGH
    entry_spread: float = 0.0
    stop: float = field(init=False)
    remaining_qty: float = field(init=False)
    direction: int = field(init=False)
    next_target: int = 0
    exits: list[dict] = field(default_factory=list)
    peak_r: float = 0.0

    def __post_init__(self) -> None:
        self.stop = self.trade["stop"]
        self.remaining_qty = self.trade["qty"]
        self.direction = 1 if self.trade["side"] == Side.LONG else -1

    @property
    def closed(self) -> bool:
        return self.remaining_qty <= 0

    @property
    def target(self) -> dict | None:
        targets = self.trade["targets"]
        return targets[self.next_target] if self.next_target < len(targets) else None

    @property
    def _entry_price(self) -> float:
        return self.trade["raw_entry"] + self.entry_spread

    def stop_gapped(self, opened: float) -> bool:
        return opened * self.direction <= self.stop * self.direction

    def _target_reached_at(self) -> float | None:
        target = self.target
        if target is None:
            return None
        if self.target_fill == TargetFill.TOUCH:
            return target["price"]
        return float(Decimal(str(target["price"])) + self.direction * Decimal(str(self.cfg.tick_size)))

    def target_gapped(self, opened: float) -> bool:
        reached_at = self._target_reached_at()
        return reached_at is not None and opened * self.direction >= reached_at * self.direction

    def target_gap_price(self, opened: float) -> float:
        return opened if self.target_fill == TargetFill.TOUCH else self.target["price"]

    def target_between(self, start: float, end: float) -> bool:
        reached_at = self._target_reached_at()
        return reached_at is not None and start * self.direction < reached_at * self.direction <= end * self.direction

    def stop_between(self, start: float, end: float) -> bool:
        return end * self.direction <= self.stop * self.direction <= start * self.direction

    def stop_and_target_reachable(self, start: float, highest: float, lowest: float) -> bool:
        favor, adverse = (highest, lowest) if self.direction > 0 else (lowest, highest)
        return self.stop_between(start, adverse) and self.target_between(start, favor)

    def _market_costs(self, price: float, qty: float) -> CostsPaid:
        return self.cfg.costs.market_costs(price, qty, self.cfg.point_value) if self.with_costs else CostsPaid()

    def _target_costs(self, price: float, qty: float) -> CostsPaid:
        return self.cfg.costs.target_costs(price, qty, self.cfg.point_value) if self.with_costs else CostsPaid()

    def _financing_costs(self, qty: float) -> CostsPaid:
        return CostsPaid(financing=self.financing.per_unit * qty * self.cfg.point_value)

    def _quoted_spread_costs(self, exit_spread: float, qty: float) -> CostsPaid:
        return CostsPaid(spread=(self.entry_spread + float(exit_spread)) * qty * self.cfg.point_value)

    def _fill(self, qty: float, exit_price: float, exit_spread: float, exit_i: int, exit_time, reason: ExitReason, target_r, gap_exit: bool) -> None:
        trade, cfg = self.trade, self.cfg
        fill_price = float(exit_price)
        raw_exit = fill_price - float(exit_spread)
        entry_share = self._market_costs(self._entry_price, qty)
        exit_costs = self._target_costs(fill_price, qty) if reason == ExitReason.TARGET else self._market_costs(fill_price, qty)
        costs = entry_share + exit_costs + self._quoted_spread_costs(exit_spread, qty) + self._financing_costs(qty)
        gross_pnl = (raw_exit - trade["raw_entry"]) * self.direction * qty * cfg.point_value
        realized_r = (raw_exit - trade["raw_entry"]) * self.direction / trade["initial_risk"]
        self.exits.append(
            {
                "exit_i": exit_i,
                "exit_time": exit_time,
                "raw_exit": raw_exit,
                "exit": raw_exit,
                "exit_reason": reason,
                "qty": qty,
                "gross_pnl": gross_pnl,
                "net_pnl": gross_pnl - costs.total,
                **asdict(costs),
                "realized_r": realized_r,
                "target_r": target_r,
                "gap_exit": gap_exit,
            }
        )
        self.remaining_qty = max(0.0, round(self.remaining_qty - qty, 8))

    def fill_target(self, price: float, exit_spread: float, exit_i: int, exit_time, gap_exit: bool = False) -> None:
        target = self.target
        self._fill(min(self.remaining_qty, target["qty"]), price, exit_spread, exit_i, exit_time, ExitReason.TARGET, target["r"], gap_exit)
        self.next_target += 1

    def close(self, price: float, exit_spread: float, exit_i: int, exit_time, reason: ExitReason, gap_exit: bool = False) -> None:
        self.update_peak(float(price) - float(exit_spread))
        self._fill(self.remaining_qty, price, exit_spread, exit_i, exit_time, reason, None, gap_exit)

    def _realized_r(self) -> float:
        return sum(fill["qty"] / self.trade["qty"] * fill["realized_r"] for fill in self.exits)

    def update_peak(self, price: float) -> None:
        trade = self.trade
        open_r = (price - trade["raw_entry"]) * self.direction / trade["initial_risk"]
        self.peak_r = max(float(self.peak_r), self._realized_r() + self.remaining_qty / trade["qty"] * open_r)

    def trail(self, favor: float) -> None:
        trade = self.trade
        risk_points = trade["initial_risk"]
        if (favor - trade["raw_entry"]) * self.direction >= risk_points:
            next_stop = tick_price(favor - self.direction * risk_points * 0.5, self.cfg.tick_size, -self.direction)
            self.stop = max(self.stop, next_stop) if self.direction > 0 else min(self.stop, next_stop)

    def marked_equity(self, price: float, exit_spread: float, gross_cash: float, net_cash: float) -> tuple[float, float]:
        trade, cfg = self.trade, self.cfg
        realized_gross = sum(fill["gross_pnl"] for fill in self.exits)
        realized_net = sum(fill["net_pnl"] for fill in self.exits)
        gross_mtm = (price - trade["raw_entry"]) * self.direction * self.remaining_qty * cfg.point_value
        entry_costs = self._market_costs(self._entry_price, self.remaining_qty)
        exit_costs = self._market_costs(price + exit_spread, self.remaining_qty)
        quoted_spread_costs = self._quoted_spread_costs(exit_spread, self.remaining_qty)
        financing_costs = self._financing_costs(self.remaining_qty)
        net_mtm = gross_mtm - (entry_costs + exit_costs + quoted_spread_costs + financing_costs).total
        return gross_cash + realized_gross + gross_mtm, net_cash + realized_net + net_mtm

    def finalize(self) -> dict:
        trade, exits = self.trade, self.exits
        last = exits[-1]
        realized_r = self._realized_r()
        closed = trade.copy()
        closed.update({key: last[key] for key in ("exit_i", "exit_time", "raw_exit", "exit", "exit_reason")})
        gross_pnl = sum(fill["gross_pnl"] for fill in exits)
        net_pnl = sum(fill["net_pnl"] for fill in exits)
        risk_value = trade["initial_risk"] * trade["qty"] * trade["point_value"]
        net_realized_r = net_pnl / risk_value
        closed.update(
            {
                "mfe_r": self.peak_r,
                "exits": exits,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                **{cost.name: sum(fill[cost.name] for fill in exits) for cost in fields(CostsPaid)},
                "realized_r": realized_r,
                "net_realized_r": net_realized_r,
                "outcome": classify_outcome(realized_r),
                "net_outcome": classify_outcome(net_realized_r),
                "giveback_r": max(0.0, float(self.peak_r) - max(realized_r, 0.0)),
                "holding_duration": pd.Timestamp(last["exit_time"]) - pd.Timestamp(trade["entry_time"]),
            }
        )
        return closed


Leg = tuple[float, float]


@dataclass(frozen=True)
class _PriceBars:
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray

    @classmethod
    def from_columns(cls, data: pd.DataFrame, prefix: str = "") -> _PriceBars:
        opens, highs, lows, closes = (
            data[f"{prefix}{price}"].to_numpy(dtype=float, copy=False) for price in ("open", "high", "low", "close")
        )
        label = prefix.replace("_", " ")
        if not all(np.isfinite(values).all() for values in (opens, highs, lows, closes)):
            raise ValueError(f"Data {label}prices must be finite")
        if any((highs < values).any() for values in (opens, lows, closes)) or any(
            (lows > values).any() for values in (opens, highs, closes)
        ):
            raise ValueError(f"Data contains invalid {label}OHLC ranges")
        return cls(opens, highs, lows, closes)

    def high_first(self, i: int, side: Side) -> bool:
        high_distance = abs(self.highs[i] - self.opens[i])
        low_distance = abs(self.opens[i] - self.lows[i])
        return bool(high_distance < low_distance or (high_distance == low_distance and side == Side.SHORT))

    def path(self, i: int, high_first: bool) -> tuple[float, ...]:
        opened, high, low, close = self.opens[i], self.highs[i], self.lows[i], self.closes[i]
        return (opened, high, low, close) if high_first else (opened, low, high, close)


def _legs(path: tuple[float, ...]) -> list[Leg]:
    return list(zip(path, path[1:]))


def _fraction_of_leg(price: float, leg: Leg) -> float:
    start, end = leg
    return min(max((price - start) / (end - start), 0.0), 1.0) if end != start else 0.0


def _price_along(leg: Leg, fraction: float) -> float:
    start, end = leg
    return start + fraction * (end - start)


def _spread_at(price: float, exit_leg: Leg, bid_leg: Leg) -> float:
    if exit_leg == bid_leg:
        return 0.0
    fraction = _fraction_of_leg(price, exit_leg)
    return _price_along(exit_leg, fraction) - _price_along(bid_leg, fraction)


def _path_after_stop_entry(path: tuple[float, ...], level: float, side: Side) -> tuple[float, ...] | None:
    direction = 1 if side == Side.LONG else -1
    if path[0] * direction >= level * direction:
        return path
    for leg, (start, end) in enumerate(zip(path, path[1:])):
        if start * direction < level * direction <= end * direction:
            return (level, *path[leg + 1 :])
    return None


def _other_path_after_stop_entry(
    other_path: tuple[float, ...], entry_path: tuple[float, ...], path_after_entry: tuple[float, ...]
) -> tuple[float, ...]:
    if other_path == entry_path:
        return path_after_entry
    fill_leg = len(entry_path) - len(path_after_entry)
    fraction = _fraction_of_leg(path_after_entry[0], _legs(entry_path)[fill_leg])
    return (_price_along(_legs(other_path)[fill_leg], fraction), *other_path[fill_leg + 1 :])


def run_backtest(
    data: pd.DataFrame,
    signals: pd.DataFrame,
    *,
    asset: str,
    timeframe: str,
    strategy: str,
    risk_reward_ratio: float,
    exit_mode: str,
    operation: str,
    sizing: Sizing,
    capital: float,
    with_costs: bool,
    asset_cfg: AssetConfig,
    low_timeframe: str | None = None,
    max_trades: int | None = None,
    days: tuple[int, ...] = (),
    months: tuple[int, ...] = (),
    session_exit: SessionSpec | None = None,
    oos_cutoff: int | None = None,
    target_fill: TargetFill = TargetFill.TICK_THROUGH,
    intrabar: IntrabarRule = IntrabarRule.PATH,
    stop_distance_limits: StopDistanceLimits | None = None,
    financing: FinancingSchedule | None = None,
    with_quarters: bool = False,
    walk_forward: tuple[WindowBars, ...] = (),
) -> tuple[dict, list[dict]]:
    if not math.isfinite(risk_reward_ratio) or risk_reward_ratio <= 0:
        raise ValueError("--risk_reward_ratio must be positive")
    if exit_mode not in {"fixed", "trailing", "partial"}:
        raise ValueError(f"Unknown exit mode: {exit_mode}")
    if operation not in OPERATIONS:
        raise ValueError(f"Unknown operation: {operation}")
    if target_fill not in TARGET_FILLS:
        raise ValueError(f"--target_fill must be one of {', '.join(TARGET_FILLS)}; got: {target_fill}")
    if intrabar not in INTRABAR_RULES:
        raise ValueError(f"--intrabar must be one of {', '.join(INTRABAR_RULES)}; got: {intrabar}")
    target_fill, intrabar = TargetFill(target_fill), IntrabarRule(intrabar)
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("--capital must be finite and positive")
    if max_trades is not None and max_trades < 1:
        raise ValueError("--max_trades must be a positive integer")
    validate_calendar_filters(days, months)
    if sizing.mode == SizingMode.QUANTITY:
        validate_quantity(asset, sizing.value, asset_cfg)
    financed = with_costs and asset_cfg.costs.financing != Financing.NONE
    if financed and financing is None:
        raise ValueError(f"{asset} {timeframe}: costs financing {asset_cfg.costs.financing} needs a financing schedule")
    if data.empty:
        raise ValueError(f"No data for {asset} {timeframe}")
    if oos_cutoff is not None:
        if max_trades is not None:
            raise ValueError("--max_trades cannot be combined with a split")
        if oos_cutoff <= 0:
            raise ValueError("Split cutoff leaves the in-sample period with no bars")
        if oos_cutoff >= len(data):
            raise ValueError("Split cutoff leaves the out-of-sample period with no bars")
    missing_data = {"open", "high", "low", "close"} - set(data.columns)
    if missing_data:
        raise ValueError(f"Data missing columns: {', '.join(sorted(missing_data))}")
    uses_bid_ask = with_costs and asset_cfg.costs.uses_bid_ask
    if uses_bid_ask:
        require_ask_columns(data, f"{asset} {timeframe}")
    bid_bars = _PriceBars.from_columns(data)
    ask_bars = _PriceBars.from_columns(data, "ask_") if uses_bid_ask else bid_bars
    if uses_bid_ask:
        reject_ask_below_bid(data)
    annualization_timeframe = low_timeframe or timeframe
    if annualization_timeframe not in asset_cfg.bars_per_year:
        raise ValueError(f"Missing bars_per_year for {asset} {annualization_timeframe}")
    if "1d" not in asset_cfg.bars_per_year:
        raise ValueError(f"Missing bars_per_year for {asset} 1d")
    if annualization_timeframe not in BAR_DURATIONS:
        raise ValueError(f"Unknown low timeframe for {asset}: {annualization_timeframe}")
    bar_duration = BAR_DURATIONS[annualization_timeframe]
    bar_financing = BarFinancing.from_schedule(
        financing if financed else NO_FINANCING, data.index, bid_bars.opens, bid_bars.closes,
        lambda starts: bar_closes(starts, annualization_timeframe, asset_cfg),
    )

    bar_count = len(data)
    gross_curve = np.full(bar_count + 1, capital, dtype=float)
    net_curve = np.full(bar_count + 1, capital, dtype=float) if with_costs else gross_curve
    bar_gross_equity = gross_curve[1:]
    bar_net_equity = net_curve[1:]
    current_gross = capital
    current_net = capital
    last_bar_idx = 0
    trades = []
    discarded_signals = 0
    undersized_signals = 0
    over_margin_signals = 0
    wiped_out_at = None
    busy_until = -1
    fresh_from = None
    high_bar = BAR_DURATIONS.get(timeframe)
    if session_exit is not None:
        in_window, window_last_bar = session_exit_bars(data.index, session_exit)
    roll_last_bar = np.zeros(bar_count, dtype=bool)
    if "contract" in data.columns:
        contracts = data["contract"].to_numpy()
        roll_last_bar[:-1] = contracts[1:] != contracts[:-1]
    roll_last_times = data.index[roll_last_bar]
    roll_times = data.index[1:][roll_last_bar[:-1]]
    try:
        signals = normalize_signals(signals)
    except ValueError as exc:
        raise ValueError(f"{asset} {timeframe}: {exc}") from exc
    if "setup_time" in signals.columns and high_bar is None:
        raise ValueError(f"Unknown high timeframe for setup_time: {timeframe}")
    if operation == "long_only":
        signals = signals[signals["side"] == Side.LONG]
    if operation == "short_only":
        signals = signals[signals["side"] == Side.SHORT]

    entry_indexes = signal_entry_bars(signals, data.index)
    in_calendar = entries_in_calendar(entry_indexes, data.index, days, months)
    for (_, signal), entry_i, entry_in_calendar in zip(signals.iterrows(), entry_indexes.tolist(), in_calendar.tolist()):
        close_entry = pd.notna(signal.get("entry"))
        stop_entry = pd.notna(signal.get("stop_entry"))
        fills_on_signal_bar = close_entry or stop_entry
        if wiped_out_at is not None or entry_i + int(close_entry) >= bar_count or entry_i <= busy_until:
            discarded_signals += 1
            continue
        setup_time = signal.get("setup_time")
        if fresh_from is not None and pd.notna(setup_time) and setup_time < fresh_from:
            discarded_signals += 1
            continue
        if fills_on_signal_bar and data.index[entry_i] != signal["time"]:
            discarded_signals += 1
            continue
        entry_time = pd.Timestamp(data.index[entry_i])
        if not entry_in_calendar:
            discarded_signals += 1
            continue
        if session_exit is not None and (not in_window[entry_i] or (close_entry and window_last_bar[entry_i])):
            discarded_signals += 1
            continue
        next_roll = roll_last_times.searchsorted(entry_time)
        fill_time = entry_time + bar_duration if close_entry else entry_time
        if next_roll < len(roll_last_times) and roll_last_times[next_roll] - fill_time < ROLL_ENTRY_BLOCK:
            discarded_signals += 1
            continue
        roll_after_signal = roll_times.searchsorted(signal["time"], side="left" if stop_entry else "right")
        if roll_after_signal < len(roll_times) and roll_times[roll_after_signal] <= entry_time:
            discarded_signals += 1
            continue
        side = signal["side"]
        entry_bars, exit_bars = (ask_bars, bid_bars) if side == Side.LONG else (bid_bars, ask_bars)
        entry_high_first = bid_bars.high_first(entry_i, side)
        entry_path, exit_path_after_entry = (bars.path(entry_i, entry_high_first) for bars in (entry_bars, exit_bars))
        if stop_entry:
            level = float(signal["stop_entry"])
            path_after_entry = _path_after_stop_entry(entry_path, level, side)
            stop_on_wrong_side = signal["stop"] >= level if side == Side.LONG else signal["stop"] <= level
            if path_after_entry is None or stop_on_wrong_side:
                discarded_signals += 1
                continue
            exit_path_after_entry = _other_path_after_stop_entry(exit_path_after_entry, entry_path, path_after_entry)
            entry_path = path_after_entry
        bid_path_after_entry, ask_path_after_entry = (
            (exit_path_after_entry, entry_path) if side == Side.LONG else (entry_path, exit_path_after_entry)
        )

        start_i = entry_i + int(close_entry)
        if last_bar_idx < start_i:
            bar_gross_equity[last_bar_idx:start_i] = current_gross
            bar_net_equity[last_bar_idx:start_i] = current_net
            last_bar_idx = start_i

        if close_entry:
            bid_at_fill, ask_at_fill = bid_bars.closes[entry_i], ask_bars.closes[entry_i]
        else:
            bid_at_fill, ask_at_fill = bid_path_after_entry[0], ask_path_after_entry[0]
        quoted_spread = float(ask_at_fill - bid_at_fill)
        trade = _prepare_trade(
            signal, signal["entry"] if close_entry else bid_at_fill, quoted_spread, data.index[entry_i], asset_cfg, current_net, sizing,
            risk_reward_ratio, exit_mode, asset, timeframe, strategy, entry_i, stop_distance_limits,
        )
        if trade is UNDERSIZED or trade is OVER_MARGIN:
            undersized_signals += 1
        if trade is OVER_MARGIN:
            over_margin_signals += 1
        if trade is None or trade is UNDERSIZED or trade is OVER_MARGIN:
            discarded_signals += 1
            continue

        filled_at = bar_closes(data.index[[entry_i]], annualization_timeframe, asset_cfg)[0] if close_entry else entry_time
        open_trade = _OpenTrade(
            trade, asset_cfg, with_costs, bar_financing.for_trade(side, filled_at), target_fill,
            quoted_spread if side == Side.LONG else 0.0,
        )
        trailing = exit_mode == "trailing"
        for i in range(start_i, bar_count):
            high_first = bid_bars.high_first(i, side)
            if i == entry_i:
                bid_path, exit_path = bid_path_after_entry, exit_path_after_entry
            else:
                bid_path = bid_bars.path(i, high_first)
                exit_path = bid_path if exit_bars is bid_bars else exit_bars.path(i, high_first)
            opened = exit_path[0]
            open_spread = opened - bid_path[0]
            close_spread = exit_path[-1] - bid_path[-1]
            bar_time = data.index[i]
            open_trade.financing.accrue_to_bar_start(i)

            if open_trade.stop_gapped(opened):
                open_trade.close(opened, open_spread, i, bar_time, ExitReason.STOP, gap_exit=True)
                break
            open_trade.update_peak(bid_path[0])
            while open_trade.target_gapped(opened):
                open_trade.fill_target(open_trade.target_gap_price(opened), open_spread, i, bar_time, gap_exit=True)
            if open_trade.closed:
                break
            if trailing:
                open_trade.trail(opened)

            legs = list(zip(_legs(exit_path), _legs(bid_path)))
            if intrabar == IntrabarRule.STOP_FIRST and open_trade.stop_and_target_reachable(opened, max(exit_path), min(exit_path)):
                stop_spread = next(
                    _spread_at(open_trade.stop, exit_leg, bid_leg) for exit_leg, bid_leg in legs if open_trade.stop_between(*exit_leg)
                )
                open_trade.close(open_trade.stop, stop_spread, i, bar_time, ExitReason.STOP)
                break

            for exit_leg, bid_leg in legs:
                start, end = exit_leg
                if (end - start) * open_trade.direction > 0:
                    while open_trade.target_between(start, end):
                        target_price = open_trade.target["price"]
                        target_spread = _spread_at(target_price, exit_leg, bid_leg)
                        open_trade.update_peak(target_price - target_spread)
                        open_trade.fill_target(target_price, target_spread, i, bar_time)
                    if open_trade.closed:
                        break
                    if trailing:
                        open_trade.trail(end)
                elif open_trade.stop_between(start, end):
                    open_trade.close(open_trade.stop, _spread_at(open_trade.stop, exit_leg, bid_leg), i, bar_time, ExitReason.STOP)
                    break
                if (bid_leg[1] - bid_leg[0]) * open_trade.direction > 0:
                    open_trade.update_peak(bid_leg[1])

            if open_trade.closed:
                break
            open_trade.financing.accrue_to_bar_close(i)
            if session_exit is not None and window_last_bar[i]:
                open_trade.close(exit_path[-1], close_spread, i, bar_time, ExitReason.SESSION)
                break
            if roll_last_bar[i]:
                open_trade.close(exit_path[-1], close_spread, i, bar_time, ExitReason.ROLL)
                break
            if i == bar_count - 1:
                open_trade.close(exit_path[-1], close_spread, i, bar_time, ExitReason.END)
                break
            bar_gross_equity[i], bar_net_equity[i] = open_trade.marked_equity(bid_path[-1], close_spread, current_gross, current_net)

        trade = open_trade.finalize()

        current_gross += trade["gross_pnl"]
        current_net += trade["net_pnl"]
        bar_gross_equity[trade["exit_i"]] = current_gross
        bar_net_equity[trade["exit_i"]] = current_net
        last_bar_idx = trade["exit_i"] + 1
        busy_until = trade["exit_i"]
        if current_net <= 0:
            wiped_out_at = trade["exit_time"]
        if timeframe == "1d":
            label = session_labels(data.index[busy_until : busy_until + 1], asset_cfg.session_timezone, asset_cfg.session_start)
            fresh_from = market_session_starts(label + pd.Timedelta(days=1), asset_cfg)[0]
        elif high_bar is not None:
            fresh_from = pd.Timestamp(data.index[busy_until]).floor(high_bar) + high_bar
        trades.append(trade)
        if max_trades is not None and len(trades) >= max_trades:
            break

    if last_bar_idx < bar_count:
        bar_gross_equity[last_bar_idx:bar_count] = current_gross
        bar_net_equity[last_bar_idx:bar_count] = current_net

    bars_per_year = asset_cfg.bars_per_year[annualization_timeframe]
    market_sessions_per_year = asset_cfg.bars_per_year["1d"]
    labels = session_labels(data.index, asset_cfg.session_timezone, asset_cfg.session_start)
    market_session_closes = np.flatnonzero(np.append(labels[1:] != labels[:-1], True)) + 1
    if oos_cutoff is None:
        metrics = make_metrics(
            asset, timeframe, strategy, gross_curve, net_curve, trades, with_costs, market_session_closes, market_sessions_per_year,
            discarded_signals,
        )
        metrics["Undersized"] = undersized_signals
        metrics["Over Margin"] = over_margin_signals
        metrics["Wiped Out"] = wiped_out_at
        return metrics, trades
    in_sample_trades = [trade for trade in trades if entered_in_sample(trade, oos_cutoff)]
    oos_trades = [trade for trade in trades if not entered_in_sample(trade, oos_cutoff)]
    metrics = make_metrics(
        asset, timeframe, strategy, gross_curve[: oos_cutoff + 1], net_curve[: oos_cutoff + 1], in_sample_trades, with_costs,
        market_session_closes[market_session_closes <= oos_cutoff], market_sessions_per_year, discarded_signals,
    )
    metrics["Undersized"] = undersized_signals
    metrics["Over Margin"] = over_margin_signals
    metrics["Wiped Out"] = wiped_out_at
    oos = make_metrics(
        asset, timeframe, strategy, gross_curve[oos_cutoff:], net_curve[oos_cutoff:], oos_trades, with_costs,
        market_session_closes[market_session_closes > oos_cutoff] - oos_cutoff, market_sessions_per_year,
    )
    metrics.update({column: oos[source] for column, source in OOS_FINANCIAL_COLUMNS.items()})
    metrics["OOS Gross"] = oos["Gross"]
    metrics["OOS Net"] = oos["Net"]
    metrics["OOS Scores"] = oos["Scores"]
    gross_wfe = walk_forward_efficiency(gross_curve, oos_cutoff, bars_per_year)
    metrics["WFE"] = (gross_wfe, walk_forward_efficiency(net_curve, oos_cutoff, bars_per_year)) if with_costs else gross_wfe
    metrics["OOS Trades"] = len(oos_trades)
    metrics["Spanning"] = sum(1 for trade in in_sample_trades if trade["exit_i"] >= oos_cutoff)
    if with_quarters:
        metrics["OOS Quarters"] = out_of_sample_quarters(
            net_curve, trades, labels, oos_cutoff, "net_realized_r" if with_costs else "realized_r"
        )
    if walk_forward:
        pnl = "net_pnl" if with_costs else "gross_pnl"
        metrics["Walk-forward"] = tuple(
            _window_slice(net_curve, trades, pnl, market_session_closes, market_sessions_per_year, window) for window in walk_forward
        )
    return metrics, trades


def validate_calendar_filters(days: tuple[int, ...], months: tuple[int, ...]) -> None:
    if not isinstance(days, tuple) or any(type(day) is not int or day < 0 or day > 6 for day in days):
        raise ValueError("--days must contain weekday values from Monday through Sunday")
    if not isinstance(months, tuple) or any(type(month) is not int or month < 1 or month > 12 for month in months):
        raise ValueError("--months must contain month values from January through December")


def _curve_scores(equity_curve: np.ndarray, market_session_closes: np.ndarray, market_sessions_per_year: int) -> dict:
    curve = np.asarray(equity_curve, dtype="float64")
    scratch = np.empty_like(curve)
    np.maximum.accumulate(curve, out=scratch)
    np.divide(curve, scratch, out=scratch)
    scratch -= 1
    max_dd = abs(float(np.nanmin(scratch)) * 100)
    total_return = (curve[-1] / curve[0] - 1) * 100
    daily = curve[np.r_[0, market_session_closes]]
    return {
        "Return": float(total_return),
        "Max DD": max_dd,
        "Sharpe Ratio": daily_sharpe(daily, market_sessions_per_year) if curve.min() > 0 else float("nan"),
        "Return / DD": return_over_drawdown(float(total_return), max_dd),
    }


def _window_slice(
    curve: np.ndarray, trades: list[dict], pnl: str, market_session_closes: np.ndarray, market_sessions_per_year: int,
    window: WindowBars,
) -> WindowSlice:
    def scores(start: int, end: int) -> dict:
        closes = market_session_closes[(market_session_closes > start) & (market_session_closes <= end)] - start
        return _curve_scores(curve[start : end + 1], closes, market_sessions_per_year)

    def entered(start: int, end: int) -> list[dict]:
        return [trade for trade in trades if start <= trade["entry_i"] < end]

    def open_at(bar: int) -> bool:
        return any(trade["entry_i"] < bar <= trade["exit_i"] for trade in trades)

    training = entered(window.training_start, window.start)
    closed_in_training = [trade for trade in training if trade["exit_i"] < window.start]
    traded = scores(window.start, window.end)
    traded_pnl = [trade[pnl] for trade in entered(window.start, window.end)]
    return WindowSlice(
        training_scores={**scores(window.training_start, window.start), "Profit Factor": _profit_factor(closed_in_training, pnl)},
        training_trades=len(training),
        traded_return=traded["Return"],
        traded_max_dd=traded["Max DD"],
        traded_trades=len(traded_pnl),
        traded_curve=market_session_curve(curve, market_session_closes, window.start, window.end),
        traded_won=sum(value for value in traded_pnl if value > 0),
        traded_lost=-sum(value for value in traded_pnl if value < 0),
        open_at_start=open_at(window.start),
        open_at_end=open_at(window.end),
        market_sessions_per_year=market_sessions_per_year,
    )


def _profit_factor(trades: list[dict], pnl: str) -> float:
    won = sum(trade[pnl] for trade in trades if trade[pnl] > 0)
    lost = -sum(trade[pnl] for trade in trades if trade[pnl] < 0)
    return profit_factor(won, lost)


def _displayed(scores: dict) -> dict:
    return {column: round(value, 2) for column, value in scores.items()}


def make_metrics(
    asset: str,
    timeframe: str,
    strategy: str,
    gross_equity_curve: np.ndarray,
    net_equity_curve: np.ndarray,
    trades: list[dict],
    with_costs: bool,
    market_session_closes: np.ndarray,
    market_sessions_per_year: int,
    discarded_signals: int = 0,
) -> dict:
    def scores(equity_curve: np.ndarray, pnl: str) -> dict:
        return {
            **_curve_scores(equity_curve, market_session_closes, market_sessions_per_year),
            "Profit Factor": _profit_factor(trades, pnl),
        }

    gross_scores = scores(gross_equity_curve, "gross_pnl")
    gross = _displayed(gross_scores)
    if with_costs:
        net_scores = scores(net_equity_curve, "net_pnl")
        net = _displayed(net_scores)
    else:
        net_scores, net = gross_scores.copy(), gross.copy()
    return {
        "Strategy": strategy,
        "Asset": asset,
        "High TF": timeframe,
        "Discarded": discarded_signals,
        **(net if with_costs else gross),
        "Gross": gross,
        "Net": net,
        "Scores": {"Gross": gross_scores, "Net": net_scores},
    }


def add_trade_counts(metrics: dict, trades: list[dict], operation: str, with_costs: bool = False) -> dict:
    stats = trade_stats(trades)
    net_stats = trade_stats(trades, "All", "net_realized_r") if with_costs else stats

    def value(name: str):
        return (stats[name], net_stats[name]) if with_costs else stats[name]

    metrics = {
        "Trades": len(trades),
        "W": value("Wins"),
        "BE": value("BE"),
        "L": value("Losses"),
        "Win Rate": value("Win Rate"),
        "Expectancy R": value("Expectancy R"),
        "Avg Duration": stats["Avg Duration"],
        **metrics,
        "Capped": sum(1 for trade in trades if trade["capped"]),
    }
    if operation == "all":
        metrics["Long"] = sum(1 for trade in trades if trade["side"] == Side.LONG)
        metrics["Short"] = sum(1 for trade in trades if trade["side"] == Side.SHORT)
    return metrics


def result_columns(
    operation: str,
    include_session: bool = False,
    split: bool = False,
    include_params: bool = False,
    include_stop_distance: bool = False,
    with_costs: bool = False,
    include_estimated_ask: bool = False,
) -> list[str]:
    columns = ["Strategy", "Asset", "High TF", "Low TF"]
    if include_session:
        columns.append("Session")
    if include_params:
        columns.append("Params")
    columns += ["RR", "Exit Mode", *(["Stop Distance"] if include_stop_distance else []), "Trades", "Discarded", "Capped"]
    if operation == "all":
        columns += ["Long", "Short"]
    columns += ["W", "BE", "L", "Win Rate", "Expectancy R", "Avg Duration", *FINANCIAL_COLUMNS]
    if with_costs:
        columns.append(BREAK_EVEN_COLUMN)
    if include_estimated_ask:
        columns.append(ESTIMATED_ASK_COLUMN)
    return columns + list(SPLIT_COLUMNS) if split else columns
