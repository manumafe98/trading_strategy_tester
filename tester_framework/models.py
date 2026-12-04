from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import time
from enum import StrEnum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .costs import AssetCosts
from .utils import decimal_places


class Side(StrEnum):
    LONG = "long"
    SHORT = "short"


OPERATIONS = ("all", "long_only", "short_only")


class ExitReason(StrEnum):
    TARGET = "target"
    STOP = "stop"
    SESSION = "session"
    ROLL = "roll"
    END = "end"


class TargetFill(StrEnum):
    TICK_THROUGH = "tick_through"
    TOUCH = "touch"


class IntrabarRule(StrEnum):
    PATH = "path"
    STOP_FIRST = "stop_first"


QTY_STEP_TOLERANCE = 1e-9


class MarginForm(StrEnum):
    PERCENT = "percent"
    PER_UNIT = "per_unit"


@dataclass(frozen=True)
class Margin:
    form: MarginForm
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "form", MarginForm(self.form))
        value = self.value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"margin {self.form} must be finite and positive")
        if self.form == MarginForm.PERCENT and value > 100:
            raise ValueError("margin percent must not exceed 100")
        object.__setattr__(self, "value", float(value))

    @classmethod
    def from_config(cls, raw: object) -> Margin:
        if not isinstance(raw, dict) or len(raw) != 1 or not set(raw) <= set(MarginForm):
            raise ValueError(f"margin must be an object with exactly one of: {', '.join(MarginForm)}")
        [(form, value)] = raw.items()
        return cls(form, value)

    def needed(self, qty: float, fill_price: float, point_value: float) -> float:
        if self.form == MarginForm.PERCENT:
            return qty * fill_price * point_value * self.value / 100
        return qty * self.value


@dataclass(frozen=True)
class AssetConfig:
    point_value: float
    tick_size: float
    qty_step: float
    min_qty: float
    min_risk_ticks: int
    costs: AssetCosts
    session_timezone: str
    session_start: str
    bars_per_year: dict[str, int]
    pip_size: float | None = None
    margin: Margin | None = None

    def __post_init__(self) -> None:
        if self.pip_size is None:
            object.__setattr__(self, "pip_size", self.tick_size)
        for name in ("point_value", "tick_size", "qty_step", "min_qty", "pip_size"):
            raw = getattr(self, name)
            value = float(raw)
            if isinstance(raw, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.costs, AssetCosts):
            raise ValueError("costs must be an AssetCosts")
        if isinstance(self.min_risk_ticks, bool) or not isinstance(self.min_risk_ticks, int) or self.min_risk_ticks < 1:
            raise ValueError("min_risk_ticks must be a positive integer")
        if not self.bars_per_year or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in self.bars_per_year.values()
        ):
            raise ValueError("bars_per_year values must be positive integers")
        try:
            ZoneInfo(self.session_timezone)
        except ZoneInfoNotFoundError:
            raise ValueError(f"Unknown session timezone: {self.session_timezone}") from None
        try:
            time.fromisoformat(self.session_start)
        except ValueError:
            raise ValueError(f"Invalid session_start: {self.session_start}") from None

    def rounded_qty(self, qty: float) -> float:
        return round(math.floor(qty / self.qty_step + QTY_STEP_TOLERANCE) * self.qty_step, decimal_places(self.qty_step))

    def margin_capped_qty(self, qty: float, equity: float, fill_price: float) -> float:
        if self.margin is None or self.margin.needed(qty, fill_price, self.point_value) <= equity:
            return qty
        return self.rounded_qty(equity / self.margin.needed(1.0, fill_price, self.point_value))


class SizingMode(StrEnum):
    RISK = "risk"
    LEVERAGE = "leverage"
    QUANTITY = "quantity"


DEFAULT_SIZING_VALUE = 1.0
SIZING_UNITS = {SizingMode.RISK: "%", SizingMode.LEVERAGE: "x", SizingMode.QUANTITY: ""}
SIZING_DEFAULTS = {SizingMode.RISK: DEFAULT_SIZING_VALUE, SizingMode.LEVERAGE: DEFAULT_SIZING_VALUE}


@dataclass(frozen=True)
class Sizing:
    mode: SizingMode
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", SizingMode(self.mode))
        if isinstance(self.value, bool) or not math.isfinite(self.value) or self.value <= 0:
            raise ValueError(f"--{self.mode} must be finite and positive")

    def __str__(self) -> str:
        return f"{self.mode.title()} {self.amount()}"

    def amount(self) -> str:
        return f"{self.value:.12g}{SIZING_UNITS[self.mode]}"

    def qty(self, equity: float, fill_price: float, risk_points: float, asset_cfg: AssetConfig) -> float:
        if self.mode == SizingMode.QUANTITY:
            return self.value
        if self.mode == SizingMode.LEVERAGE:
            return asset_cfg.rounded_qty(equity * self.value / (fill_price * asset_cfg.point_value))
        return asset_cfg.rounded_qty((equity * self.value / 100) / (risk_points * asset_cfg.point_value))

    def validate(self, asset: str, asset_cfg: AssetConfig) -> None:
        if self.mode != SizingMode.QUANTITY:
            return
        if self.value < asset_cfg.min_qty:
            raise ValueError(f"--quantity {self.value:.12g} for {asset} is below its min_qty {asset_cfg.min_qty:.12g}")
        steps = self.value / asset_cfg.qty_step
        if abs(steps - round(steps)) > QTY_STEP_TOLERANCE * steps:
            raise ValueError(f"--quantity {self.value:.12g} for {asset} is not a multiple of its qty_step {asset_cfg.qty_step:.12g}")

    def hook_params(self) -> dict[str, object]:
        return {
            "sizing_mode": self.mode.value,
            "sizing_value": self.value,
            "risk_pct": self.value if self.mode == SizingMode.RISK else None,
        }


STOP_DISTANCE_UNITS = ("%", "pips")
STOP_DISTANCE_TOLERANCE = 1e-8


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def distance_in_price(distance: float, unit: str, base_price: float, pip_size: float) -> float:
    return base_price * distance / 100 if unit == "%" else distance * pip_size


@dataclass(frozen=True)
class StopDistanceLimits:
    minimum: float
    maximum: float | None
    unit: str

    def __post_init__(self) -> None:
        if self.unit not in STOP_DISTANCE_UNITS:
            raise ValueError(f"--stop_distance unit must be % or pips; got: {self.unit}")
        bounds = (self.minimum,) if self.maximum is None else (self.minimum, self.maximum)
        if any(isinstance(bound, bool) or not math.isfinite(bound) or bound < 0 for bound in bounds):
            raise ValueError(f"--stop_distance bounds must be finite and non-negative; got: {self}")
        if self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"--stop_distance minimum must not exceed the maximum; got: {self}")

    @classmethod
    def parse(cls, text: str) -> StopDistanceLimits:
        body = text.strip().lower()
        open_ended = body.endswith("+")
        body = body.removesuffix("+")
        unit = next((unit for unit in STOP_DISTANCE_UNITS if body.endswith(unit)), None)
        if unit is None:
            raise ValueError(f"--stop_distance range needs a unit, % or pips; got: {text}")
        body = body.removesuffix(unit)
        separator_at = -1 if open_ended else body.find("-", 1)
        separator = "" if separator_at < 0 else "-"
        minimum, maximum = (body, "") if separator_at < 0 else (body[:separator_at], body[separator_at + 1 :])
        bounds = (_number(minimum), math.inf if open_ended else _number(maximum))
        if (not open_ended and not separator) or None in bounds:
            raise ValueError(f"--stop_distance must be a range like 0.1-0.5%, 5-20pips or 0.2%+; got: {text}")
        return cls(bounds[0], None if open_ended else bounds[1], unit)

    def __str__(self) -> str:
        if self.maximum is None:
            return f"{self.minimum:g}{self.unit}+"
        return f"{self.minimum:g}-{self.maximum:g}{self.unit}"

    def within(self, risk_points: float, fill_price: float, pip_size: float) -> bool:
        shortest = distance_in_price(self.minimum - STOP_DISTANCE_TOLERANCE, self.unit, fill_price, pip_size)
        if risk_points < shortest:
            return False
        return self.maximum is None or risk_points <= distance_in_price(
            self.maximum + STOP_DISTANCE_TOLERANCE, self.unit, fill_price, pip_size
        )


__all__ = [
    "DEFAULT_SIZING_VALUE", "OPERATIONS", "SIZING_DEFAULTS", "SIZING_UNITS", "AssetConfig", "ExitReason", "IntrabarRule", "Margin", "MarginForm", "Side", "Sizing", "SizingMode",
    "StopDistanceLimits", "TargetFill",
    "distance_in_price",
]
