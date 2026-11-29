from __future__ import annotations

import math
from dataclasses import dataclass, fields
from enum import StrEnum


def _require_non_negative(form: object, *names: str) -> None:
    for name in names:
        value = getattr(form, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class Points:
    points: float

    def __post_init__(self) -> None:
        _require_non_negative(self, "points")

    def at(self, price: float) -> float:
        return self.points


@dataclass(frozen=True)
class Percent:
    percent: float

    def __post_init__(self) -> None:
        _require_non_negative(self, "percent")

    def at(self, price: float) -> float:
        return price * self.percent / 100


class DataSpread(StrEnum):
    BID_ASK = "bid_ask"

    def at(self, price: float) -> float:
        return 0.0


@dataclass(frozen=True)
class CashPerUnit:
    cash_per_unit: float

    def __post_init__(self) -> None:
        _require_non_negative(self, "cash_per_unit")

    def market_commission(self, price: float, qty: float, point_value: float) -> float:
        return self.cash_per_unit * qty

    def target_commission(self, price: float, qty: float, point_value: float) -> float:
        return self.cash_per_unit * qty


@dataclass(frozen=True)
class TakerMakerPercent:
    taker_percent: float
    maker_percent: float

    def __post_init__(self) -> None:
        _require_non_negative(self, "taker_percent", "maker_percent")

    def market_commission(self, price: float, qty: float, point_value: float) -> float:
        return price * qty * point_value * self.taker_percent / 100

    def target_commission(self, price: float, qty: float, point_value: float) -> float:
        return price * qty * point_value * self.maker_percent / 100


class Financing(StrEnum):
    NONE = "none"
    FUNDING = "funding"


@dataclass(frozen=True)
class Swap:
    base_currency: str
    quote_currency: str
    annual_markup_percent: float

    def __post_init__(self) -> None:
        for name in ("base_currency", "quote_currency"):
            code = getattr(self, name)
            if not isinstance(code, str) or len(code) != 3 or not code.isalpha() or not code.isupper():
                raise ValueError(f"{name} must be a three-letter currency code")
        if self.base_currency == self.quote_currency:
            raise ValueError("base_currency and quote_currency must be different currencies")
        _require_non_negative(self, "annual_markup_percent")


@dataclass(frozen=True)
class CostsPaid:
    commission: float = 0.0
    spread: float = 0.0
    slippage: float = 0.0
    financing: float = 0.0

    @property
    def total(self) -> float:
        return self.commission + self.spread + self.slippage + self.financing

    def __add__(self, other: CostsPaid) -> CostsPaid:
        return CostsPaid(
            self.commission + other.commission,
            self.spread + other.spread,
            self.slippage + other.slippage,
            self.financing + other.financing,
        )


FORMS = {
    "spread": (Points, Percent, DataSpread.BID_ASK),
    "slippage": (Points, Percent),
    "commission": (CashPerUnit, TakerMakerPercent),
    "financing": (Financing.NONE, Swap, Financing.FUNDING),
}
SUPPORTED_FORMS = {
    "spread": (Points, Percent, DataSpread.BID_ASK),
    "slippage": (Points, Percent),
    "commission": (CashPerUnit, TakerMakerPercent),
    "financing": (Financing.NONE, Financing.FUNDING),
}


def _has_form(value: object, forms: tuple) -> bool:
    return any(isinstance(value, form) if isinstance(form, type) else value is form for form in forms)


def _form_keys(form: type) -> list[str]:
    return [field.name for field in fields(form)]


def _form_text(form: type | StrEnum) -> str:
    return "{" + ", ".join(_form_keys(form)) + "}" if isinstance(form, type) else str(form)


def _wrong_form(cost: str, value: object) -> ValueError:
    forms = ", ".join(_form_text(form) for form in FORMS[cost])
    return ValueError(f"costs {cost} must be exactly one of {forms}; got: {value}")


def _parse_form(cost: str, raw: object) -> object:
    for form in FORMS[cost]:
        if not isinstance(form, type):
            if raw == form:
                return form
        elif isinstance(raw, dict) and raw.keys() == set(_form_keys(form)):
            try:
                return form(**raw)
            except ValueError as exc:
                raise ValueError(f"costs {cost} {exc}") from exc
    raise _wrong_form(cost, raw)


@dataclass(frozen=True)
class AssetCosts:
    spread: Points | Percent | DataSpread
    slippage: Points | Percent
    commission: CashPerUnit | TakerMakerPercent
    financing: Financing | Swap

    def __post_init__(self) -> None:
        for cost, forms in FORMS.items():
            value = getattr(self, cost)
            if not _has_form(value, forms):
                raise _wrong_form(cost, value)

    @classmethod
    def from_config(cls, raw: object) -> AssetCosts:
        if not isinstance(raw, dict):
            raise ValueError("costs must be an object")
        missing = [cost for cost in FORMS if cost not in raw]
        if missing:
            raise ValueError(f"costs missing: {', '.join(missing)}")
        unknown = [cost for cost in raw if cost not in FORMS]
        if unknown:
            raise ValueError(f"costs unknown: {', '.join(unknown)}")
        return cls(**{cost: _parse_form(cost, raw[cost]) for cost in FORMS})

    def require_supported(self) -> None:
        for cost, forms in SUPPORTED_FORMS.items():
            value = getattr(self, cost)
            if not _has_form(value, forms):
                raise ValueError(f"costs {cost} {value} is not supported yet")

    @property
    def uses_bid_ask(self) -> bool:
        return self.spread is DataSpread.BID_ASK

    def spread_and_slippage_per_fill(self, price: float) -> float:
        return self.spread.at(price) / 2 + self.slippage.at(price)

    def market_costs(self, price: float, qty: float, point_value: float) -> CostsPaid:
        return CostsPaid(
            commission=self.commission.market_commission(price, qty, point_value),
            spread=self.spread.at(price) / 2 * qty * point_value,
            slippage=self.slippage.at(price) * qty * point_value,
        )

    def target_costs(self, price: float, qty: float, point_value: float) -> CostsPaid:
        return CostsPaid(commission=self.commission.target_commission(price, qty, point_value))


__all__ = ["AssetCosts", "CashPerUnit", "CostsPaid", "DataSpread", "Financing", "Percent", "Points", "Swap", "TakerMakerPercent"]
