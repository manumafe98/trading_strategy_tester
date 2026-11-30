from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .costs import Swap
from .models import Side


LONGEST_FUNDING_STEP = pd.Timedelta(hours=8)
NEW_YORK = "America/New_York"
SWAP_TIME = pd.Timedelta(hours=17)
WEDNESDAY = 2


@dataclass(frozen=True, eq=False)
class FinancingSchedule:
    times: pd.DatetimeIndex
    long_rates: Sequence[float] | np.ndarray
    short_rates: Sequence[float] | np.ndarray

    def __post_init__(self) -> None:
        for name in ("long_rates", "short_rates"):
            rates = np.asarray(getattr(self, name), dtype=float)
            if rates.shape != (len(self.times),):
                raise ValueError(f"Financing schedule needs one value in {name} for each time")
            if not np.isfinite(rates).all():
                raise ValueError("Financing schedule rates must be finite")
            object.__setattr__(self, name, rates)
        if not (self.times.is_monotonic_increasing and self.times.is_unique):
            raise ValueError("Financing schedule times must increase")

    def between(self, start: pd.Timestamp, end: pd.Timestamp) -> FinancingSchedule:
        inside = slice(*self.times.searchsorted(pd.DatetimeIndex([start, end])))
        return FinancingSchedule(self.times[inside], self.long_rates[inside], self.short_rates[inside])


NO_FINANCING = FinancingSchedule(pd.DatetimeIndex([], dtype="datetime64[ns]"), (), ())


@dataclass
class OpenTradeFinancing:
    charges: list[float]
    start_bars: list[int]
    close_bars: list[int]
    next_event: int
    per_unit: float = 0.0

    def accrue_to_bar_start(self, bar: int) -> None:
        self._accrue(self.start_bars, bar)

    def accrue_to_bar_close(self, bar: int) -> None:
        self._accrue(self.close_bars, bar)

    def _accrue(self, event_bars: list[int], bar: int) -> None:
        while self.next_event < len(event_bars) and event_bars[self.next_event] <= bar:
            self.per_unit += self.charges[self.next_event]
            self.next_event += 1


@dataclass(frozen=True)
class BarFinancing:
    times: pd.DatetimeIndex
    charges: dict[Side, list[float]]
    start_bars: list[int]
    close_bars: list[int]

    @classmethod
    def from_schedule(
        cls,
        schedule: FinancingSchedule,
        bar_starts: pd.DatetimeIndex,
        opens: np.ndarray,
        closes: np.ndarray,
        closes_of: Callable[[pd.DatetimeIndex], pd.DatetimeIndex],
    ) -> BarFinancing:
        schedule = schedule.between(bar_starts[0], closes_of(bar_starts[-1:])[0])
        latest_bar = bar_starts.searchsorted(schedule.times, side="right") - 1
        contained = np.asarray(schedule.times < closes_of(bar_starts[latest_bar]))
        prices = np.where(contained, opens[latest_bar], closes[latest_bar])
        return cls(
            times=schedule.times,
            charges={
                Side.LONG: (schedule.long_rates * prices).tolist(),
                Side.SHORT: (schedule.short_rates * prices).tolist(),
            },
            start_bars=bar_starts.searchsorted(schedule.times).tolist(),
            close_bars=(latest_bar + ~contained).tolist(),
        )

    def for_trade(self, side: Side, filled_at: pd.Timestamp) -> OpenTradeFinancing:
        next_event = self.times.searchsorted(filled_at, side="right")
        return OpenTradeFinancing(self.charges[side], self.start_bars, self.close_bars, next_event)


def _missing_funding_dates(times: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    last_before = times[times <= start][-1:]
    first_after = times[times >= end][:1]
    inside = times[(times > start) & (times < end)]
    edges = [
        *(last_before if len(last_before) else [start]),
        *inside,
        *(first_after if len(first_after) else [end]),
    ]
    dates: dict[str, None] = {}
    for record, following in zip(edges, edges[1:]):
        missing_from, missing_to = max(record + LONGEST_FUNDING_STEP, start), min(following, end)
        if missing_from < missing_to:
            days = pd.date_range(missing_from.normalize(), missing_to - pd.Timedelta(1, "ns"), freq="D")
            dates.update(dict.fromkeys(days.strftime("%Y-%m-%d")))
    return list(dates)


def funding_schedule(rates: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> FinancingSchedule:
    schedule = FinancingSchedule(pd.DatetimeIndex(rates.index), rates.to_numpy(), -rates.to_numpy())
    missing = _missing_funding_dates(schedule.times, start, end)
    if missing:
        raise ValueError(f"missing funding rates on {', '.join(missing)}")
    return schedule.between(start, end)


def _new_york_date(time: pd.Timestamp) -> pd.Timestamp:
    return time.tz_localize("UTC").tz_convert(NEW_YORK).tz_localize(None).normalize()


def _swap_dates_and_times(start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    dates = pd.bdate_range(_new_york_date(start), _new_york_date(end))
    times = (dates + SWAP_TIME).tz_localize(NEW_YORK).tz_convert("UTC").tz_localize(None)
    inside = (times >= start) & (times < end)
    return dates[inside], times[inside]


def _latest_policy_rates(rates: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    if not (rates.index.is_monotonic_increasing and rates.index.is_unique):
        raise ValueError("policy rate dates must increase")
    latest = rates.reindex(dates, method="ffill")
    missing = latest.isna().any(axis=1) | (dates > rates.index.max())
    if missing.any():
        raise ValueError(f"missing policy rates on {', '.join(dates[missing].strftime('%Y-%m-%d'))}")
    return latest


def swap_schedule(swap: Swap, rates: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> FinancingSchedule:
    dates, times = _swap_dates_and_times(start, end)
    latest = _latest_policy_rates(rates[[swap.base_currency, swap.quote_currency]], dates)
    base, quote = latest[swap.base_currency].to_numpy(), latest[swap.quote_currency].to_numpy()
    days = np.where(dates.weekday == WEDNESDAY, 3, 1)
    per_yearly_percent = days / 365 / 100
    return FinancingSchedule(
        times,
        (quote - base + swap.annual_markup_percent) * per_yearly_percent,
        (base - quote + swap.annual_markup_percent) * per_yearly_percent,
    )


__all__ = ["NO_FINANCING", "BarFinancing", "FinancingSchedule", "OpenTradeFinancing", "funding_schedule", "swap_schedule"]
