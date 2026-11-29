from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import Side


LONGEST_FUNDING_STEP = pd.Timedelta(hours=8)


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


__all__ = ["NO_FINANCING", "BarFinancing", "FinancingSchedule", "OpenTradeFinancing", "funding_schedule"]
