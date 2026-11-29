from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import zipfile
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

MINUTE_MS = 60_000
PRICES = ["open", "high", "low", "close"]
KLINE_DTYPES = {"open_time": "int64", **dict.fromkeys([*PRICES, "volume"], "float64")}
KLINE_FILE_WIDTH = 12
PRICE_ZIP_PREFIX = "BTCUSDT-1m"
FUNDING_DTYPES = {"calc_time": "int64", "funding_interval_hours": "int64", "last_funding_rate": "float64"}
FUNDING_FILE_WIDTH = 3
FUNDING_ZIP_PREFIX = "BTCUSDT-fundingRate"
LONGEST_EXPECTED_FUNDING_STEP_MS = 8 * 60 * MINUTE_MS
BIS_FILE = "bis_policy_rates.csv"
ECB_FILE = "ecb_deposit_rate.csv"
BIS_DAILY_PERCENT_PER_YEAR = {"FREQ": "D", "UNIT_MEASURE": "368", "UNIT_MULT": "0"}
RATE_SERIES = {
    "USD": (BIS_FILE, {**BIS_DAILY_PERCENT_PER_YEAR, "REF_AREA": "US"}),
    "EUR": (ECB_FILE, {"KEY": "FM.D.U2.EUR.4F.KR.DFR.LEV"}),
    "GBP": (BIS_FILE, {**BIS_DAILY_PERCENT_PER_YEAR, "REF_AREA": "GB"}),
}
MAX_RATE_GAP_DAYS = 10
FX_PAIRS = ["EURUSD", "GBPUSD"]
OLD_FX_COLUMNS = ["timestamp", *PRICES, "volume"]
OLD_FX_DTYPES = {"timestamp": "str", **dict.fromkeys([*PRICES, "volume"], "float64")}
OLD_FX_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
TICK_COLUMNS = ["file_time", "bid", "ask", "unused"]
TICK_DTYPES = {0: "str", 1: "float64", 2: "float64"}
ZIP_ERRORS = (ValueError, OSError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error)
TICK_TIME_FORMAT = "%Y%m%d %H%M%S%f"
TICK_TIME_PATTERN = r"\d{8} (?:[01]\d|2[0-3])[0-5]\d[0-5]\d{4}"
HOUR_MS = 60 * MINUTE_MS
CANDIDATE_HOURS = range(-14, 13)
MIN_MATCHING_PER_THOUSAND = 999
FX_WEEK_MINUTE = 17 * 60
DAILY_BREAK_START_MINUTE = 16 * 60 + 45
DAILY_BREAK_END_MINUTE = 18 * 60 + 15
MAX_FX_GAP_MINUTES = 60
LISTED_MINUTES_WITHOUT_HISTDATA = 30
POINTS_PER_PRICE = 100_000
POINTS_PER_PIP = 10
MIN_SPREAD_POINTS = 1
SLOT_MINUTES = 15
SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES
MIN_SLOT_MINUTES = 30
HELD_OUT_ONE_HOUR_IN = 10
HELD_OUT_SEED = 109
ASK_SOURCES = ["histdata", "typical"]
ASK_COLUMNS = {price: f"ask_{price}" for price in PRICES}


@dataclass
class Report:
    lines: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def add(self, line: str) -> None:
        self.lines.append(line)

    def fail(self, problem: str) -> None:
        self.problems.append(problem)

    def fail_rows(self, times: np.ndarray, problem: str) -> None:
        if len(times):
            self.fail(f"{len(times)} {problem}, first {iso_utc(times)[0]}")

    def print(self) -> None:
        for line in self.lines:
            print(line)
        for problem in self.problems:
            print(f"FAILED: {problem}")


class Output(NamedTuple):
    relative_path: Path
    rows: pd.DataFrame


class MonthlyFile(NamedTuple):
    name: str
    month: str
    content: bytes


class TickZip(NamedTuple):
    path: Path
    month: str
    csv_name: str


class OldBid(NamedTuple):
    name: str
    first_row: int
    last_row: int
    bars: pd.DataFrame

    def in_range(self, times: np.ndarray) -> np.ndarray:
        return (times >= self.first_row) & (times <= self.last_row)


class FxMonth(NamedTuple):
    name: str
    ask: pd.DataFrame
    hours_by_day: pd.Series
    unaligned_ticks: pd.Series
    ticks_outside_old: int
    old_minutes: int


class Slots(NamedTuple):
    by_month: np.ndarray
    of_day: np.ndarray


Step = Callable[[argparse.Namespace, Report], Output | None]


def run_step(step: Step, args: argparse.Namespace) -> int:
    report = Report()
    try:
        output = step(args, report)
        if output is not None and not report.problems:
            write_staged(output, args.staging, report)
    finally:
        report.print()
    return 1 if report.problems else 0


def write_staged(output: Output, staging: Path, report: Report) -> None:
    path = staging / output.relative_path
    unfinished = path.with_name(f"{path.name}.partial")
    existing = [candidate for candidate in (path, unfinished) if candidate.exists()]
    if existing:
        report.fail(f"{existing[0]} already exists")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with unfinished.open("x", encoding="utf-8", newline="") as file:
        output.rows.to_csv(file, index=False, lineterminator="\n")
    unfinished.rename(path)
    report.add(f"Wrote {path}")


def iso_utc(milliseconds: np.ndarray) -> np.ndarray:
    return np.datetime_as_string(milliseconds.astype("datetime64[ms]"), timezone="UTC")


def verified_monthly_files(raw: Path, prefix: str, report: Report) -> list[MonthlyFile]:
    paths = sorted(raw.glob(f"{prefix}-*.zip"))
    if not paths:
        report.fail(f"No {prefix}-YYYY-MM.zip files in {raw}")
    for checksum in sorted(raw.glob(f"{prefix}-*.zip.CHECKSUM")):
        if not checksum.with_suffix("").exists():
            report.fail(f"{checksum.name} has no zip")
    files = []
    for path in paths:
        named = re.fullmatch(rf"{re.escape(prefix)}-(\d{{4}}-(?:0[1-9]|1[0-2]))\.zip", path.name)
        if named is None:
            report.fail(f"{path.name} is not named {prefix}-YYYY-MM.zip")
            continue
        checksum = path.with_name(f"{path.name}.CHECKSUM")
        if not checksum.exists():
            report.fail(f"{path.name} has no checksum file")
            continue
        content = path.read_bytes()
        if checksum.read_text(encoding="utf-8").split()[:1] != [hashlib.sha256(content).hexdigest()]:
            report.fail(f"{path.name} does not match its checksum")
            continue
        files.append(MonthlyFile(path.name, named.group(1), content))
    report.add(f"Verified files: {len(files)}")
    return files


def read_zipped_csv(content: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        members = archive.namelist()
        if len(members) != 1:
            raise ValueError(f"expected 1 file inside, found {len(members)}")
        return archive.read(members[0])


def read_monthly_rows(content: bytes, dtypes: dict[str, str], file_width: int) -> pd.DataFrame:
    columns = list(dtypes)
    text = read_zipped_csv(content)
    has_header = not text[:1].isdigit()
    if has_header:
        header = text.split(b"\n", 1)[0].decode("utf-8").strip().split(",")
        if header[: len(columns)] != columns:
            raise ValueError(f"unexpected header {','.join(header)}")
    rows = pd.read_csv(
        io.BytesIO(text),
        header=None,
        skiprows=int(has_header),
        dtype=dict(enumerate(dtypes.values())),
        float_precision="round_trip",
    )
    if rows.shape[1] != file_width:
        raise ValueError(f"expected {file_width} columns, found {rows.shape[1]}")
    return rows.iloc[:, : len(columns)].set_axis(columns, axis=1)


def month_bounds_ms(first_month: str, last_month: str) -> tuple[int, int]:
    start = np.datetime64(first_month, "M")
    end = np.datetime64(last_month, "M") + 1
    return int(start.astype("datetime64[ms]").astype("int64")), int(end.astype("datetime64[ms]").astype("int64"))


def rows_in_month(
    file: MonthlyFile, dtypes: dict[str, str], file_width: int, report: Report
) -> pd.DataFrame | None:
    time_column = next(iter(dtypes))
    try:
        rows = read_monthly_rows(file.content, dtypes, file_width)
    except (ValueError, zipfile.BadZipFile) as exc:
        report.fail(f"{file.name} cannot be read: {exc}")
        return None
    start, end = month_bounds_ms(file.month, file.month)
    inside = rows[time_column].between(start, end, inclusive="left")
    outside = rows.loc[~inside, time_column]
    if len(outside):
        report.fail(
            f"{file.name} has {len(outside)} {time_column} values outside {file.month} in milliseconds, "
            f"first {outside.iloc[0]}"
        )
    return rows[inside]


def merged_months(
    files: list[MonthlyFile], dtypes: dict[str, str], file_width: int, report: Report
) -> pd.DataFrame | None:
    months = [rows for file in files if (rows := rows_in_month(file, dtypes, file_width, report)) is not None]
    return pd.concat(months, ignore_index=True) if months else None


def valid_ohlc(rows: pd.DataFrame) -> pd.Series:
    open_, high, low, close = (rows[price] for price in PRICES)
    finite = np.isfinite(rows[PRICES]).all(axis=1)
    ordered = (low <= open_) & (low <= close) & (high >= open_) & (high >= close)
    return finite & ordered & (low > 0)


def validate_minute_rows(times: np.ndarray, report: Report) -> None:
    report.fail_rows(times[times % MINUTE_MS != 0], "rows off a whole minute")
    report.fail_rows(times[pd.Series(times).duplicated().to_numpy()], "duplicate minutes")
    report.fail_rows(times[1:][np.diff(times) < 0], "unsorted rows")


def validate_values(rows: pd.DataFrame, times: np.ndarray, report: Report) -> None:
    report.fail_rows(times[~valid_ohlc(rows)], "invalid OHLC rows")
    valid_volume = np.isfinite(rows["volume"]) & (rows["volume"] >= 0)
    report.fail_rows(times[~valid_volume], "invalid volume rows")


def consecutive_runs(values: np.ndarray, step: int) -> list[np.ndarray]:
    if not len(values):
        return []
    return np.split(values, np.flatnonzero(np.diff(values).astype("int64") != step) + 1)


def describe_runs(dates: np.ndarray) -> str:
    runs = consecutive_runs(dates, 1)
    return ", ".join(str(run[0]) if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs)


def check_missing_minutes(
    times: np.ndarray, start: int, end: int, accepted: Iterable[date], report: Report
) -> None:
    missing = np.setdiff1d(np.arange(start, end, MINUTE_MS), times)
    gaps = consecutive_runs(missing, MINUTE_MS)
    accepted_days = np.array(sorted(accepted), dtype="datetime64[D]")
    report.add(f"Gaps: {len(gaps)}")
    for gap in gaps:
        first, last = iso_utc(gap[[0, -1]])
        status = "accepted" if np.isin(calendar_days(gap), accepted_days).all() else "not accepted"
        report.add(f"  {first} to {last}, {len(gap)} minutes ({status})")
    unaccepted = np.setdiff1d(calendar_days(missing), accepted_days)
    if len(unaccepted):
        report.fail(f"Missing minutes on {describe_runs(unaccepted)}")


def calendar_days(milliseconds: np.ndarray) -> np.ndarray:
    return milliseconds.astype("datetime64[ms]").astype("datetime64[D]")


def accepted_dates_line(accepted: Iterable[date]) -> str:
    return f"Accepted dates: {', '.join(map(str, sorted(accepted))) or 'none'}"


def prepare_btcusdt_prices(args: argparse.Namespace, report: Report) -> Output | None:
    files = verified_monthly_files(args.raw, PRICE_ZIP_PREFIX, report)
    rows = merged_months(files, KLINE_DTYPES, KLINE_FILE_WIDTH, report)
    if rows is None:
        return None
    times = rows["open_time"].to_numpy()
    report.add(f"Rows: {len(rows)}")
    if rows.empty:
        return None
    first, last = iso_utc(np.array([times.min(), times.max()]))
    report.add(f"Range: {first} to {last}")
    report.add(f"Zero-volume rows: {(rows['volume'] == 0).sum()}")
    report.add(accepted_dates_line(args.accept_dates))
    validate_minute_rows(times, report)
    validate_values(rows, times, report)
    start, end = month_bounds_ms(files[0].month, files[-1].month)
    check_missing_minutes(times, start, end, args.accept_dates, report)
    prices = rows.drop(columns="open_time")
    prices.insert(0, "timestamp", iso_utc(times))
    return Output(Path("crypto", "BTCUSDT", f"BTCUSDT-{first[:10]}-{last[:10]}-OHLC-1M.csv"), prices)


def list_long_funding_steps(times: np.ndarray, report: Report) -> None:
    steps = np.diff(times)
    long_steps = np.flatnonzero(steps > LONGEST_EXPECTED_FUNDING_STEP_MS)
    report.add(f"Steps longer than 8 hours: {len(long_steps)}")
    for step in long_steps:
        start, end = iso_utc(times[[step, step + 1]])
        report.add(f"  {start} to {end}, {steps[step] // MINUTE_MS} minutes")


def prepare_btcusdt_funding(args: argparse.Namespace, report: Report) -> Output | None:
    files = verified_monthly_files(args.raw, FUNDING_ZIP_PREFIX, report)
    records = merged_months(files, FUNDING_DTYPES, FUNDING_FILE_WIDTH, report)
    if records is None:
        return None
    recorded = records["calc_time"].to_numpy()
    times = recorded - recorded % MINUTE_MS
    rates = records["last_funding_rate"]
    report.add(f"Rows: {len(records)}")
    if records.empty:
        return None
    first, last = iso_utc(np.array([times.min(), times.max()]))
    report.add(f"Range: {first} to {last}")
    report.add(f"Times rounded down to the minute: {(times != recorded).sum()}")
    validate_minute_rows(times, report)
    report.fail_rows(times[~np.isfinite(rates)], "invalid rates")
    list_long_funding_steps(times, report)
    funding = pd.DataFrame({"timestamp": iso_utc(times), "rate": rates})
    return Output(Path("crypto", "BTCUSDT", "funding", f"BTCUSDT-{first[:10]}-{last[:10]}-FUNDING.csv"), funding)


def read_rates(raw: Path, currency: str, report: Report) -> pd.Series | None:
    name, identity = RATE_SERIES[currency]
    try:
        rows = pd.read_csv(raw / name, dtype=str, usecols=[*identity, "TIME_PERIOD", "OBS_VALUE"])
    except (OSError, ValueError) as exc:
        report.fail(f"{name} cannot be read: {exc}")
        return None
    rows = rows[(rows[list(identity)] == pd.Series(identity)).all(axis=1)].dropna(subset="OBS_VALUE")
    if rows.empty:
        report.fail(f"{currency} has no rates in {name}")
        return None
    dates = pd.to_datetime(rows["TIME_PERIOD"], format="%Y-%m-%d", errors="coerce")
    rates = pd.to_numeric(rows["OBS_VALUE"], errors="coerce").astype("float64")
    invalid_rows = {
        "invalid dates": dates.isna(),
        "invalid rates": ~np.isfinite(rates),
        "duplicate dates": dates.notna() & dates.duplicated(),
    }
    for problem, invalid in invalid_rows.items():
        if invalid.any():
            report.fail(f"{currency} has {invalid.sum()} {problem}, first {rows.loc[invalid, 'TIME_PERIOD'].iloc[0]}")
    if any(invalid.any() for invalid in invalid_rows.values()):
        return None
    return rates.set_axis(pd.DatetimeIndex(dates)).sort_index()


def check_rate_coverage(currency: str, rates: pd.Series, days: pd.DatetimeIndex, report: Report) -> None:
    start, end = days[0], days[-1]
    observed = rates.index
    if observed[0] > start:
        report.fail(f"{currency} has no rate on or before {start.date()}")
    until = observed[1:].append(pd.DatetimeIndex([max(observed[-1], end)]))
    gaps = [(first, last) for first, last in zip(observed, until) if first < end and last > start]
    longest = max(((last - first).days for first, last in gaps), default=0)
    report.add(
        f"{currency}: {len(rates)} rates, {observed[0].date()} to {observed[-1].date()}, longest gap {longest} days"
    )
    for first, last in gaps:
        if (last - first).days > MAX_RATE_GAP_DAYS:
            report.fail(
                f"{currency} has no new rate for {(last - first).days} days "
                f"between {first.date()} and {last.date()}"
            )


def prepare_policy_rates(args: argparse.Namespace, report: Report) -> Output | None:
    days = pd.date_range(args.start, args.end)
    if days.empty:
        report.fail(f"{args.end} is before {args.start}")
        return None
    filled = {}
    for currency in RATE_SERIES:
        rates = read_rates(args.raw, currency, report)
        if rates is not None:
            check_rate_coverage(currency, rates, days, report)
            filled[currency] = rates.reindex(days, method="ffill")
    report.add(f"Rows: {len(days)}")
    rows = pd.DataFrame(filled, index=days).rename_axis("date").reset_index()
    return Output(Path("forex", "rates", f"policy-rates-{args.start}-{args.end}.csv"), rows)


def read_old_bid(path: Path, report: Report) -> OldBid | None:
    try:
        rows = pd.read_csv(path, dtype=OLD_FX_DTYPES, float_precision="round_trip")
        if list(rows.columns) != OLD_FX_COLUMNS:
            raise ValueError(f"unexpected header {','.join(map(str, rows.columns))}")
        if rows.empty:
            raise ValueError("no rows")
        if rows["timestamp"].isna().any():
            raise ValueError("a row has no timestamp")
        times = pd.to_datetime(rows["timestamp"], format=OLD_FX_TIME_FORMAT, utc=True)
    except (ValueError, OSError) as exc:
        report.fail(f"{path.name} cannot be read: {exc}")
        return None
    row_times = times.dt.as_unit("ms").astype("int64")
    traded = rows["volume"] > 0
    valid_volume = np.isfinite(rows["volume"]) & (rows["volume"] >= 0)
    report.fail_rows(row_times[~valid_volume].to_numpy(), f"{path.name} invalid volume rows")
    bars = rows.loc[traded, [*PRICES, "volume"]].set_axis(row_times[traded])
    times = bars.index.to_numpy()
    minute_problems = {
        "rows off a whole minute": times[times % MINUTE_MS != 0],
        "duplicate minutes": times[bars.index.duplicated()],
        "unsorted rows": times[1:][np.diff(times) < 0],
    }
    for problem, bad_times in minute_problems.items():
        report.fail_rows(bad_times, f"{path.name} {problem}")
    if any(map(len, minute_problems.values())):
        return None
    return OldBid(path.name, row_times.min(), row_times.max(), bars)


def monthly_tick_zips(raw: Path, pair: str, report: Report) -> list[TickZip]:
    prefix = f"HISTDATA_COM_ASCII_{pair}_T"
    zips = []
    for path in sorted(raw.glob(f"{prefix}*.zip")):
        named = re.fullmatch(rf"{prefix}(\d{{4}})(0[1-9]|1[0-2])\.zip", path.name)
        if named is None:
            report.fail(f"{path.name} is not named {prefix}YYYYMM.zip")
            continue
        year, month = named.groups()
        zips.append(TickZip(path, f"{year}-{month}", f"DAT_ASCII_{pair}_T_{year}{month}.csv"))
    if not zips:
        report.fail(f"No {prefix}YYYYMM.zip files in {raw}")
        return zips
    months = np.array([file.month for file in zips], dtype="datetime64[M]")
    missing = np.setdiff1d(np.arange(months[0], months[-1]), months)
    if len(missing):
        report.fail(f"No {pair} zip for {describe_runs(missing)}")
    report.add(f"Files: {len(zips)}, {months[0]} to {months[-1]}")
    return zips


def read_ticks(file: TickZip) -> pd.DataFrame:
    with zipfile.ZipFile(file.path) as archive:
        members = archive.namelist()
        status_name = file.csv_name.replace(".csv", ".txt")
        if sorted(members) not in ([file.csv_name], [file.csv_name, status_name]):
            raise ValueError(f"unexpected files inside: {', '.join(members) or 'none'}")
        with archive.open(file.csv_name) as member:
            ticks = pd.read_csv(member, header=None, dtype=TICK_DTYPES)
    if ticks.shape[1] != len(TICK_COLUMNS):
        raise ValueError(f"expected {len(TICK_COLUMNS)} columns, found {ticks.shape[1]}")
    ticks = ticks.set_axis(TICK_COLUMNS, axis=1)
    if ticks.isna().any(axis=None):
        raise ValueError("a row has a missing value")
    if not ticks["file_time"].str.fullmatch(TICK_TIME_PATTERN).all():
        raise ValueError("a time is not YYYYMMDD HHMMSSmmm")
    times = pd.to_datetime(ticks["file_time"], format=TICK_TIME_FORMAT)
    return ticks.assign(file_time=times.dt.as_unit("ms").astype("int64"))


def ticks_in_month(file: TickZip, report: Report) -> pd.DataFrame | None:
    try:
        ticks = read_ticks(file)
    except ZIP_ERRORS as exc:
        report.fail(f"{file.path.name} cannot be read: {exc}")
        return None
    start, end = month_bounds_ms(file.month, file.month)
    outside = (~ticks["file_time"].between(start, end, inclusive="left")).sum()
    if outside:
        report.fail(f"{file.path.name} has {outside} ticks outside {file.month}")
        return None
    return ticks


def minute_bars(ticks: pd.DataFrame, label: str, report: Report) -> pd.DataFrame:
    unique = ticks.sort_values("file_time", kind="stable").drop_duplicates()
    minutes = unique.groupby(unique["file_time"] // MINUTE_MS * MINUTE_MS)
    bid, ask = (minutes[side].agg(["first", "max", "min", "last"]).set_axis(PRICES, axis=1) for side in ("bid", "ask"))
    report.add(
        f"{label}: {len(ticks)} ticks, {(np.diff(ticks['file_time']) < 0).sum()} out of order, "
        f"{len(ticks) - len(unique)} duplicates dropped, {len(bid)} minutes"
    )
    return pd.concat([bid, minutes.size().rename("ticks"), ask.rename(columns=ASK_COLUMNS)], axis=1)


def matching_minutes(bars: pd.DataFrame, times: np.ndarray, old: OldBid) -> np.ndarray:
    return (bars[PRICES].to_numpy() == old.bars[PRICES].reindex(times).to_numpy()).all(axis=1)


def hours_by_file_day(bars: pd.DataFrame, old: OldBid) -> pd.Series:
    file_times = bars.index.to_numpy()
    days = calendar_days(file_times)
    matching, in_range = {}, {}
    for hours in CANDIDATE_HOURS:
        times = file_times + hours * HOUR_MS
        matching[hours] = matching_minutes(bars, times, old)
        in_range[hours] = old.in_range(times)
    candidates = pd.DataFrame(matching).groupby(days).sum() * 2 > pd.DataFrame(in_range).groupby(days).sum()
    return candidates[candidates.sum(axis=1) == 1].idxmax(axis=1)


def index_days(rows: pd.DataFrame | pd.Series) -> np.ndarray:
    return rows.index.to_numpy().astype("datetime64[D]")


def align_to_utc(bars: pd.DataFrame, hours_by_day: pd.Series) -> pd.DataFrame:
    hours = hours_by_day.reindex(calendar_days(bars.index.to_numpy())).to_numpy()
    return bars.set_axis(bars.index + hours * HOUR_MS)


def old_minutes_in_month(old: OldBid, month: str, hours_by_day: pd.Series) -> np.ndarray:
    if hours_by_day.empty:
        return np.array([], dtype="int64")
    start, end = month_bounds_ms(month, month)
    first_hours, last_hours = hours_by_day.iloc[[0, -1]]
    times = old.bars.index.to_numpy()
    return times[(times >= start + first_hours * HOUR_MS) & (times < end + last_hours * HOUR_MS)]


def compare_with_old_bid(
    bars: pd.DataFrame, old: OldBid, old_times: np.ndarray, month: str, report: Report
) -> None:
    times = bars.index.to_numpy()
    shared = np.isin(times, old.bars.index).sum()
    matching = matching_minutes(bars, times, old).sum()
    report.add(
        f"  {shared} shared with {old.name}, {matching} matching, {len(times) - shared} only in the ticks, "
        f"{len(np.setdiff1d(old_times, times))} only in {old.name}"
    )
    if matching * 1000 < shared * MIN_MATCHING_PER_THOUSAND:
        report.fail(
            f"{month}: {matching} of {shared} shared minutes match {old.name}, "
            f"fewer than {MIN_MATCHING_PER_THOUSAND / 10}%"
        )


def prepare_fx_month(file: TickZip, old: OldBid, report: Report) -> FxMonth | None:
    ticks = ticks_in_month(file, report)
    if ticks is None:
        return None
    bars = minute_bars(ticks, file.month, report)
    hours_by_day = hours_by_file_day(bars, old)
    has_hours = np.isin(calendar_days(bars.index.to_numpy()), index_days(hours_by_day))
    aligned = align_to_utc(bars[has_hours], hours_by_day)
    in_range = old.in_range(aligned.index.to_numpy())
    kept = aligned[in_range]
    old_times = old_minutes_in_month(old, file.month, hours_by_day)
    compare_with_old_bid(kept, old, old_times, file.month, report)
    ask = kept.loc[matching_minutes(kept, kept.index.to_numpy(), old), list(ASK_COLUMNS.values())]
    ticks_outside_old = aligned.loc[~in_range, "ticks"].sum()
    unaligned_ticks = bars.loc[~has_hours, "ticks"]
    return FxMonth(file.month, ask, hours_by_day, unaligned_ticks, ticks_outside_old, len(old_times))


def hours_around(day: np.datetime64, hours_by_day: pd.Series) -> set[int]:
    days = index_days(hours_by_day)
    before, after = hours_by_day[days < day], hours_by_day[days > day]
    return {*before.iloc[-1:], *after.iloc[:1]} or set(CANDIDATE_HOURS)


def drop_unaligned_days(
    months: list[FxMonth], hours_by_day: pd.Series, old: OldBid, accepted: Iterable[date], report: Report
) -> None:
    accepted_days = np.array(sorted(accepted), dtype="datetime64[D]")
    outside = sum(month.ticks_outside_old for month in months)
    for month in months:
        ambiguous = []
        file_days = calendar_days(month.unaligned_ticks.index.to_numpy())
        for day in np.unique(file_days):
            minutes = month.unaligned_ticks[file_days == day]
            possible = [minutes.index.to_numpy() + hours * HOUR_MS for hours in hours_around(day, hours_by_day)]
            times = np.unique(np.concatenate(possible))
            unaccepted = np.setdiff1d(calendar_days(times), accepted_days)
            if not old.in_range(times).any():
                outside += minutes.sum()
            elif ((old.bars.index >= times[0]) & (old.bars.index <= times[-1])).any():
                ambiguous.append(day)
            elif len(unaccepted):
                report.fail(
                    f"{month.name}: no minutes of {old.name} for file day {day}, "
                    f"not accepted: {describe_runs(unaccepted)}"
                )
            else:
                report.add(f"Ticks of accepted file day {day} dropped, no minutes in {old.name}: {minutes.sum()}")
        if ambiguous:
            report.fail(f"{month.name}: ambiguous hours from UTC on {describe_runs(np.array(ambiguous))}")
    first, last = iso_utc(np.array([old.first_row, old.last_row]))
    report.add(f"Range of {old.name}: {first} to {last}")
    report.add(f"Ticks outside the range of {old.name} dropped: {outside}")


def report_stretches_without_histdata(times: np.ndarray, sources: np.ndarray, report: Report) -> None:
    has_histdata = sources == "histdata"
    runs = runs_without_rows(times[~has_histdata], times[has_histdata])
    stretches = [run for run in runs if len(run) >= LISTED_MINUTES_WITHOUT_HISTDATA]
    report.add(f"Stretches of {LISTED_MINUTES_WITHOUT_HISTDATA} minutes or more without histdata: {len(stretches)}")
    for stretch in stretches:
        first, last = iso_utc(stretch[[0, -1]])
        report.add(f"  {first} to {last}, {len(stretch)} minutes")


def report_ask_sources(times: np.ndarray, sources: np.ndarray, report: Report) -> None:
    report.add("Minutes per ask source:")
    months, month_codes = np.unique(times.astype("datetime64[ms]").astype("datetime64[M]"), return_inverse=True)
    counts = pd.DataFrame({
        source: np.bincount(month_codes[sources == source], minlength=len(months)) for source in ASK_SOURCES
    })
    for periods in (np.full(len(months), "all"), months.astype("datetime64[Y]").astype(str), months.astype(str)):
        for period, row in counts.groupby(periods).sum().iterrows():
            report.add(f"  {period}: {', '.join(f'{count} {source}' for source, count in row.items())}")


def new_york_slots(local: pd.DatetimeIndex) -> Slots:
    of_day = minute_of_day(local).to_numpy() // SLOT_MINUTES
    months = local.year.to_numpy() * 12 + local.month.to_numpy()
    return Slots(months * SLOTS_PER_DAY + of_day, of_day)


def slot_levels(spreads: np.ndarray, known: np.ndarray, slots: Slots, at: np.ndarray) -> np.ndarray:
    values = pd.Series(spreads[known])
    levels = np.full(len(at), np.nan)
    for keys in (slots.by_month, slots.of_day):
        groups = values.groupby(keys[known])
        medians = groups.median()[groups.size() >= MIN_SLOT_MINUTES]
        levels = np.where(np.isnan(levels), medians.reindex(keys[at]).to_numpy(), levels)
    return np.where(np.isnan(levels), values.median(), levels)


def estimated_ask(bid: np.ndarray, spreads: np.ndarray) -> np.ndarray:
    points = bid * POINTS_PER_PRICE + np.maximum(spreads, MIN_SPREAD_POINTS)[:, None]
    return np.round(points) / POINTS_PER_PRICE


def report_held_out_errors(
    bid: np.ndarray, real_ask: np.ndarray, spreads: np.ndarray, slots: Slots, times: np.ndarray, report: Report
) -> None:
    hours = times // HOUR_MS
    has_histdata = ~np.isnan(spreads)
    complete = np.setdiff1d(hours[has_histdata], hours[~has_histdata])
    count = len(complete) // HELD_OUT_ONE_HOUR_IN
    report.add(f"Held-out hours: {count} of {len(complete)}, seed {HELD_OUT_SEED}")
    if not count:
        return
    hidden = np.isin(hours, np.random.default_rng(HELD_OUT_SEED).choice(complete, size=count, replace=False))
    at = np.flatnonzero(hidden)
    typical = slot_levels(spreads, has_histdata & ~hidden, slots, at)
    error = np.abs(estimated_ask(bid[at], typical) - real_ask[at]) * POINTS_PER_PRICE / POINTS_PER_PIP
    daily_break = in_daily_break(new_york(times[at]))
    report.add("Held-out typical ask errors against HistData in pips, over open, high, low and close:")
    for part, inside in (("normal hours", ~daily_break), ("daily break", daily_break)):
        if inside.any():
            median, p95, p99 = np.quantile(error[inside], [0.5, 0.95, 0.99])
            report.add(
                f"  {part}, {inside.sum()} minutes: median {median:.2f}, 95% {p95:.2f}, 99% {p99:.2f}, "
                f"mean {error[inside].mean():.2f}"
            )


def fill_ask(old: OldBid, histdata: pd.DataFrame, report: Report) -> pd.DataFrame:
    times = old.bars.index.to_numpy()
    bid = old.bars[PRICES].to_numpy()
    ask = histdata.reindex(times).to_numpy(copy=True)
    spreads = ((ask - bid) * POINTS_PER_PRICE).round(2).mean(axis=1)
    slots = new_york_slots(new_york(times))
    report_held_out_errors(bid, ask, spreads, slots, times, report)
    has_histdata = ~np.isnan(spreads)
    sources = np.where(has_histdata, *ASK_SOURCES)
    at = np.flatnonzero(~has_histdata)
    ask[at] = estimated_ask(bid[at], slot_levels(spreads, has_histdata, slots, at))
    report_ask_sources(times, sources, report)
    report_stretches_without_histdata(times, sources, report)
    filled = pd.DataFrame(ask, index=old.bars.index, columns=list(ASK_COLUMNS.values()))
    return filled.assign(ask_source=pd.Categorical(sources, ASK_SOURCES))


def report_hours(hours_by_day: pd.Series, report: Report) -> None:
    report.add("Hours added to the file time for UTC, by file day:")
    stretches = hours_by_day[hours_by_day != hours_by_day.shift()]
    for day, hours in zip(index_days(stretches), stretches):
        report.add(f"  from {day}: {hours}")


def minute_of_day(local: pd.DatetimeIndex) -> pd.Index:
    return local.hour * 60 + local.minute


def in_fx_week(local: pd.DatetimeIndex) -> np.ndarray:
    minute = minute_of_day(local)
    friday, saturday, sunday = (local.dayofweek == day for day in (4, 5, 6))
    closed = saturday | (friday & (minute >= FX_WEEK_MINUTE)) | (sunday & (minute < FX_WEEK_MINUTE))
    return ~closed


def in_daily_break(local: pd.DatetimeIndex) -> np.ndarray:
    minute = minute_of_day(local)
    return (minute >= DAILY_BREAK_START_MINUTE) & (minute < DAILY_BREAK_END_MINUTE)


def fx_week_gaps(times: np.ndarray) -> list[np.ndarray]:
    missing = np.setdiff1d(np.arange(times.min(), times.max(), MINUTE_MS), times)
    missing = missing[in_fx_week(new_york(missing))]
    return [gap for gap in runs_without_rows(missing, times) if len(gap) > MAX_FX_GAP_MINUTES]


def runs_without_rows(missing: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    previous_row = np.searchsorted(np.unique(times), missing)
    return np.split(missing, np.flatnonzero(np.diff(previous_row)) + 1)


def new_york(milliseconds: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(milliseconds.astype("datetime64[ms]"), tz="UTC").tz_convert("America/New_York")


def check_fx_gaps(times: np.ndarray, accepted: Iterable[date], report: Report) -> None:
    gaps = fx_week_gaps(times)
    accepted_days = np.array(sorted(accepted), dtype="datetime64[D]")
    unaccepted = np.array([], dtype="datetime64[D]")
    report.add(f"Gaps over {MAX_FX_GAP_MINUTES} minutes: {len(gaps)}")
    for gap in gaps:
        days = calendar_days(gap)
        if in_daily_break(new_york(gap)).all():
            status = "daily break"
        elif np.isin(days, accepted_days).all():
            status = "accepted"
        else:
            status = "not accepted"
            unaccepted = np.union1d(unaccepted, np.setdiff1d(days, accepted_days))
        first, last = iso_utc(gap[[0, -1]])
        report.add(f"  {first} to {last}, {len(gap)} minutes ({status})")
    if len(unaccepted):
        report.fail(f"Gaps over {MAX_FX_GAP_MINUTES} minutes on {describe_runs(unaccepted)}")


def prepare_fx_prices(args: argparse.Namespace, report: Report) -> Output | None:
    files = monthly_tick_zips(args.raw, args.pair, report)
    old = read_old_bid(args.old, report)
    if old is None:
        return None
    months = [month for file in files if (month := prepare_fx_month(file, old, report)) is not None]
    if not months:
        return None
    hours_by_day = pd.concat([month.hours_by_day for month in months])
    report_hours(hours_by_day, report)
    drop_unaligned_days(months, hours_by_day, old, args.accept_dates, report)
    outside_months = len(old.bars) - sum(month.old_minutes for month in months)
    report.add(f"Minutes of {old.name} outside these months: {outside_months}")
    histdata = pd.concat([month.ask for month in months])
    if histdata.empty:
        report.fail(f"No ticks aligned inside the range of {old.name}")
        return None
    duplicated = histdata.index.duplicated()
    if duplicated.any():
        report.fail_rows(histdata.index[duplicated].to_numpy(), "duplicate minutes")
        return None
    ask = fill_ask(old, histdata, report)
    rows = pd.concat([old.bars, ask], axis=1).rename_axis("timestamp").reset_index()
    times = rows["timestamp"].to_numpy()
    report.add(f"Rows: {len(rows)}")
    first, last = iso_utc(np.array([times.min(), times.max()]))
    report.add(f"Range: {first} to {last}")
    report.add(accepted_dates_line(args.accept_dates))
    ask = rows[list(ASK_COLUMNS.values())].set_axis(PRICES, axis=1)
    for label, side in (("bid", rows), ("ask", ask)):
        report.fail_rows(times[~valid_ohlc(side)], f"{label} invalid OHLC rows")
    ask_below_bid = np.logical_or.reduce([rows[ask_price] < rows[price] for price, ask_price in ASK_COLUMNS.items()])
    report.fail_rows(times[ask_below_bid], "rows with ask below bid")
    check_fx_gaps(times, args.accept_dates, report)
    path = Path("forex", args.pair, f"{args.pair}-{first[:10]}-{last[:10]}-BID-ASK-OHLC-1M.csv")
    return Output(path, rows.assign(timestamp=iso_utc(times)))


def parse_dates(value: str) -> frozenset[date]:
    return frozenset(date.fromisoformat(item) for item in value.split(","))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Turn raw downloads into validated data files.")
    steps = parser.add_subparsers(required=True, metavar="step")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--raw", type=Path, required=True, help="folder holding the raw downloads")
    shared.add_argument("--staging", type=Path, required=True, help="folder the validated file is written under")
    accepting = argparse.ArgumentParser(add_help=False)
    accepting.add_argument(
        "--accept_dates",
        type=parse_dates,
        default=frozenset(),
        metavar="YYYY-MM-DD,...",
        help="dates whose missing minutes are accepted",
    )
    prices = steps.add_parser("btcusdt_prices", parents=[shared, accepting], help="merge Binance BTCUSDT 1m zips")
    prices.set_defaults(step=prepare_btcusdt_prices)
    funding = steps.add_parser("btcusdt_funding", parents=[shared], help="merge Binance BTCUSDT funding zips")
    funding.set_defaults(step=prepare_btcusdt_funding)
    rates = steps.add_parser("policy_rates", parents=[shared], help="fill daily USD, EUR and GBP policy rates")
    rates.add_argument("--start", type=date.fromisoformat, required=True, help="first date to write")
    rates.add_argument("--end", type=date.fromisoformat, required=True, help="last date to write")
    rates.set_defaults(step=prepare_policy_rates)
    fx = steps.add_parser("fx_prices", parents=[shared, accepting], help="add ask prices to a bid CSV")
    fx.add_argument("--pair", choices=FX_PAIRS, required=True)
    fx.add_argument("--old", type=Path, required=True, help="bid price CSV to add ask prices to")
    fx.set_defaults(step=prepare_fx_prices)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    return run_step(args.step, args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
