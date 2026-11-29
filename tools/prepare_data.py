from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import zipfile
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
    report.fail_rows(times[times % MINUTE_MS != 0], "open_time values off a whole minute")
    report.fail_rows(times[pd.Series(times).duplicated().to_numpy()], "duplicate minutes")
    report.fail_rows(times[1:][np.diff(times) < 0], "unsorted rows")


def consecutive_runs(values: np.ndarray, step: int) -> list[np.ndarray]:
    if not len(values):
        return []
    return np.split(values, np.flatnonzero(np.diff(values).astype("int64") != step) + 1)


def describe_days(days: np.ndarray) -> str:
    runs = consecutive_runs(days, 1)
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
        status = "accepted" if np.isin(utc_days(gap), accepted_days).all() else "not accepted"
        report.add(f"  {first} to {last}, {len(gap)} minutes ({status})")
    unaccepted = np.setdiff1d(utc_days(missing), accepted_days)
    if len(unaccepted):
        report.fail(f"Missing minutes on {describe_days(unaccepted)}")


def utc_days(milliseconds: np.ndarray) -> np.ndarray:
    return milliseconds.astype("datetime64[ms]").astype("datetime64[D]")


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
    report.add(f"Accepted dates: {', '.join(map(str, sorted(args.accept_dates))) or 'none'}")
    validate_minute_rows(times, report)
    report.fail_rows(times[~valid_ohlc(rows)], "invalid OHLC rows")
    valid_volume = np.isfinite(rows["volume"]) & (rows["volume"] >= 0)
    report.fail_rows(times[~valid_volume], "invalid volume rows")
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
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    return run_step(args.step, args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
