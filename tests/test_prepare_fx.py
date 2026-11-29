from __future__ import annotations

import hashlib
import re
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
import pytest

from tester_framework.data import load_data
from tools.prepare_data import main

EXNESS_HEADER = '"Exness","Symbol","Timestamp","Bid","Ask"'
HEADER = "timestamp,open,high,low,close,volume"
STAGED = "forex/EURUSD/EURUSD-2024-01-10-2024-01-10-BID-ASK-OHLC-1M.csv"
JANUARY_ZIP = "HISTDATA_COM_ASCII_EURUSD_T202401.zip"
NANOSECONDS_PER_MINUTE = 60_000_000_000


def minutes(start: str, count: int) -> list[pd.Timestamp]:
    return pd.date_range(start, periods=count, freq="min").tolist()


def iso(time: pd.Timestamp) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:00.000Z")


def price_points(time: pd.Timestamp) -> int:
    return 110_000 + time.value // NANOSECONDS_PER_MINUTE * 7919 % 10_007


def price_text(points: int) -> str:
    return f"{points / 100_000:.5f}"


def tick(utc: str | pd.Timestamp, bid: str, ask: str, hours: int = 5) -> str:
    file_time = pd.Timestamp(utc) - pd.Timedelta(hours=hours)
    return f"{file_time.strftime('%Y%m%d %H%M%S%f')[:-3]},{bid},{ask},0"


def minute_ticks(times: Iterable[pd.Timestamp], hours: int = 5) -> list[str]:
    return [
        tick(time, price_text(price_points(time)), price_text(price_points(time) + 5), hours) for time in times
    ]


def write_zip(raw: Path, month: str, members: dict[str, str]) -> Path:
    raw.mkdir(exist_ok=True)
    path = raw / f"HISTDATA_COM_ASCII_EURUSD_T{month}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return path


def write_month(raw: Path, month: str, lines: list[str]) -> Path:
    stem = f"DAT_ASCII_EURUSD_T_{month}"
    text = "".join(f"{line}\n" for line in lines)
    return write_zip(raw, month, {f"{stem}.csv": text, f"{stem}.txt": "Status Report"})


def write_ticks(raw: Path, lines: list[str]) -> None:
    months = defaultdict(list)
    for line in lines:
        months[line[:6]].append(line)
    for month, month_lines in months.items():
        write_month(raw, month, month_lines)


def old_row(time: pd.Timestamp, shift: int = 0, volume: str = "2.5") -> str:
    price = price_text(price_points(time) + shift)
    return f"{iso(time)},{price},{price},{price},{price},{volume}"


def old_rows(times: Iterable[pd.Timestamp]) -> list[str]:
    return [old_row(time) for time in times]


def filler(*times: str) -> list[str]:
    return [old_row(pd.Timestamp(time), volume="0") for time in times]


def write_old(raw: Path, lines: list[str], header: str = HEADER) -> None:
    (raw.parent / "old.csv").write_text("\n".join([header, *lines]) + "\n")


def exness_tick(utc: str | pd.Timestamp, bid: str, ask: str) -> str:
    return f'"exness","EURUSD","{pd.Timestamp(utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}Z",{bid},{ask}'


def exness_ticks(times: Iterable[pd.Timestamp], points: Callable[[pd.Timestamp], int]) -> list[str]:
    return [
        exness_tick(time, price_text(price_points(time)), price_text(price_points(time) + points(time)))
        for time in times
    ]


def write_exness_zip(raw: Path, name: str, members: dict[str, str]) -> Path:
    folder = raw.parent / "exness"
    folder.mkdir(exist_ok=True)
    path = folder / name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for member, text in members.items():
            archive.writestr(member, text)
    return path


def write_exness(raw: Path, lines: list[str], year: int = 2024, header: str = EXNESS_HEADER) -> Path:
    stem = f"Exness_EURUSD_{year}"
    return write_exness_zip(raw, f"{stem}.zip", {f"{stem}.csv": "".join(f"{line}\n" for line in [header, *lines])})


def write_exness_for_first_old_minutes(raw: Path) -> None:
    traded = [
        row.split(",") for row in (raw.parent / "old.csv").read_text().splitlines()
        if re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:00\.000Z,", row) and not row.endswith(",0")
    ]
    first_by_year = {row[0][:4]: row for row in reversed(traded)}
    for year, row in first_by_year.items():
        write_exness(raw, [exness_tick(row[0][:19], row[4], row[4])], int(year))


def write_matching(raw: Path, times: list[pd.Timestamp], hours: int = 5) -> None:
    write_ticks(raw, minute_ticks(times, hours))
    write_old(raw, old_rows(times))


@pytest.fixture
def raw(tmp_path) -> Path:
    return tmp_path / "raw"


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "staging"


@pytest.fixture
def prepare(raw, staging, capsys):
    def run(*extra: str) -> tuple[int, str]:
        old, exness = raw.parent / "old.csv", raw.parent / "exness"
        if old.exists() and not exness.exists():
            write_exness_for_first_old_minutes(raw)
        sources = ["--raw", str(raw), "--exness_raw", str(exness), "--old", str(old)]
        status = main(["fx_prices", "--pair", "EURUSD", "--staging", str(staging), *sources, *extra])
        return status, capsys.readouterr().out

    return run


def assert_failed(result: tuple[int, str], staging: Path, *messages: str) -> None:
    status, report = result
    assert status != 0
    for message in messages:
        assert message in report
    assert not staging.exists()


def staged_rows(staging: Path) -> list[str]:
    (path,) = (staging / "forex" / "EURUSD").iterdir()
    return path.read_text().splitlines()[1:]


def staged_times(staging: Path) -> list[str]:
    return [row.split(",")[0] for row in staged_rows(staging)]


TEN = minutes("2024-01-10 10:00", 10)


def test_old_bid_and_volume_are_kept_with_the_ask_bars_of_the_ticks(raw, staging, prepare):
    write_ticks(raw, [
        tick("2024-01-10 10:00:00.000", "1.100000", "1.150000"),
        tick("2024-01-10 10:00:20.500", "1.300000", "1.400000"),
        tick("2024-01-10 10:00:40.000", "1.050000", "1.100000"),
        tick("2024-01-10 10:00:59.999", "1.200000", "1.250000"),
        tick("2024-01-10 10:02:00.000", "1.200000", "1.300000"),
    ])
    write_old(raw, ["2024-01-10T10:00:00.000Z,1.1,1.3,1.05,1.2,7.25", "2024-01-10T10:02:00.000Z,1.2,1.2,1.2,1.2,3"])

    status, report = prepare()

    assert status == 0, report
    assert (staging / STAGED).read_text().splitlines() == [
        "timestamp,open,high,low,close,volume,ask_open,ask_high,ask_low,ask_close,ask_source",
        "2024-01-10T10:00:00.000Z,1.1,1.3,1.05,1.2,7.25,1.15,1.4,1.1,1.25,histdata",
        "2024-01-10T10:02:00.000Z,1.2,1.2,1.2,1.2,3.0,1.3,1.3,1.3,1.3,histdata",
    ]
    assert "Rows: 2" in report
    assert "Range: 2024-01-10T10:00:00.000Z to 2024-01-10T10:02:00.000Z" in report


def test_out_of_order_ticks_are_sorted_and_counted(raw, staging, prepare):
    write_ticks(raw, [
        tick("2024-01-10 10:00:10", "1.2", "1.3"),
        tick("2024-01-10 10:00:05", "1.1", "1.2"),
        tick("2024-01-10 10:00:30", "1.15", "1.25"),
    ])
    write_old(raw, ["2024-01-10T10:00:00.000Z,1.1,1.2,1.1,1.15,1"])
    status, report = prepare()
    assert status == 0, report
    assert "2024-01: 3 ticks, 1 out of order, 0 duplicates dropped" in report
    assert staged_rows(staging) == ["2024-01-10T10:00:00.000Z,1.1,1.2,1.1,1.15,1.0,1.2,1.3,1.2,1.25,histdata"]


def test_ticks_at_the_same_time_keep_their_file_order(raw, staging, prepare):
    same_time = [tick("2024-01-10 10:00:20", f"1.1{index:03}", "1.3") for index in range(200, 0, -1)]
    earlier = [tick("2024-01-10 10:00:10", f"1.2{index:03}", "1.3") for index in range(200, 0, -1)]
    write_ticks(raw, [line for pair in zip(same_time, earlier) for line in pair])
    write_old(raw, ["2024-01-10T10:00:00.000Z,1.22,1.22,1.1001,1.1001,1"])
    status, report = prepare()
    assert status == 0, report


def test_exact_duplicate_ticks_are_dropped_and_counted_even_when_not_adjacent(raw, staging, prepare):
    first = tick("2024-01-10 10:00:10", "1.2", "1.3")
    write_ticks(raw, [
        first,
        tick("2024-01-10 10:00:10", "1.1", "1.3"),
        first,
        tick("2024-01-10 10:00:10", "1.2", "1.35"),
        tick("2024-01-10 10:00:11", "1.2", "1.35"),
        first,
    ])
    write_old(raw, ["2024-01-10T10:00:00.000Z,1.2,1.2,1.1,1.2,1"])
    status, report = prepare()
    assert status == 0, report
    assert "2024-01: 6 ticks, 1 out of order, 2 duplicates dropped" in report


def test_counts_are_reported_per_month(raw, prepare):
    january, february = minutes("2024-01-31 10:00", 5), minutes("2024-02-01 10:00", 7)
    write_matching(raw, january + february)
    write_month(raw, "202402", minute_ticks(february) + minute_ticks(february[-1:]))
    status, report = prepare("--accept_dates", "2024-01-31,2024-02-01")
    assert status == 0, report
    assert "2024-01: 5 ticks, 0 out of order, 0 duplicates dropped, 5 minutes" in report
    assert "2024-02: 8 ticks, 0 out of order, 1 duplicates dropped, 7 minutes" in report


def test_months_merge_in_order_across_the_file_time_month_end(raw, staging, prepare):
    times = minutes("2024-02-01 04:50", 20)
    write_matching(raw, times)
    status, report = prepare()
    assert status == 0, report
    assert len(list(raw.iterdir())) == 2
    assert staged_times(staging) == [iso(time) for time in times]


@pytest.mark.parametrize(("hours", "file_day"), [
    (-14, "2024-01-10"), (0, "2024-01-10"), (4, "2024-01-10"), (5, "2024-01-10"), (12, "2024-01-09")
])
def test_hours_from_utc_come_from_the_old_file(raw, staging, prepare, hours, file_day):
    times = minutes("2024-01-10 06:00", 200)
    write_matching(raw, times, hours)
    status, report = prepare()
    assert status == 0, report
    assert staged_times(staging) == [iso(time) for time in times]
    assert f"  from {file_day}: {hours}" in report.splitlines()


def test_change_of_hours_inside_a_month_is_found_and_reported(raw, staging, prepare):
    friday = minutes("2026-03-27 20:55", 5)
    sunday, monday = (minutes(f"2026-03-{day} 22:00", 5) for day in (29, 30))
    times = friday + sunday + monday
    write_ticks(raw, minute_ticks(friday, 5) + minute_ticks(sunday + monday, 4))
    write_old(raw, old_rows(times))
    status, report = prepare("--accept_dates", "2026-03-27,2026-03-29,2026-03-30")
    assert status == 0, report
    assert staged_times(staging) == [iso(time) for time in times]
    lines = report.splitlines()
    stretches = lines.index("Hours added to the file time for UTC, by file day:")
    assert lines[stretches + 1:stretches + 3] == ["  from 2026-03-27: 5", "  from 2026-03-29: 4"]
    assert "from 2026-03-30" not in report


def test_hours_unchanged_across_months_are_one_stretch(raw, prepare):
    write_matching(raw, minutes("2024-02-01 04:50", 20))
    report = prepare()[1]
    assert "  from 2024-01-31: 5" in report
    assert "from 2024-02" not in report


@pytest.mark.parametrize(("in_old", "passes"), [(6, True), (5, False)])
def test_hours_need_a_match_on_more_than_half_of_the_minutes_of_the_day(raw, prepare, in_old, passes):
    write_ticks(raw, minute_ticks(TEN))
    write_old(raw, old_rows(TEN[:in_old]) + filler("2024-01-10 10:09"))
    status, report = prepare()
    assert (status == 0) is passes
    assert ("2024-01: ambiguous hours from UTC on 2024-01-10" in report) is not passes


def test_day_matching_the_old_file_at_two_offsets_fails(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 180)
    write_ticks(raw, [tick(time, "1.1", "1.2") for time in times])
    write_old(raw, [f"{iso(time)},1.1,1.1,1.1,1.1,1" for time in times])
    assert_failed(prepare(), staging, "2024-01: ambiguous hours from UTC on 2024-01-10")


def test_ticks_outside_the_rows_of_the_old_file_are_dropped_and_counted(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 60)
    write_ticks(raw, [*minute_ticks(times), tick("2024-01-10 10:00:30", "1.1", "1.2")])
    write_old(raw, old_rows(times[20:40]))
    status, report = prepare()
    assert status == 0, report
    assert staged_times(staging) == [iso(time) for time in times[20:40]]
    assert "20 shared with old.csv, 20 matching, 0 only in the ticks, 0 only in old.csv" in report
    assert "Range of old.csv: 2024-01-10T10:20:00.000Z to 2024-01-10T10:39:00.000Z" in report
    assert "Ticks outside the range of old.csv dropped: 41" in report


def test_zero_volume_rows_of_the_old_file_widen_its_range_and_are_not_written(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN))
    write_old(raw, filler("2024-01-10 10:01") + old_rows(TEN[2:8]) + filler("2024-01-10 10:08"))
    status, report = prepare()
    assert status == 0, report
    assert staged_times(staging) == [iso(time) for time in TEN[2:8]]
    assert "Ticks outside the range of old.csv dropped: 2" in report


def test_days_outside_the_old_file_are_dropped_and_counted(raw, staging, prepare):
    outside = [time for day in ("01-09", "01-11", "02-01") for time in minutes(f"2024-{day} 10:00", 10)]
    write_ticks(raw, minute_ticks(outside + TEN))
    write_old(raw, old_rows(TEN))
    status, report = prepare()
    assert status == 0, report
    assert staged_times(staging) == [iso(time) for time in TEN]
    assert "Ticks outside the range of old.csv dropped: 30" in report


def test_no_ticks_inside_the_range_of_the_old_file_fails(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN))
    write_old(raw, old_rows(minutes("2024-03-10 10:00", 10)))
    assert_failed(prepare(), staging, "No ticks aligned inside the range of old.csv")


def test_old_file_without_rows_fails(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN))
    write_old(raw, [])
    assert_failed(prepare(), staging, "old.csv cannot be read: no rows")


INNER_DAY = minutes("2024-01-11 22:00", 180)
LAST_DAY = minutes("2024-01-15 10:00", 10)


def write_inner_day_without_old_minutes(raw: Path) -> None:
    write_ticks(raw, minute_ticks(TEN + INNER_DAY + LAST_DAY))
    write_old(raw, old_rows(TEN + LAST_DAY))


@pytest.mark.parametrize(("accepted", "unaccepted"), [
    ("2024-01-10", "2024-01-11 to 2024-01-12"),
    ("2024-01-11", "2024-01-12"),
    ("2024-01-12", "2024-01-11"),
])
def test_inner_day_without_old_minutes_fails_until_every_date_is_accepted(
    raw, staging, prepare, accepted, unaccepted
):
    write_inner_day_without_old_minutes(raw)
    assert_failed(
        prepare("--accept_dates", accepted),
        staging,
        f"2024-01: no minutes of old.csv for file day 2024-01-11, not accepted: {unaccepted}",
    )


def test_ticks_of_an_accepted_day_without_old_minutes_are_dropped_and_counted(raw, staging, prepare):
    write_inner_day_without_old_minutes(raw)
    status, report = prepare("--accept_dates", "2024-01-10,2024-01-11,2024-01-12,2024-01-14,2024-01-15")
    assert status == 0, report
    assert staged_times(staging) == [iso(time) for time in TEN + LAST_DAY]
    assert "Ticks of accepted file day 2024-01-11 dropped, no minutes in old.csv: 180" in report
    assert "Ticks outside the range of old.csv dropped: 0" in report


def test_dropping_an_accepted_day_leaves_its_gap_to_accept(raw, staging, prepare):
    write_inner_day_without_old_minutes(raw)
    assert_failed(
        prepare("--accept_dates", "2024-01-11,2024-01-12"), staging, "Gaps over 60 minutes on 2024-01-10, 2024-01-14"
    )


def test_accepting_dates_does_not_align_a_day_that_differs_from_the_old_file(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN + INNER_DAY + LAST_DAY))
    write_old(raw, old_rows(TEN) + [old_row(time, shift=1) for time in INNER_DAY] + old_rows(LAST_DAY))
    result = prepare("--accept_dates", "2024-01-10,2024-01-11,2024-01-12,2024-01-14,2024-01-15")
    assert_failed(result, staging, "2024-01: ambiguous hours from UTC on 2024-01-11")


@pytest.mark.parametrize("hours", [4, 5])
def test_old_minutes_at_either_of_the_hours_around_a_day_make_it_ambiguous(raw, staging, prepare, hours):
    friday, sunday = minutes("2026-03-27 20:00", 10), minutes("2026-03-29 22:00", 10)
    saturday = minutes("2026-03-28 15:00", 10)
    old_saturday = [time + pd.Timedelta(hours=hours) for time in saturday]
    write_ticks(raw, minute_ticks(friday, 5) + minute_ticks(saturday, 0) + minute_ticks(sunday, 4))
    write_old(raw, old_rows(friday) + [old_row(time, shift=1) for time in old_saturday] + old_rows(sunday))
    result = prepare("--accept_dates", "2026-03-27,2026-03-28,2026-03-29")
    assert_failed(result, staging, "2026-03: ambiguous hours from UTC on 2026-03-28")


def test_offsets_other_than_whole_hours_are_not_found(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN))
    shifted = [row.replace("T10:0", "T10:3") for row in old_rows(TEN)]
    write_old(raw, filler("2024-01-10 10:00") + shifted)
    assert_failed(prepare(), staging, "2024-01: ambiguous hours from UTC on 2024-01-10")


@pytest.mark.parametrize(("shared", "passes"), [(1000, True), (999, False)])
def test_month_needs_99_9_percent_of_shared_minutes_to_match(raw, prepare, shared, passes):
    times = minutes("2024-01-10 05:00", shared)
    write_ticks(raw, minute_ticks(times))
    write_old(raw, [old_row(times[0]), old_row(times[1], shift=1), *old_rows(times[2:])])
    status, report = prepare()
    assert (status == 0) is passes, report
    assert f"{shared} shared with old.csv, {shared - 1} matching" in report
    failure = f"2024-01: {shared - 1} of {shared} shared minutes match old.csv, fewer than 99.9%"
    assert (failure in report) is not passes


def test_each_month_is_judged_alone(raw, staging, prepare):
    january, february = minutes("2024-01-15 05:00", 1200), minutes("2024-02-01 10:00", 10)
    write_ticks(raw, minute_ticks(january + february))
    write_old(raw, [*old_rows(january), old_row(february[0], shift=1), *old_rows(february[1:])])
    result = prepare()
    assert_failed(result, staging, "2024-02: 9 of 10 shared minutes match")
    assert "FAILED: 2024-01" not in result[1]


@pytest.mark.parametrize("column", [1, 2, 3, 4])
def test_difference_in_any_bid_price_is_not_a_match(raw, staging, prepare, column):
    write_ticks(raw, minute_ticks(TEN))
    changed = old_row(TEN[3]).split(",")
    changed[column] = "1.05"
    write_old(raw, [*old_rows(TEN[:3]), ",".join(changed), *old_rows(TEN[4:])])
    assert_failed(prepare(), staging, "2024-01: 9 of 10 shared minutes match")


def test_one_sided_minutes_are_counted_and_do_not_fail(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN[:8]))
    write_old(raw, filler("2024-01-10 10:00") + old_rows(TEN[1:]))
    status, report = prepare()
    assert status == 0, report
    assert "7 shared with old.csv, 7 matching, 1 only in the ticks, 2 only in old.csv" in report
    assert staged_times(staging) == [iso(time) for time in TEN[1:]]
    assert [row.split(",")[-1] for row in staged_rows(staging)] == ["histdata"] * 7 + ["typical"] * 2


@pytest.mark.parametrize(("missing", "last", "count"), [(30, "11:19", 1), (29, "11:18", 0)])
def test_stretches_of_30_minutes_without_histdata_are_listed(raw, prepare, missing, last, count):
    times = minutes("2024-01-10 10:00", 100)
    write_ticks(raw, minute_ticks(times[:50] + times[50 + missing:]))
    write_old(raw, old_rows(times))
    status, report = prepare()
    assert status == 0, report
    stretch = f"  2024-01-10T10:50:00.000Z to 2024-01-10T{last}:00.000Z, {missing} minutes (0 exness, {missing} typical)"
    assert report.splitlines().count(stretch) == count
    assert f"Stretches of 30 minutes or more without histdata: {count}" in report


def test_stretch_without_histdata_continues_where_the_old_file_also_lacks_minutes(raw, prepare):
    times = minutes("2024-01-10 10:00", 100)
    write_ticks(raw, minute_ticks(times[:50] + times[85:]))
    write_old(raw, old_rows(times[:65] + times[70:]))
    assert "  2024-01-10T10:50:00.000Z to 2024-01-10T11:24:00.000Z, 30 minutes (0 exness, 30 typical)" in prepare()[1].splitlines()


def test_stretch_without_histdata_ends_at_a_histdata_minute(raw, prepare):
    times = minutes("2024-01-10 10:00", 100)
    write_ticks(raw, minute_ticks(times[:40] + times[60:61] + times[81:]))
    write_old(raw, old_rows(times))
    assert "Stretches of 30 minutes or more without histdata: 0" in prepare()[1]


def test_stretch_without_histdata_crosses_the_file_time_month_end(raw, prepare):
    times = minutes("2024-02-01 04:30", 100)
    write_ticks(raw, minute_ticks(times[:10] + times[50:]))
    write_old(raw, old_rows(times))
    assert "  2024-02-01T04:40:00.000Z to 2024-02-01T05:19:00.000Z, 40 minutes (0 exness, 40 typical)" in prepare()[1].splitlines()


def test_old_file_minutes_outside_the_months_of_the_zips_are_counted_apart(raw, prepare):
    january_end, february_start = minutes("2024-02-01 04:58", 2), minutes("2024-02-01 05:00", 3)
    before = minutes("2024-02-01 04:48", 10)
    write_ticks(raw, minute_ticks(before))
    write_old(raw, old_rows([*before, *january_end, *february_start]))
    status, report = prepare()
    assert status == 0, report
    assert "0 only in the ticks, 2 only in old.csv" in report
    assert "Minutes of old.csv outside these months: 3" in report


def test_zero_volume_rows_of_the_old_file_are_ignored(raw, prepare):
    write_ticks(raw, minute_ticks(TEN))
    zero_volume = [*TEN[:2], *minutes("2024-01-10 11:00", 30)]
    write_old(raw, [old_row(time, shift=1, volume="0") for time in zero_volume] + old_rows(TEN[2:]))
    status, report = prepare()
    assert status == 0, report
    assert "8 shared with old.csv, 8 matching, 2 only in the ticks, 0 only in old.csv" in report


@pytest.mark.parametrize("header", ["timestamp,open,high,low,close", "timestamp,open,low,high,close,volume"])
def test_old_file_with_an_unexpected_header_fails(raw, staging, prepare, header):
    write_matching(raw, TEN)
    write_old(raw, old_rows(TEN), header=header)
    assert_failed(prepare(), staging, "old.csv cannot be read")


@pytest.mark.parametrize("timestamp", ["1704880800000", "2024-01-10T10:00:00+01:00", "2024-01-10 10:00:00", ""])
def test_old_file_times_other_than_iso_utc_fail(raw, staging, prepare, timestamp):
    write_matching(raw, TEN)
    write_old(raw, [f"{timestamp},1,1,1,1,1"])
    assert_failed(prepare(), staging, "old.csv cannot be read")


def test_duplicate_old_file_minutes_fail(raw, staging, prepare):
    write_matching(raw, TEN)
    write_old(raw, [*old_rows(TEN), old_row(TEN[3])])
    assert_failed(prepare(), staging, "1 old.csv duplicate minutes, first 2024-01-10T10:03:00.000Z")


def test_missing_old_file_fails(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN))
    assert_failed(prepare(), staging, "old.csv cannot be read")


def test_no_zips_fails(raw, staging, prepare):
    raw.mkdir()
    write_old(raw, old_rows(TEN))
    assert_failed(prepare(), staging, "No HISTDATA_COM_ASCII_EURUSD_TYYYYMM.zip files")


def test_missing_month_inside_the_range_fails(raw, staging, prepare):
    write_matching(raw, minutes("2023-11-15 10:00", 5) + minutes("2024-02-15 10:00", 5))
    assert_failed(prepare(), staging, "No EURUSD zip for 2023-12 to 2024-01")


def test_other_pairs_and_unfinished_downloads_are_not_read(raw, prepare):
    write_matching(raw, TEN)
    for name in ("GBPUSD_T202401.zip", "EURUSD_T202402.zip.partial", "EURUSD_M1_202401.zip"):
        (raw / f"HISTDATA_COM_ASCII_{name}").write_text("not a zip")
    status, report = prepare()
    assert status == 0, report


@pytest.mark.parametrize("name", ["T202401 (1)", "T202413", "T2024", "T_202401"])
def test_other_zip_names_for_the_pair_fail(raw, staging, prepare, name):
    write_matching(raw, TEN)
    path = raw / f"HISTDATA_COM_ASCII_EURUSD_{name}.zip"
    path.write_bytes((raw / JANUARY_ZIP).read_bytes())
    assert_failed(prepare(), staging, f"{path.name} is not named HISTDATA_COM_ASCII_EURUSD_TYYYYMM.zip")


def corrupted(content: bytes) -> bytes:
    start = content.index(b".csv") + 20
    flipped = bytes(255 - byte for byte in content[start:start + 20])
    return content[:start] + flipped + content[start + 20:]


@pytest.mark.parametrize("damage", [
    pytest.param(lambda content: b"not a zip", id="not a zip"),
    pytest.param(lambda content: content[:-30], id="cut short"),
    pytest.param(corrupted, id="corrupted"),
])
def test_unreadable_zip_fails_with_the_other_months_still_read(
    raw, staging, prepare, damage: Callable[[bytes], bytes]
):
    write_matching(raw, minutes("2024-01-31 10:00", 5) + minutes("2024-02-01 10:00", 5))
    path = raw / JANUARY_ZIP
    path.write_bytes(damage(path.read_bytes()))
    assert_failed(prepare(), staging, f"{JANUARY_ZIP} cannot be read", "2024-02: 5 ticks")


TEN_TEXT = "".join(f"{line}\n" for line in minute_ticks(TEN))


@pytest.mark.parametrize("members", [
    {},
    {"DAT_ASCII_EURUSD_T_202401.txt": "Status Report"},
    {"DAT_ASCII_EURUSD_T_202402.csv": TEN_TEXT},
    {"DAT_ASCII_GBPUSD_T_202401.csv": TEN_TEXT},
    {"DAT_ASCII_EURUSD_T_202401.csv": TEN_TEXT, "DAT_ASCII_EURUSD_T_202402.csv": TEN_TEXT},
    {"DAT_ASCII_EURUSD_T_202401.csv": TEN_TEXT, "other.txt": ""},
])
def test_wrong_member_names_fail(raw, staging, prepare, members):
    write_matching(raw, TEN)
    write_zip(raw, "202401", members)
    assert_failed(prepare(), staging, f"{JANUARY_ZIP} cannot be read: unexpected files inside")


def test_zip_without_the_status_file_is_read(raw, prepare):
    write_matching(raw, TEN)
    write_zip(raw, "202401", {"DAT_ASCII_EURUSD_T_202401.csv": TEN_TEXT})
    assert prepare()[0] == 0


@pytest.mark.parametrize("change", [
    pytest.param(lambda line: line.rsplit(",", 1)[0], id="three columns"),
    pytest.param(lambda line: f"{line},0", id="five columns"),
])
def test_unexpected_column_count_fails(raw, staging, prepare, change):
    write_matching(raw, TEN)
    write_month(raw, "202401", [change(line) for line in minute_ticks(TEN)])
    assert_failed(prepare(), staging, f"{JANUARY_ZIP} cannot be read: expected 4 columns")


@pytest.mark.parametrize("line", [
    "20240110 050300000,1.1,1.2",
    "20240110 050300000,1.1,1.2,0,0",
    "20240110 050300000,,1.2,0",
    "20240110 050300000,1.1,,0",
    "20240110 050300000,1.1,bid,0",
    "20240110 0503000,1.1,1.2,0",
    "20240110 056000000,1.1,1.2,0",
    "20240110T050300000,1.1,1.2,0",
    ",1.1,1.2,0",
])
def test_unreadable_tick_fails(raw, staging, prepare, line):
    write_matching(raw, TEN)
    lines = minute_ticks(TEN)
    write_month(raw, "202401", [*lines[:3], line, *lines[4:]])
    assert_failed(prepare(), staging, f"{JANUARY_ZIP} cannot be read")


def test_empty_tick_file_fails(raw, staging, prepare):
    write_matching(raw, TEN)
    write_month(raw, "202401", [])
    assert_failed(prepare(), staging, f"{JANUARY_ZIP} cannot be read")


def test_ticks_outside_the_month_of_the_zip_fail(raw, staging, prepare):
    write_matching(raw, TEN)
    write_month(raw, "202401", minute_ticks(TEN) + minute_ticks(minutes("2024-02-01 05:00", 2)))
    assert_failed(prepare(), staging, f"{JANUARY_ZIP} has 2 ticks outside 2024-01")


@pytest.mark.parametrize(
    "ticks",
    [
        pytest.param([("1.2", "1.19"), ("1.1", "1.3"), ("1.2", "1.3")], id="open"),
        pytest.param([("1.2", "1.25"), ("1.3", "1.29"), ("1.2", "1.25")], id="high"),
        pytest.param([("1.2", "1.25"), ("1.1", "1.09"), ("1.2", "1.25")], id="low"),
        pytest.param([("1.2", "1.25"), ("1.1", "1.3"), ("1.2", "1.19")], id="close"),
    ],
)
def test_ask_below_bid_fails(raw, staging, prepare, ticks):
    crossed = [tick(TEN[3] + pd.Timedelta(seconds=second), *sides) for second, sides in enumerate(ticks)]
    bids = [bid for bid, _ in ticks]
    old_bid = f"{iso(TEN[3])},{bids[0]},{max(bids)},{min(bids)},{bids[-1]},1"
    write_old(raw, [*old_rows(TEN[:3]), old_bid, *old_rows(TEN[4:])])
    write_ticks(raw, minute_ticks(TEN[:3]) + crossed + minute_ticks(TEN[4:]))
    assert_failed(prepare(), staging, "1 rows with ask below bid, first 2024-01-10T10:03:00.000Z")


def test_ask_equal_to_bid_passes(raw, prepare):
    write_matching(raw, TEN)
    write_ticks(raw, [tick(time, *[price_text(price_points(time))] * 2) for time in TEN])
    assert prepare()[0] == 0


@pytest.mark.parametrize("price", ["0", "-1.1", "inf"])
@pytest.mark.parametrize("side", ["bid", "ask"])
def test_invalid_ohlc_range_fails(raw, staging, prepare, side, price):
    prices = {"bid": "1.1", "ask": "1.2", side: price}
    old_bid = ",".join([iso(TEN[3]), *[prices["bid"]] * 4, "1"])
    write_old(raw, [*old_rows(TEN[:3]), old_bid, *old_rows(TEN[4:])])
    write_ticks(raw, minute_ticks(TEN[:3]) + [tick(TEN[3], **prices)] + minute_ticks(TEN[4:]))
    assert_failed(prepare(), staging, f"1 {side} invalid OHLC rows, first 2024-01-10T10:03:00.000Z")


def test_days_aligned_to_the_same_minutes_fail(raw, staging, prepare):
    evening, morning = minutes("2024-01-10 03:00", 10), minutes("2024-01-10 05:00", 10)
    write_ticks(raw, minute_ticks(evening, 4) + minute_ticks(evening + morning, 3))
    write_old(raw, old_rows(evening + morning))
    assert_failed(prepare(), staging, "10 duplicate minutes, first 2024-01-10T03:00:00.000Z")


def new_york_minutes(first: str, last: str) -> list[pd.Timestamp]:
    start, end = (pd.Timestamp(text, tz="America/New_York").tz_convert("UTC") for text in (first, last))
    return pd.date_range(start, end, freq="min").tz_localize(None).tolist()


def write_around_gap(raw: Path, last_before: str, first_after: str) -> None:
    before = pd.Timestamp(last_before) - pd.Timedelta(minutes=5)
    after = pd.Timestamp(first_after) + pd.Timedelta(minutes=5)
    write_matching(raw, new_york_minutes(str(before), last_before) + new_york_minutes(first_after, str(after)))


def test_weekday_gap_fails_until_its_date_is_accepted(raw, staging, prepare):
    write_around_gap(raw, "2024-10-09 12:00", "2024-10-09 13:02")
    gap = "2024-10-09T16:01:00.000Z to 2024-10-09T17:01:00.000Z, 61 minutes"

    assert_failed(prepare(), staging, f"{gap} (not accepted)", "Gaps over 60 minutes on 2024-10-09")
    assert_failed(prepare("--accept_dates", "2024-10-08"), staging, f"{gap} (not accepted)")
    status, report = prepare("--accept_dates", "2024-10-09")

    assert status == 0
    assert f"{gap} (accepted)" in report
    assert "Accepted dates: 2024-10-09" in report


def test_every_utc_date_a_gap_touches_must_be_accepted(raw, staging, prepare):
    write_around_gap(raw, "2019-12-31 16:59", "2020-01-01 17:02")
    assert_failed(
        prepare("--accept_dates", "2020-01-01"),
        staging,
        "2019-12-31T22:00:00.000Z to 2020-01-01T22:01:00.000Z, 1442 minutes (not accepted)",
        "Gaps over 60 minutes on 2019-12-31",
    )
    assert prepare("--accept_dates", "2019-12-31,2020-01-01")[0] == 0


def test_gap_of_60_minutes_passes(raw, prepare):
    write_around_gap(raw, "2024-10-09 12:00", "2024-10-09 13:01")
    status, report = prepare()
    assert status == 0, report
    assert "Gaps over 60 minutes: 0" in report


def test_short_gaps_do_not_add_up(raw, prepare):
    times = new_york_minutes("2024-10-09 08:00", "2024-10-09 12:00")
    write_matching(raw, times[:50] + times[90:110] + times[150:])
    status, report = prepare()
    assert status == 0, report


@pytest.mark.parametrize(("last_before", "first_after"), [
    ("2024-10-09 16:44", "2024-10-09 18:15"),
    ("2024-01-10 16:44", "2024-01-10 18:15"),
])
def test_gap_filling_the_daily_break_passes_and_is_reported(raw, prepare, last_before, first_after):
    write_around_gap(raw, last_before, first_after)
    status, report = prepare()
    assert status == 0, report
    assert "90 minutes (daily break)" in report


@pytest.mark.parametrize(("last_before", "first_after"), [
    ("2024-10-09 16:43", "2024-10-09 18:15"),
    ("2024-10-09 16:44", "2024-10-09 18:16"),
])
def test_gap_reaching_outside_the_daily_break_fails(raw, staging, prepare, last_before, first_after):
    write_around_gap(raw, last_before, first_after)
    assert_failed(prepare(), staging, "91 minutes (not accepted)")


@pytest.mark.parametrize(("friday", "sunday"), [
    ("2024-01-12 16:59", "2024-01-14 17:00"),
    ("2024-07-12 16:30", "2024-07-14 17:30"),
    ("2024-03-08 16:59", "2024-03-10 17:00"),
    ("2024-11-01 16:59", "2024-11-03 17:00"),
])
def test_weekend_is_not_a_gap(raw, prepare, friday, sunday):
    write_around_gap(raw, friday, sunday)
    status, report = prepare()
    assert status == 0, report
    assert "Gaps over 60 minutes: 0" in report


def test_late_sunday_open_inside_the_daily_break_is_reported(raw, prepare):
    write_around_gap(raw, "2024-01-12 16:59", "2024-01-14 18:10")
    status, report = prepare()
    assert status == 0, report
    assert "2024-01-14T22:00:00.000Z to 2024-01-14T23:09:00.000Z, 70 minutes (daily break)" in report


def test_gap_inside_the_daily_break_on_both_sides_of_a_weekend_passes(raw, prepare):
    write_around_gap(raw, "2024-01-12 16:44", "2024-01-14 18:00")
    status, report = prepare()
    assert status == 0, report
    assert "75 minutes (daily break)" in report


def test_minutes_missing_around_a_weekend_count_as_one_gap(raw, staging, prepare):
    write_around_gap(raw, "2024-01-12 16:20", "2024-01-14 17:30")
    assert_failed(
        prepare(),
        staging,
        "2024-01-12T21:21:00.000Z to 2024-01-14T22:29:00.000Z, 69 minutes (not accepted)",
        "Gaps over 60 minutes on 2024-01-12, 2024-01-14",
    )


def test_friday_holiday_running_into_the_weekend_fails_until_accepted(raw, staging, prepare):
    write_around_gap(raw, "2020-12-31 16:59", "2021-01-03 17:00")
    assert_failed(
        prepare(),
        staging,
        "2020-12-31T22:00:00.000Z to 2021-01-01T21:59:00.000Z, 1440 minutes (not accepted)",
        "Gaps over 60 minutes on 2020-12-31 to 2021-01-01",
    )
    assert prepare("--accept_dates", "2020-12-31,2021-01-01")[0] == 0


def test_staged_file_loads_as_the_pair_without_its_ask_source(raw, staging, prepare, test_asset_cfg):
    write_ticks(raw, [tick(TEN[0], "1.11794", "1.11799"), tick(TEN[0], "1.11864", "1.11869")])
    write_old(raw, [f"{iso(TEN[0])},1.11794,1.11864,1.11794,1.11864,1"])
    assert prepare()[0] == 0

    data = load_data("EURUSD", test_asset_cfg, "1m", "max", data_dir=staging)

    assert len(data) == 1
    assert data.iloc[0].to_dict() == {
        "open": 1.11794, "high": 1.11864, "low": 1.11794, "close": 1.11864, "volume": 1,
        "ask_open": 1.11799, "ask_high": 1.11869, "ask_low": 1.11799, "ask_close": 1.11869,
    }


def test_existing_output_is_never_overwritten(raw, staging, prepare):
    write_matching(raw, TEN)
    assert prepare()[0] == 0
    (staging / STAGED).write_text("owner data")

    status, report = prepare()

    assert status != 0
    assert "already exists" in report
    assert "Rows: 10" in report
    assert (staging / STAGED).read_text() == "owner data"


def test_inputs_are_unchanged_after_passing_and_failing_runs(raw, prepare):
    write_matching(raw, TEN)
    write_exness(raw, exness_ticks(TEN, lambda time: 6))
    paths = [*raw.iterdir(), *(raw.parent / "exness").iterdir(), raw.parent / "old.csv"]
    before = [hashlib.sha256(path.read_bytes()).digest() for path in paths]
    assert prepare()[0] == 0
    assert prepare()[0] != 0
    assert [*raw.iterdir(), *(raw.parent / "exness").iterdir(), raw.parent / "old.csv"] == paths
    assert [hashlib.sha256(path.read_bytes()).digest() for path in paths] == before


@pytest.mark.parametrize("missing", ["--old", "--exness_raw"])
def test_old_file_and_exness_folder_are_required(raw, staging, missing):
    options = {"--raw": raw, "--staging": staging, "--old": raw, "--exness_raw": raw}
    given = [text for option, path in options.items() if option != missing for text in (option, str(path))]
    with pytest.raises(SystemExit):
        main(["fx_prices", "--pair", "EURUSD", *given])


def test_unknown_pair_is_rejected(raw, staging):
    folders = ["--raw", str(raw), "--staging", str(staging), "--old", "old.csv", "--exness_raw", str(raw)]
    with pytest.raises(SystemExit):
        main(["fx_prices", "--pair", "USDJPY", *folders])


@pytest.mark.parametrize("volume", ["-1", "", "inf"])
def test_invalid_old_volume_fails(raw, staging, prepare, volume):
    write_ticks(raw, minute_ticks(TEN))
    write_old(raw, [*old_rows(TEN[:3]), old_row(TEN[3], volume=volume), *old_rows(TEN[4:])])
    assert_failed(prepare(), staging, "1 old.csv invalid volume rows, first 2024-01-10T10:03:00.000Z")


def test_unsorted_old_file_fails(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN))
    write_old(raw, old_rows([*TEN[:3], TEN[4], TEN[3], *TEN[5:]]))
    assert_failed(prepare(), staging, "1 old.csv unsorted rows, first 2024-01-10T10:03:00.000Z")


THREE_DAYS = minutes("2024-01-09 00:00", 3 * 24 * 60)
HOLE = minutes("2024-01-10 10:00", 10)
SpreadPoints = Callable[[pd.Timestamp], int]


def spread_ticks(times: Iterable[pd.Timestamp], points: SpreadPoints) -> list[str]:
    return [
        tick(time, price_text(price_points(time)), price_text(price_points(time) + points(time))) for time in times
    ]


def except_at(time: pd.Timestamp, special: int, usual: SpreadPoints) -> SpreadPoints:
    return lambda other: special if other == time else usual(other)


def uneven(time: pd.Timestamp) -> int:
    return 23 if time.minute % 7 == 0 else 4


def write_three_days(
    raw: Path,
    histdata: SpreadPoints,
    exness: SpreadPoints,
    histdata_hole: Iterable[pd.Timestamp] = HOLE,
    exness_hole: Iterable[pd.Timestamp] = (),
) -> None:
    write_ticks(raw, spread_ticks([time for time in THREE_DAYS if time not in histdata_hole], histdata))
    write_exness(raw, exness_ticks([time for time in THREE_DAYS if time not in exness_hole], exness))
    write_old(raw, old_rows(THREE_DAYS))


def ask_points_and_source(staging: Path, time: pd.Timestamp) -> tuple[int, str]:
    (row,) = [row.split(",") for row in staged_rows(staging) if row.startswith(iso(time))]
    (ask,) = {round(float(price) * 100_000) for price in row[6:10]}
    return ask - price_points(time), row[10]


@pytest.mark.parametrize(("exness", "chosen", "spike"), [
    pytest.param(lambda time: uneven(time) * 2, "ratio", 20, id="ratio"),
    pytest.param(lambda time: uneven(time) + 6, "offset", 34, id="offset"),
])
def test_exness_spreads_are_scaled_the_way_with_the_lower_held_out_error_and_keep_spikes(
    raw, staging, prepare, exness, chosen, spike
):
    write_three_days(raw, uneven, except_at(HOLE[2], 40, exness))

    status, report = prepare()

    assert status == 0, report
    assert ask_points_and_source(staging, HOLE[1]) == (4, "exness")
    assert ask_points_and_source(staging, HOLE[2]) == (spike, "exness")
    assert ask_points_and_source(staging, THREE_DAYS[5]) == (4, "histdata")
    assert f"Exness spreads scaled by {chosen}" in report


def test_minutes_without_either_tick_source_get_the_typical_histdata_spread_of_their_slot(raw, staging, prepare):
    hole = [*HOLE, *minutes("2024-01-10 11:00", 5)]
    write_three_days(raw, lambda time: time.hour + 1, lambda time: 9, hole, hole)
    status, report = prepare()
    assert status == 0, report
    assert ask_points_and_source(staging, HOLE[0]) == (11, "typical")
    assert ask_points_and_source(staging, hole[-1]) == (12, "typical")


@pytest.mark.parametrize(("february_days", "typical"), [((1, 2, 5), 2), ((1, 2), 9)])
def test_slot_takes_the_level_of_its_month_or_of_all_months_when_its_month_has_too_few_minutes(
    raw, staging, prepare, february_days, typical
):
    january = [time for day in (29, 30, 31) for time in minutes(f"2024-01-{day} 15:00", 60)]
    february = [time for day in february_days for time in minutes(f"2024-02-{day:02} 15:00", 60)]
    hole = february[:1]
    write_ticks(raw, spread_ticks(
        january + february[1:], lambda time: (9 if time.month == 1 else 2) if time.minute < 15 else 4
    ))
    write_old(raw, old_rows(january + february))
    status, report = prepare("--accept_dates", "2024-01-29,2024-01-30,2024-01-31,2024-02-01,2024-02-02,2024-02-04,2024-02-05")
    assert status == 0, report
    assert ask_points_and_source(staging, hole[0]) == (typical, "typical")


def test_slot_with_too_few_minutes_in_all_months_takes_the_level_of_all_minutes(raw, staging, prepare):
    write_ticks(raw, minute_ticks(TEN[:9]))
    write_old(raw, old_rows(TEN))
    assert prepare()[0] == 0
    assert ask_points_and_source(staging, TEN[9]) == (5, "typical")


@pytest.mark.parametrize(("level", "spike"), [(0, 24), (1, 23)])
def test_tiny_exness_level_is_moved_instead_of_multiplied(raw, staging, prepare, level, spike):
    write_three_days(raw, lambda time: 20, except_at(HOLE[2], 4, lambda time: level))
    status, report = prepare()
    assert status == 0, report
    assert ask_points_and_source(staging, HOLE[1]) == (20, "exness")
    assert ask_points_and_source(staging, HOLE[2]) == (spike, "exness")
    assert "Exness minutes moved because their level is too small for a ratio: 10" in report


def test_zero_level_of_both_sources_gives_one_point(raw, staging, prepare):
    write_three_days(raw, lambda time: 0, lambda time: 0)
    status, report = prepare()
    assert status == 0, report
    assert ask_points_and_source(staging, HOLE[1]) == (1, "exness")


def test_exness_level_at_the_ratio_limit_is_multiplied(raw, staging, prepare):
    write_three_days(raw, lambda time: 12, except_at(HOLE[2], 8, lambda time: 4))
    assert prepare()[0] == 0
    assert ask_points_and_source(staging, HOLE[2]) == (24, "exness")


def test_moved_spread_never_falls_below_one_point(raw, staging, prepare):
    write_three_days(raw, uneven, except_at(HOLE[2], 1, lambda time: uneven(time) + 6))
    status, report = prepare()
    assert status == 0, report
    assert ask_points_and_source(staging, HOLE[2]) == (1, "exness")


def test_estimated_ask_bar_stays_valid_when_the_spread_changes_inside_the_minute(raw, staging, prepare):
    write_three_days(raw, lambda time: 10, lambda time: 10)
    changing = [("1.10000", "1.10050"), ("1.10010", "1.10015"), ("1.10002", "1.10004")]
    write_exness(raw, exness_ticks([time for time in THREE_DAYS if time != HOLE[0]], lambda time: 10) + [
        exness_tick(HOLE[0] + pd.Timedelta(seconds=second), *sides) for second, sides in enumerate(changing)
    ])
    old = old_rows(THREE_DAYS)
    old[THREE_DAYS.index(HOLE[0])] = f"{iso(HOLE[0])},1.10010,1.10010,1.10000,1.10002,1"
    write_old(raw, old)

    status, report = prepare()

    assert status == 0, report
    (row,) = [row for row in staged_rows(staging) if row.startswith(iso(HOLE[0]))]
    assert row.endswith(",1.1006,1.1006,1.10004,1.10004,exness")


def test_exness_spreads_without_held_out_hours_to_judge_their_scaling_fail(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 30)
    write_ticks(raw, minute_ticks(times[10:]))
    write_old(raw, old_rows(times))
    write_exness(raw, exness_ticks(times, lambda time: 6))
    assert_failed(prepare(), staging, "No held-out minutes to choose how Exness spreads are scaled")


def test_hidden_hours_do_not_count_towards_the_levels_that_estimate_them(raw, prepare):
    days = [f"2024-01-{day:02}" for day in (8, 9, 10, 11, 12, 15, 16, 17, 18, 19)]
    points = {time: 10 * number for number, day in enumerate(days, 1) for time in minutes(f"{day} 15:00", 60)}
    write_ticks(raw, spread_ticks(points, points.__getitem__))
    write_exness(raw, exness_ticks(points, lambda time: 2 * points[time]))
    write_old(raw, old_rows(points))
    status, report = prepare("--accept_dates", ",".join([*days, "2024-01-14"]))
    assert status == 0, report
    assert "Held-out hours: 1 of 10, seed 109" in report
    for estimate in ("offset", "typical"):
        assert re.search(rf"{estimate}: median (\d\.00), 95% \1, 99% \1, mean \1", report), report


def test_held_out_errors_are_reported_for_normal_hours_and_the_daily_break(raw, prepare):
    write_three_days(raw, uneven, lambda time: uneven(time) * 2)
    status, report = prepare()
    assert status == 0, report
    lines = report.splitlines()
    assert "Held-out hours: 7 of 71, seed 109" in lines
    for part in ("normal hours", "daily break"):
        (heading,) = [number for number, line in enumerate(lines) if line.startswith(f"  {part}, ")]
        assert lines[heading + 1] == "    ratio: median 0.00, 95% 0.00, 99% 0.00, mean 0.00"
        assert [line.split(":")[0].strip() for line in lines[heading + 1:heading + 4]] == ["ratio", "offset", "typical"]


def test_minutes_per_ask_source_are_reported_per_year_and_month(raw, prepare):
    write_three_days(raw, uneven, lambda time: uneven(time) * 2, exness_hole=HOLE[:4])
    status, report = prepare()
    assert status == 0, report
    for period in ("all", "2024", "2024-01"):
        assert f"  {period}: 4310 histdata, 6 exness, 4 typical" in report.splitlines()


def test_exness_ticks_are_sorted_and_duplicates_dropped_and_both_counted(raw, prepare):
    write_matching(raw, TEN)
    lines = exness_ticks(TEN, lambda time: 6)
    write_exness(raw, [lines[1], lines[0], *lines[2:], lines[4]])
    status, report = prepare()
    assert status == 0, report
    assert "Exness 2024-01: 11 ticks, 2 out of order, 1 duplicates dropped, 10 minutes" in report


def test_exness_ticks_outside_the_range_of_the_old_file_are_dropped_and_counted(raw, prepare):
    write_matching(raw, TEN)
    write_exness(raw, exness_ticks(minutes("2024-01-10 09:58", 5) + minutes("2024-06-10 10:00", 4), lambda time: 6))
    status, report = prepare()
    assert status == 0, report
    assert "Exness ticks outside the range of old.csv dropped: 6" in report


@pytest.mark.parametrize("hours", [-1, 1, 12])
def test_exness_month_whose_best_hour_shift_is_not_zero_fails(raw, staging, prepare, hours):
    times = minutes("2024-01-09 05:00", 1200)
    write_matching(raw, times)
    write_exness(raw, [
        exness_tick(time + pd.Timedelta(hours=hours), price_text(price_points(time)), price_text(price_points(time) + 6))
        for time in times
    ])
    assert_failed(prepare(), staging, f"Exness 2024-01: best hour shift is {-hours}, not 0")


def test_exness_month_as_close_to_the_old_file_at_other_shifts_fails(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 180)
    bids = ["1.1" if time.minute == 0 else price_text(price_points(time)) for time in times]
    write_ticks(raw, [tick(time, bid, "1.3") for time, bid in zip(times, bids)])
    write_old(raw, [f"{iso(time)},{bid},{bid},{bid},{bid},1" for time, bid in zip(times, bids)])
    write_exness(raw, [exness_tick(time, "1.1", "1.2") for time in (times[0], times[60])])
    assert_failed(prepare(), staging, "Exness 2024-01: best hour shift is -1, 0, 1, 2, not 0")


def test_exness_ask_below_bid_on_a_tick_fails_even_inside_a_valid_minute(raw, staging, prepare):
    write_matching(raw, TEN)
    crossed = exness_tick(TEN[0] + pd.Timedelta(seconds=1), "1.10005", "1.10004")
    write_exness(raw, [*exness_ticks(TEN, lambda time: 6), crossed])
    assert_failed(prepare(), staging, "Exness_EURUSD_2024.zip has 1 ticks with ask below bid")


@pytest.mark.parametrize("line", [
    exness_tick(TEN[0], "1.1", "1.2").replace("EURUSD", "GBPUSD"),
    exness_tick(TEN[0], "1.1", "1.2").replace("exness", "other"),
    exness_tick(TEN[0], "1.1", "1.2").replace("Z", ""),
    exness_tick(TEN[0], "1.1", "1.2").replace("2024-01-10 ", "2024-01-10T"),
    exness_tick(TEN[0], "", "1.2"),
    exness_tick(TEN[0], "bid", "1.2"),
    exness_tick(TEN[0], "0", "1.2"),
    exness_tick(TEN[0], "1.1", "inf"),
    exness_tick(TEN[0], "1.1", "1.2").rsplit(",", 1)[0],
    exness_tick(TEN[0], "1.1", "1.2") + ",1",
    exness_tick("2023-12-31 23:59:59.999", "1.1", "1.2"),
    exness_tick("2025-01-01", "1.1", "1.2"),
])
def test_unreadable_exness_tick_fails(raw, staging, prepare, line):
    write_matching(raw, TEN)
    write_exness(raw, [*exness_ticks(TEN, lambda time: 6), line])
    assert_failed(prepare(), staging, "Exness_EURUSD_2024.zip cannot be read")


def test_unexpected_exness_header_fails(raw, staging, prepare):
    write_matching(raw, TEN)
    write_exness(raw, exness_ticks(TEN, lambda time: 6), header="Exness,Symbol,Timestamp,Ask,Bid")
    assert_failed(prepare(), staging, "Exness_EURUSD_2024.zip cannot be read: unexpected header")


@pytest.mark.parametrize("damage", [
    pytest.param(lambda content: b"not a zip", id="not a zip"),
    pytest.param(corrupted, id="corrupted"),
])
def test_unreadable_exness_zip_fails(raw, staging, prepare, damage):
    write_matching(raw, TEN)
    path = write_exness(raw, exness_ticks(TEN, lambda time: 6))
    path.write_bytes(damage(path.read_bytes()))
    assert_failed(prepare(), staging, "Exness_EURUSD_2024.zip cannot be read")


@pytest.mark.parametrize("members", [
    {},
    {"Exness_EURUSD_2023.csv": EXNESS_HEADER},
    {"Exness_EURUSD_2024.csv": EXNESS_HEADER, "other.txt": ""},
])
def test_wrong_exness_member_names_fail(raw, staging, prepare, members):
    write_matching(raw, TEN)
    write_exness_zip(raw, "Exness_EURUSD_2024.zip", members)
    assert_failed(prepare(), staging, "Exness_EURUSD_2024.zip cannot be read: unexpected files inside")


@pytest.mark.parametrize("name", ["Exness_EURUSD_2024 (1).zip", "Exness_EURUSD_202401.zip"])
def test_other_exness_zip_names_for_the_pair_fail(raw, staging, prepare, name):
    write_matching(raw, TEN)
    write_exness(raw, exness_ticks(TEN, lambda time: 6))
    write_exness_zip(raw, name, {})
    assert_failed(prepare(), staging, f"{name} is not named Exness_EURUSD_YYYY.zip")


def test_year_of_the_old_file_without_an_exness_zip_fails(raw, staging, prepare):
    write_matching(raw, TEN)
    write_exness_zip(raw, "Exness_GBPUSD_2024.zip", {})
    assert_failed(prepare(), staging, "No EURUSD Exness zip for 2024")
