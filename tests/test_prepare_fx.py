from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from tester_framework.data import load_local_data
from tools.prepare_data import main

HEADER = "timestamp,open,high,low,close,volume"
BID = "1.11794,1.11864,1.11792,1.11863"
ASK = "1.11799,1.11869,1.11797,1.11868"
STAGED = "forex/EURUSD/EURUSD-2024-01-10-2024-01-10-BID-ASK-OHLC-1M.csv"


def minutes(start: str, count: int) -> list[str]:
    times = pd.date_range(f"{start}:00", periods=count, freq="min")
    return [time.strftime("%Y-%m-%dT%H:%M:00.000Z") for time in times]


def rows(times: list[str], prices: str, volume: str = "2.5") -> list[str]:
    return [f"{time},{prices},{volume}" for time in times]


def write_side(raw: Path, side: str, lines: list[str], header: str = HEADER) -> Path:
    raw.mkdir(exist_ok=True)
    path = raw / f"eurusd-m1-{side}-2024.csv"
    path.write_text("\n".join([header, *lines]) + "\n")
    return path


def write_sides(raw: Path, bid_times: list[str], ask_times: list[str] | None = None) -> None:
    write_side(raw, "bid", rows(bid_times, BID))
    write_side(raw, "ask", rows(bid_times if ask_times is None else ask_times, ASK))


@pytest.fixture
def raw(tmp_path) -> Path:
    return tmp_path / "raw"


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "staging"


@pytest.fixture
def prepare(raw, staging, capsys):
    def run(*extra: str) -> tuple[int, str]:
        status = main(["fx_prices", "--pair", "EURUSD", "--raw", str(raw), "--staging", str(staging), *extra])
        return status, capsys.readouterr().out

    return run


def assert_failed(result: tuple[int, str], staging: Path, *messages: str) -> None:
    status, report = result
    assert status != 0
    for message in messages:
        assert message in report
    assert not staging.exists()


def test_bid_and_ask_merge_into_one_file_with_bid_unprefixed(raw, staging, prepare):
    write_side(raw, "bid", ["2024-01-10T10:00:00.000Z,1.1,1.3,1.05,1.2,7.25", "2024-01-10T10:01:00.000Z,1.2,1.2,1.2,1.2,3"])
    write_side(raw, "ask", ["2024-01-10T10:00:00.000Z,1.15,1.4,1.1,1.25,9", "2024-01-10T10:01:00.000Z,1.2,1.3,1.2,1.2,4"])

    status, report = prepare()

    assert status == 0, report
    assert (staging / STAGED).read_text().splitlines() == [
        "timestamp,open,high,low,close,volume,ask_open,ask_high,ask_low,ask_close",
        "2024-01-10T10:00:00.000Z,1.1,1.3,1.05,1.2,7.25,1.15,1.4,1.1,1.25",
        "2024-01-10T10:01:00.000Z,1.2,1.2,1.2,1.2,3.0,1.2,1.3,1.2,1.2",
    ]
    assert "Rows: 2" in report
    assert "Range: 2024-01-10T10:00:00.000Z to 2024-01-10T10:01:00.000Z" in report


def staged_times(staging: Path) -> list[str]:
    return [line.split(",")[0] for line in (staging / STAGED).read_text().splitlines()[1:]]


def test_filler_on_either_side_is_dropped_and_counted_per_day(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 40)
    bid = rows(times, BID)
    ask = rows(times, ASK)
    for index in (3, 4):
        bid[index] = rows([times[index]], BID, "0")[0]
        ask[index] = rows([times[index]], ASK, "0")[0]
    bid[5] = rows([times[5]], BID, "0")[0]
    write_side(raw, "bid", bid)
    write_side(raw, "ask", ask)

    status, report = prepare()

    assert status == 0, report
    assert staged_times(staging) == times[:3] + times[6:]
    assert "Dropped minutes: 3" in report
    assert "2024-01-10: 0 on bid only, 1 on ask only, 2 zero-volume" in report


def test_one_sided_minutes_are_dropped_and_counted_per_day(raw, staging, prepare):
    first_day = minutes("2024-01-10 23:30", 30)
    times = first_day + minutes("2024-01-11 00:00", 30)
    write_sides(raw, times[:2] + times[3:], [time for time in times if time not in (times[7], times[8], times[40])])

    status, report = prepare()

    assert status == 0, report
    assert "Dropped minutes: 4" in report
    assert "2024-01-10: 2 on bid only, 1 on ask only, 0 zero-volume" in report
    assert "2024-01-11: 1 on bid only, 0 on ask only, 0 zero-volume" in report
    assert "Rows: 56" in report


@pytest.mark.parametrize(("traded", "one_sided"), [(600, 31), (599, 30)])
def test_day_over_both_one_sided_limits_fails(raw, staging, prepare, traded, one_sided):
    times = minutes("2024-01-10 10:00", traded)
    write_sides(raw, times, times[:-one_sided])
    assert_failed(prepare(), staging, "Too many one-sided minutes on 2024-01-10")


@pytest.mark.parametrize(("traded", "one_sided"), [(600, 30), (300, 29), (40, 29)])
def test_day_within_either_one_sided_limit_passes(raw, prepare, traded, one_sided):
    times = minutes("2024-01-10 10:00", traded)
    write_sides(raw, times[one_sided:], times)
    status, report = prepare()
    assert status == 0, report


def test_one_sided_minutes_on_both_sides_of_a_day_add_up(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 100)
    write_sides(raw, times[15:], times[:-15])
    assert_failed(prepare(), staging, "Too many one-sided minutes on 2024-01-10")


def test_zero_volume_minutes_do_not_raise_the_one_sided_limit(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 800)
    filler = rows(times[500:], BID, "0")
    write_side(raw, "bid", rows(times[:500], BID) + filler)
    write_side(raw, "ask", rows(times[:470], ASK))
    assert_failed(prepare(), staging, "Too many one-sided minutes on 2024-01-10")


def test_sides_without_a_shared_minute_fail(raw, staging, prepare):
    times = minutes("2024-01-10 10:00", 20)
    write_sides(raw, times[:10], times[10:])
    assert_failed(prepare(), staging, "No minute has volume on both sides", "2024-01-10: 10 on bid only, 10 on ask only")


def test_day_missing_from_one_side_fails(raw, staging, prepare):
    day = minutes("2024-01-10 10:00", 60)
    write_sides(raw, day + minutes("2024-01-11 10:00", 60), day)
    assert_failed(prepare(), staging, "Too many one-sided minutes on 2024-01-11")


TEN = minutes("2024-01-10 10:00", 10)


def write_changed_side(raw: Path, side: str, change) -> None:
    write_sides(raw, TEN)
    lines = rows(TEN, BID if side == "bid" else ASK)
    write_side(raw, side, change(lines))


@pytest.mark.parametrize("side", ["bid", "ask"])
def test_duplicate_minutes_fail(raw, staging, prepare, side):
    write_changed_side(raw, side, lambda lines: [*lines[:4], lines[3], *lines[4:]])
    assert_failed(prepare(), staging, f"1 {side} duplicate minutes, first 2024-01-10T10:03:00.000Z")


@pytest.mark.parametrize("side", ["bid", "ask"])
def test_unsorted_rows_fail(raw, staging, prepare, side):
    write_changed_side(raw, side, lambda lines: [*lines[:3], lines[4], lines[3], *lines[5:]])
    assert_failed(prepare(), staging, f"1 {side} unsorted rows, first 2024-01-10T10:03:00.000Z")


@pytest.mark.parametrize("side", ["bid", "ask"])
def test_rows_off_a_whole_minute_fail(raw, staging, prepare, side):
    write_changed_side(raw, side, lambda lines: [*lines[:3], lines[3].replace(":00.000Z", ":30.000Z"), *lines[4:]])
    assert_failed(prepare(), staging, f"1 {side} rows off a whole minute, first 2024-01-10T10:03:30.000Z")


@pytest.mark.parametrize("prices", [
    "1.1,1.09,1.08,1.09",
    "1.1,1.2,1.15,1.2",
    "1.1,1.2,1.0,1.3",
    "1.1,1.2,1.0,0.9",
    "1.1,,1.0,1.1",
    "0,1.2,0,1.1",
])
@pytest.mark.parametrize("side", ["bid", "ask"])
def test_invalid_ohlc_range_fails(raw, staging, prepare, side, prices):
    write_changed_side(raw, side, lambda lines: [*lines[:3], *rows([TEN[3]], prices), *lines[4:]])
    assert_failed(prepare(), staging, f"1 {side} invalid OHLC rows, first 2024-01-10T10:03:00.000Z")


@pytest.mark.parametrize("volume", ["-1", "", "inf"])
@pytest.mark.parametrize("side", ["bid", "ask"])
def test_invalid_volume_fails(raw, staging, prepare, side, volume):
    write_changed_side(raw, side, lambda lines: [*lines[:3], *rows([TEN[3]], BID, volume), *lines[4:]])
    assert_failed(prepare(), staging, f"1 {side} invalid volume rows, first 2024-01-10T10:03:00.000Z")


@pytest.mark.parametrize("ask", ["1.1179,1.1187,1.1179,1.1187", "1.118,1.1187,1.118,1.11862"])
def test_ask_below_bid_at_open_or_close_fails(raw, staging, prepare, ask):
    write_changed_side(raw, "ask", lambda lines: [*lines[:3], *rows([TEN[3]], ask), *lines[4:]])
    assert_failed(prepare(), staging, "1 rows with ask below bid, first 2024-01-10T10:03:00.000Z")


def test_ask_equal_to_bid_passes(raw, prepare):
    write_changed_side(raw, "ask", lambda lines: rows(TEN, BID))
    assert prepare()[0] == 0


@pytest.mark.parametrize("timestamp", ["1704880800000", "2024-01-10T10:00:00+01:00", "2024-01-10 10:00:00", ""])
def test_timestamps_other_than_iso_utc_fail(raw, staging, prepare, timestamp):
    write_changed_side(raw, "ask", lambda lines: rows([timestamp], ASK))
    assert_failed(prepare(), staging, "eurusd-m1-ask-2024.csv cannot be read")


@pytest.mark.parametrize("header", ["timestamp,open,high,low,close", "timestamp,open,low,high,close,volume"])
def test_unexpected_header_fails(raw, staging, prepare, header):
    write_sides(raw, TEN)
    write_side(raw, "ask", rows(TEN, ASK), header=header)
    assert_failed(prepare(), staging, "eurusd-m1-ask-2024.csv cannot be read")


def test_empty_file_fails_with_the_other_side_still_read(raw, staging, prepare):
    write_sides(raw, TEN)
    (raw / "eurusd-m1-bid-2024.csv").write_text("")
    (raw / "eurusd-m1-ask-2024.csv").write_text("nothing\n")
    assert_failed(
        prepare(), staging, "eurusd-m1-bid-2024.csv cannot be read", "eurusd-m1-ask-2024.csv cannot be read"
    )


def test_missing_side_fails(raw, staging, prepare):
    write_side(raw, "bid", rows(TEN, BID))
    assert_failed(prepare(), staging, "Expected 1 eurusd-m1-ask-*.csv file", "found 0")


def test_two_downloads_of_one_side_fail(raw, staging, prepare):
    write_sides(raw, TEN)
    (raw / "eurusd-m1-ask-2023.csv").write_text(HEADER + "\n")
    assert_failed(prepare(), staging, "Expected 1 eurusd-m1-ask-*.csv file", "found 2")
