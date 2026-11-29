from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from tester_framework.data import load_data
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


@pytest.mark.parametrize(
    "ask",
    [
        pytest.param("1.11793,1.1187,1.11792,1.1187", id="open"),
        pytest.param("1.11799,1.11863,1.11797,1.11863", id="high"),
        pytest.param("1.11799,1.11869,1.11791,1.11868", id="low"),
        pytest.param("1.118,1.1187,1.118,1.11862", id="close"),
    ],
)
def test_ask_below_bid_fails(raw, staging, prepare, ask):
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


def new_york_minutes(first: str, last: str) -> list[str]:
    start, end = (pd.Timestamp(text, tz="America/New_York").tz_convert("UTC") for text in (first, last))
    return minutes(start.strftime("%Y-%m-%d %H:%M"), int((end - start) / pd.Timedelta(minutes=1)) + 1)


def write_around_gap(raw: Path, last_before: str, first_after: str) -> None:
    before = pd.Timestamp(last_before) - pd.Timedelta(minutes=5)
    after = pd.Timestamp(first_after) + pd.Timedelta(minutes=5)
    write_sides(raw, new_york_minutes(str(before), last_before) + new_york_minutes(first_after, str(after)))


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
    write_sides(raw, times[:50] + times[90:110] + times[150:])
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


def test_filler_does_not_hide_a_gap(raw, staging, prepare):
    times = new_york_minutes("2024-10-09 08:00", "2024-10-09 12:00")
    for side, prices in (("bid", BID), ("ask", ASK)):
        write_side(raw, side, rows(times[:50], prices) + rows(times[50:120], prices, "0") + rows(times[120:], prices))
    assert_failed(prepare(), staging, "70 minutes (not accepted)")


def test_one_sided_minutes_form_a_gap(raw, staging, prepare):
    times = new_york_minutes("2024-10-08 20:00", "2024-10-09 19:59")
    write_sides(raw, times, times[:600] + times[661:])
    assert_failed(prepare(), staging, "61 minutes (not accepted)")


@pytest.fixture
def old_file(tmp_path) -> Path:
    return tmp_path / "old.csv"


def write_old(old_file: Path, lines: list[str]) -> None:
    old_file.write_text("\n".join([HEADER, *lines]) + "\n")


def test_comparison_counts_matching_differing_and_one_sided_minutes(raw, staging, old_file, prepare):
    write_sides(raw, TEN[:9])
    old = rows(TEN[1:], BID, "9")
    old[2] = rows([TEN[3]], BID.replace("1.11863", "1.11843"))[0]
    old[3] = rows([TEN[4]], BID.replace("1.11864", "1.11869"))[0]
    write_old(old_file, old)

    status, report = prepare("--old", str(old_file))

    assert status == 0, report
    assert "Comparison with old.csv: 6 matching, 2 differing, 1 only in the fresh bid, 1 only in the old file" in report
    assert "Largest difference 0.0002, first differing minute 2024-01-10T10:03:00.000Z" in report
    assert (staging / STAGED).exists()


@pytest.mark.parametrize("column", [0, 1, 2, 3])
def test_difference_in_any_bid_price_is_counted(raw, old_file, prepare, column):
    prices = ["1.1", "1.3", "1.05", "1.2"]
    write_side(raw, "bid", rows(TEN, ",".join(prices)))
    write_side(raw, "ask", rows(TEN, "1.2,1.4,1.15,1.3"))
    prices[column] = {0: "1.11", 1: "1.31", 2: "1.04", 3: "1.21"}[column]
    write_old(old_file, rows(TEN, ",".join(prices)))
    assert "0 matching, 10 differing" in prepare("--old", str(old_file))[1]


def test_comparison_ignores_filler_in_either_file(raw, old_file, prepare):
    write_side(raw, "bid", rows(TEN[:8], BID) + rows(TEN[8:], BID, "0"))
    write_side(raw, "ask", rows(TEN, ASK))
    write_old(old_file, rows(TEN[:2], BID, "0") + rows(TEN[2:], BID))
    report = prepare("--old", str(old_file))[1]
    assert "6 matching, 0 differing, 2 only in the fresh bid, 2 only in the old file" in report
    assert "Largest difference" not in report


def test_comparison_uses_bid_minutes_the_ask_side_lacks(raw, old_file, prepare):
    write_sides(raw, TEN, TEN[:8])
    write_old(old_file, rows(TEN, BID))
    assert "10 matching, 0 differing, 0 only" in prepare("--old", str(old_file))[1]


def test_comparison_is_reported_when_validation_fails(raw, staging, old_file, prepare):
    write_sides(raw, TEN[:5], TEN[5:])
    write_old(old_file, rows(TEN[:5], BID))
    assert_failed(prepare("--old", str(old_file)), staging, "No minute has volume on both sides", "5 matching")


def test_unreadable_old_file_fails(raw, staging, old_file, prepare):
    write_sides(raw, TEN)
    assert_failed(prepare("--old", str(old_file)), staging, "old.csv cannot be read")


def test_staged_file_loads_as_the_pair_with_bid_and_ask_prices(raw, staging, prepare, test_asset_cfg):
    write_sides(raw, TEN)
    assert prepare()[0] == 0

    data = load_data("EURUSD", test_asset_cfg, "1m", "max", data_dir=staging)

    assert len(data) == 10
    assert data.iloc[0].to_dict() == {
        "open": 1.11794, "high": 1.11864, "low": 1.11792, "close": 1.11863, "volume": 2.5,
        "ask_open": 1.11799, "ask_high": 1.11869, "ask_low": 1.11797, "ask_close": 1.11868,
    }


def test_existing_output_is_never_overwritten(raw, staging, prepare):
    write_sides(raw, TEN)
    assert prepare()[0] == 0
    (staging / STAGED).write_text("owner data")

    status, report = prepare()

    assert status != 0
    assert "already exists" in report
    assert "Rows: 10" in report
    assert (staging / STAGED).read_text() == "owner data"


def test_inputs_are_unchanged_after_passing_and_failing_runs(raw, old_file, prepare):
    write_sides(raw, TEN)
    write_old(old_file, rows(TEN, ASK))
    paths = [*raw.iterdir(), old_file]
    before = [hashlib.sha256(path.read_bytes()).digest() for path in paths]
    assert prepare("--old", str(old_file))[0] == 0
    assert prepare("--old", str(old_file))[0] != 0
    assert [*raw.iterdir(), old_file] == paths
    assert [hashlib.sha256(path.read_bytes()).digest() for path in paths] == before


def test_unknown_pair_is_rejected(raw, staging):
    with pytest.raises(SystemExit):
        main(["fx_prices", "--pair", "USDJPY", "--raw", str(raw), "--staging", str(staging)])
