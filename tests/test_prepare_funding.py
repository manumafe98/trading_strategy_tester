from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from tests.test_prepare_data import FEBRUARY_ROWS, assert_failed, february, file_hashes, write_checksum
from tests.test_prepare_data import write_month as write_price_month
from tester_framework.data import load_data
from tools.prepare_data import main

HEADER = "calc_time,funding_interval_hours,last_funding_rate"
HOUR_MS = 3_600_000
FEBRUARY_MS = 1_580_515_200_000
MARCH_MS = 1_583_020_800_000
OUTPUT = "crypto/BTCUSDT/funding/BTCUSDT-2020-02-01-2020-02-02-FUNDING.csv"


def record(time: int, rate: str = "0.00010000") -> str:
    return f"{time},8,{rate}"


def two_days() -> list[str]:
    return [record(FEBRUARY_MS + hour * HOUR_MS) for hour in range(0, 48, 8)]


def write_month(raw: Path, month: str, lines: list[str]) -> Path:
    raw.mkdir(exist_ok=True)
    zip_path = raw / f"BTCUSDT-fundingRate-{month}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"BTCUSDT-fundingRate-{month}.csv", "\n".join([HEADER, *lines]) + "\n")
    write_checksum(zip_path)
    return zip_path


@pytest.fixture
def raw(tmp_path) -> Path:
    return tmp_path / "raw"


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "staging"


@pytest.fixture
def prepare(raw, staging, capsys):
    def run() -> tuple[int, str]:
        status = main(["btcusdt_funding", "--raw", str(raw), "--staging", str(staging)])
        return status, capsys.readouterr().out

    return run


def test_months_merge_in_time_order_into_one_funding_csv(raw, staging, prepare):
    write_month(raw, "2020-03", [record(MARCH_MS, "8.4E-7"), record(MARCH_MS + 8 * HOUR_MS, "-0.00012359")])
    write_month(raw, "2020-02", [record(MARCH_MS - 8 * HOUR_MS, "0.00074991")])

    status, report = prepare()

    assert status == 0, report
    output = staging / "crypto/BTCUSDT/funding/BTCUSDT-2020-02-29-2020-03-01-FUNDING.csv"
    assert output.read_text().splitlines() == [
        "timestamp,rate",
        "2020-02-29T16:00:00.000Z,0.00074991",
        "2020-03-01T00:00:00.000Z,8.4e-07",
        "2020-03-01T08:00:00.000Z,-0.00012359",
    ]


def staged_times(staging: Path) -> list[str]:
    return [line.split(",")[0] for line in (staging / OUTPUT).read_text().splitlines()[1:]]


@pytest.mark.parametrize("late_ms", [1, 17, 59_999])
def test_time_off_a_whole_minute_is_rounded_down_and_counted(raw, staging, prepare, late_ms):
    lines = two_days()
    lines[1] = record(FEBRUARY_MS + 8 * HOUR_MS + late_ms)
    write_month(raw, "2020-02", lines)

    status, report = prepare()

    assert status == 0, report
    assert staged_times(staging)[1] == "2020-02-01T08:00:00.000Z"
    assert "Times rounded down to the minute: 1" in report


def test_whole_minute_times_off_the_eight_hour_schedule_are_kept_as_recorded(raw, staging, prepare):
    lines = two_days()
    lines[1:2] = [record(FEBRUARY_MS + 8 * HOUR_MS + 60_000), record(FEBRUARY_MS + 12 * HOUR_MS)]
    write_month(raw, "2020-02", lines)

    status, report = prepare()

    assert status == 0, report
    assert staged_times(staging)[1:3] == ["2020-02-01T08:01:00.000Z", "2020-02-01T12:00:00.000Z"]
    assert "Times rounded down to the minute: 0" in report


def test_report_gives_row_count_and_range(raw, prepare):
    write_month(raw, "2020-02", two_days())

    status, report = prepare()

    assert status == 0
    assert "Verified files: 1" in report
    assert "Rows: 6" in report
    assert "Range: 2020-02-01T00:00:00.000Z to 2020-02-02T16:00:00.000Z" in report


def test_steps_of_eight_hours_between_rounded_times_are_not_reported_as_longer(raw, prepare):
    lines = two_days()
    lines[1] = record(FEBRUARY_MS + 8 * HOUR_MS + 14)
    write_month(raw, "2020-02", lines)

    status, report = prepare()

    assert status == 0
    assert "Steps longer than 8 hours: 0" in report


def test_every_step_longer_than_eight_hours_is_listed_without_failing(raw, prepare):
    write_month(raw, "2020-02", [
        record(FEBRUARY_MS),
        record(FEBRUARY_MS + 8 * HOUR_MS),
        record(FEBRUARY_MS + 16 * HOUR_MS + 60_000),
        record(MARCH_MS - 8 * HOUR_MS),
    ])
    write_month(raw, "2020-03", [record(MARCH_MS + 16 * HOUR_MS)])

    status, report = prepare()

    assert status == 0
    assert "Steps longer than 8 hours: 3" in report
    assert "2020-02-01T08:00:00.000Z to 2020-02-01T16:01:00.000Z, 481 minutes" in report
    assert "2020-02-01T16:01:00.000Z to 2020-02-29T16:00:00.000Z, 40319 minutes" in report
    assert "2020-02-29T16:00:00.000Z to 2020-03-01T16:00:00.000Z, 1440 minutes" in report


def test_duplicate_records_fail(raw, staging, prepare):
    lines = two_days()
    write_month(raw, "2020-02", [*lines, lines[-1]])
    assert_failed(prepare(), staging, "1 duplicate minutes, first 2020-02-02T16:00:00.000Z")


def test_records_rounding_down_to_the_same_minute_fail(raw, staging, prepare):
    lines = two_days()
    write_month(raw, "2020-02", [lines[0], record(FEBRUARY_MS + 9), *lines[1:]])
    assert_failed(prepare(), staging, "1 duplicate minutes, first 2020-02-01T00:00:00.000Z")


def test_unsorted_records_fail(raw, staging, prepare):
    lines = two_days()
    lines[3], lines[4] = lines[4], lines[3]
    write_month(raw, "2020-02", lines)
    assert_failed(prepare(), staging, "1 unsorted rows, first 2020-02-02T00:00:00.000Z")


@pytest.mark.parametrize("rate", ["", "inf"])
def test_invalid_rate_fails(raw, staging, prepare, rate):
    lines = two_days()
    lines[2] = record(FEBRUARY_MS + 16 * HOUR_MS, rate)
    write_month(raw, "2020-02", lines)
    assert_failed(prepare(), staging, "1 invalid rates, first 2020-02-01T16:00:00.000Z")


def test_text_in_a_rate_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [*two_days(), record(FEBRUARY_MS + 48 * HOUR_MS, "abc")])
    assert_failed(prepare(), staging, "BTCUSDT-fundingRate-2020-02.zip cannot be read")


def test_unexpected_columns_fail(raw, staging, prepare):
    write_month(raw, "2020-02", [f"{line},1" for line in two_days()])
    assert_failed(prepare(), staging, "cannot be read: expected 3 columns, found 4")


def test_calc_time_in_another_month_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [*two_days(), record(MARCH_MS)])
    assert_failed(prepare(), staging, "1 calc_time values outside 2020-02 in milliseconds", "Rows: 6")


def test_calc_time_in_microseconds_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [record(FEBRUARY_MS * 1000)])
    assert_failed(prepare(), staging, "1 calc_time values outside 2020-02 in milliseconds", "Rows: 0")


def test_checksum_mismatch_fails(raw, staging, prepare):
    zip_path = write_month(raw, "2020-02", two_days())
    write_month(raw, "2020-03", [record(MARCH_MS)])
    zip_path.with_name(f"{zip_path.name}.CHECKSUM").write_text(f"{'0' * 64}  {zip_path.name}\n")
    assert_failed(prepare(), staging, "BTCUSDT-fundingRate-2020-02.zip does not match its checksum", "Rows: 1")


def test_folder_without_funding_zips_fails(raw, staging, prepare):
    write_price_month(raw, "2020-02", february())
    assert_failed(prepare(), staging, "No BTCUSDT-fundingRate-YYYY-MM.zip files")


def test_existing_output_is_never_overwritten(raw, staging, prepare):
    write_month(raw, "2020-02", two_days())
    assert prepare()[0] == 0
    (staging / OUTPUT).write_text("owner data")

    status, report = prepare()

    assert status != 0
    assert "already exists" in report
    assert "Rows: 6" in report
    assert (staging / OUTPUT).read_text() == "owner data"
    assert [path for path in staging.rglob("*") if path.is_file()] == [staging / OUTPUT]


def test_inputs_are_unchanged_after_passing_and_failing_runs(raw, prepare):
    write_month(raw, "2020-02", two_days())
    before = file_hashes(raw)
    assert prepare()[0] == 0
    assert prepare()[0] != 0
    assert file_hashes(raw) == before


def test_prices_and_funding_prepared_from_one_raw_folder_load_as_one_price_csv(raw, staging, prepare, test_asset_cfg):
    write_price_month(raw, "2020-02", february())
    write_month(raw, "2020-02", two_days())
    assert main(["btcusdt_prices", "--raw", str(raw), "--staging", str(staging)]) == 0
    assert prepare()[0] == 0

    assert len(load_data("BTCUSDT", test_asset_cfg, "1m", "max", data_dir=staging)) == FEBRUARY_ROWS
