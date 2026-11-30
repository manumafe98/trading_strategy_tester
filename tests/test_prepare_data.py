from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from tester_framework.data import load_data
from tools.prepare_data import main

HEADER = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"
MINUTE_MS = 60_000
FEBRUARY_MS = 1_580_515_200_000
MARCH_MS = 1_583_020_800_000
JANUARY_ROWS = 44_640
FEBRUARY_ROWS = 41_760
MARCH_ROWS = 44_640


def kline(open_time: int, prices: str = "100.10,100.30,99.9,100", volume: str = "1.5") -> str:
    return f"{open_time},{prices},{volume},{open_time + MINUTE_MS - 1},150.2,3,0.5,50.1,0"


def month_klines(start: int, rows: int) -> list[str]:
    return [kline(start + minute * MINUTE_MS) for minute in range(rows)]


def write_checksum(zip_path: Path) -> None:
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    zip_path.with_name(f"{zip_path.name}.CHECKSUM").write_text(f"{digest}  {zip_path.name}\n")


def write_month(raw: Path, month: str, lines: list[str]) -> Path:
    raw.mkdir(exist_ok=True)
    zip_path = raw / f"BTCUSDT-1m-{month}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"BTCUSDT-1m-{month}.csv", "\n".join(lines) + "\n")
    write_checksum(zip_path)
    return zip_path


def file_hashes(folder: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}


@pytest.fixture
def raw(tmp_path) -> Path:
    return tmp_path / "raw"


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "staging"


@pytest.fixture
def prepare(raw, staging, capsys):
    def run(*extra: str) -> tuple[int, str]:
        status = main(["btcusdt_prices", "--raw", str(raw), "--staging", str(staging), *extra])
        return status, capsys.readouterr().out

    return run


def assert_failed(result: tuple[int, str], staging: Path, *messages: str) -> None:
    status, report = result
    assert status != 0
    for message in messages:
        assert message in report
    assert not staging.exists()


def test_months_with_and_without_header_merge_in_time_order(raw, staging, prepare):
    write_month(raw, "2020-03", [HEADER, *month_klines(MARCH_MS, MARCH_ROWS)])
    write_month(raw, "2020-02", month_klines(FEBRUARY_MS, FEBRUARY_ROWS))

    status, report = prepare()

    assert status == 0, report
    lines = (staging / "crypto/BTCUSDT/BTCUSDT-2020-02-01-2020-03-31-OHLC-1M.csv").read_text().splitlines()
    assert lines[0] == "timestamp,open,high,low,close,volume"
    assert lines[1] == "2020-02-01T00:00:00.000Z,100.1,100.3,99.9,100.0,1.5"
    assert lines[FEBRUARY_ROWS].startswith("2020-02-29T23:59:00.000Z,")
    assert lines[FEBRUARY_ROWS + 1].startswith("2020-03-01T00:00:00.000Z,")
    assert len(lines) == 1 + FEBRUARY_ROWS + MARCH_ROWS


def february() -> list[str]:
    return month_klines(FEBRUARY_MS, FEBRUARY_ROWS)


def february_minute(text: str) -> int:
    moment = pd.Timestamp(f"2020-02-{text}", tz="UTC")
    return (int(moment.timestamp()) * 1000 - FEBRUARY_MS) // MINUTE_MS


def february_without(first: str, last: str) -> list[str]:
    lines = february()
    return lines[: february_minute(first)] + lines[february_minute(last) + 1 :]


def test_staged_prices_load_as_the_btcusdt_asset(raw, staging, prepare, test_asset_cfg):
    write_month(raw, "2020-02", february())
    assert prepare()[0] == 0

    data = load_data("BTCUSDT", test_asset_cfg, "1m", "max", data_dir=staging)

    assert len(data) == FEBRUARY_ROWS
    assert data.index[0] == pd.Timestamp("2020-02-01 00:00")
    assert data.iloc[0].to_dict() == {"open": 100.1, "high": 100.3, "low": 99.9, "close": 100.0, "volume": 1.5}


def test_report_gives_row_count_range_gaps_and_zero_volume_rows(raw, prepare):
    lines = february()
    lines[5] = kline(FEBRUARY_MS + 5 * MINUTE_MS, volume="0.000")
    write_month(raw, "2020-02", lines)

    status, report = prepare()

    assert status == 0
    assert "Rows: 41760" in report
    assert "Range: 2020-02-01T00:00:00.000Z to 2020-02-29T23:59:00.000Z" in report
    assert "Gaps: 0" in report
    assert "Zero-volume rows: 1" in report


def test_checksum_mismatch_fails(raw, staging, prepare):
    zip_path = write_month(raw, "2020-02", february())
    zip_path.with_name(f"{zip_path.name}.CHECKSUM").write_text(f"{'0' * 64}  {zip_path.name}\n")
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip does not match its checksum")


def test_one_bad_checksum_among_good_months_fails(raw, staging, prepare):
    write_month(raw, "2020-02", february())
    zip_path = write_month(raw, "2020-03", month_klines(MARCH_MS, MARCH_ROWS))
    zip_path.with_name(f"{zip_path.name}.CHECKSUM").write_text(f"{'0' * 64}  {zip_path.name}\n")
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-03.zip does not match its checksum", "Rows: 41760")


def test_missing_checksum_fails(raw, staging, prepare):
    zip_path = write_month(raw, "2020-02", february())
    zip_path.with_name(f"{zip_path.name}.CHECKSUM").unlink()
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip has no checksum file")


def test_empty_checksum_fails(raw, staging, prepare):
    zip_path = write_month(raw, "2020-02", february())
    zip_path.with_name(f"{zip_path.name}.CHECKSUM").write_text("")
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip does not match its checksum")


def test_checksum_without_its_zip_fails(raw, staging, prepare):
    write_month(raw, "2020-02", february())
    (raw / "BTCUSDT-1m-2020-03.zip.CHECKSUM").write_text("0  BTCUSDT-1m-2020-03.zip\n")
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-03.zip.CHECKSUM has no zip")


def test_unexpected_zip_name_fails(raw, staging, prepare):
    zip_path = write_month(raw, "2020-02", february())
    (raw / "BTCUSDT-1m-2020-02-01.zip").write_bytes(zip_path.read_bytes())
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02-01.zip is not named BTCUSDT-1m-YYYY-MM.zip")


def test_folder_without_price_zips_fails(raw, staging, prepare):
    raw.mkdir()
    assert_failed(prepare(), staging, "No BTCUSDT-1m-YYYY-MM.zip files")


def test_corrupt_zip_with_matching_checksum_fails(raw, staging, prepare):
    zip_path = write_month(raw, "2020-02", february())
    zip_path.write_bytes(b"not a zip")
    write_checksum(zip_path)
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip cannot be read")


def test_empty_monthly_file_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [])
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip cannot be read")


def test_monthly_file_with_only_a_header_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [HEADER])
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip cannot be read")


def test_unknown_header_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [HEADER.replace("high,low", "low,high"), *february()])
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip cannot be read: unexpected header")


def test_rows_with_missing_columns_fail(raw, staging, prepare):
    write_month(raw, "2020-02", [line.rsplit(",", 1)[0] for line in february()])
    assert_failed(prepare(), staging, "BTCUSDT-1m-2020-02.zip cannot be read: expected 12 columns, found 11")


def test_open_time_in_microseconds_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [kline(open_time * 1000) for open_time in range(FEBRUARY_MS, MARCH_MS, MINUTE_MS)])
    assert_failed(prepare(), staging, "41760 open_time values outside 2020-02 in milliseconds")


def test_open_time_in_another_month_fails(raw, staging, prepare):
    write_month(raw, "2020-02", [*february(), kline(MARCH_MS)])
    assert_failed(prepare(), staging, "1 open_time values outside 2020-02 in milliseconds", "Rows: 41760")


def test_open_time_off_a_whole_minute_fails(raw, staging, prepare):
    lines = february()
    lines[7] = kline(FEBRUARY_MS + 7 * MINUTE_MS + 1)
    write_month(raw, "2020-02", lines)
    assert_failed(prepare(), staging, "1 rows off a whole minute, first 2020-02-01T00:07:00.001Z")


def test_duplicate_minute_fails(raw, staging, prepare):
    lines = february()
    write_month(raw, "2020-02", [*lines[:10], lines[9], *lines[10:]])
    assert_failed(prepare(), staging, "1 duplicate minutes, first 2020-02-01T00:09:00.000Z")


def test_unsorted_rows_fail(raw, staging, prepare):
    lines = february()
    lines[3], lines[4] = lines[4], lines[3]
    write_month(raw, "2020-02", lines)
    assert_failed(prepare(), staging, "1 unsorted rows, first 2020-02-01T00:03:00.000Z")


@pytest.mark.parametrize("prices", [
    "100,99,98,99",
    "100,101,100.5,101",
    "100,101,99,102",
    "100,101,99,98",
    "0,101,0,100",
    "100,,99,100",
    "100,inf,99,100",
])
def test_invalid_ohlc_fails(raw, staging, prepare, prices):
    lines = february()
    lines[2] = kline(FEBRUARY_MS + 2 * MINUTE_MS, prices=prices)
    write_month(raw, "2020-02", lines)
    assert_failed(prepare(), staging, "1 invalid OHLC rows, first 2020-02-01T00:02:00.000Z")


@pytest.mark.parametrize("volume", ["-1", "", "inf"])
def test_invalid_volume_fails(raw, staging, prepare, volume):
    lines = february()
    lines[2] = kline(FEBRUARY_MS + 2 * MINUTE_MS, volume=volume)
    write_month(raw, "2020-02", lines)
    assert_failed(prepare(), staging, "1 invalid volume rows, first 2020-02-01T00:02:00.000Z")


def test_text_in_a_price_fails_with_every_other_problem_reported(raw, staging, prepare):
    lines = february()
    lines[2] = kline(FEBRUARY_MS + 2 * MINUTE_MS, prices="100,abc,99,100")
    write_month(raw, "2020-02", lines)
    zip_path = write_month(raw, "2020-03", month_klines(MARCH_MS, MARCH_ROWS))
    zip_path.with_name(f"{zip_path.name}.CHECKSUM").unlink()
    assert_failed(
        prepare(),
        staging,
        "BTCUSDT-1m-2020-02.zip cannot be read",
        "BTCUSDT-1m-2020-03.zip has no checksum file",
    )


def test_missing_minutes_fail_until_their_dates_are_accepted(raw, staging, prepare):
    write_month(raw, "2020-02", february_without("10 23:58", "11 00:02"))
    gap = "2020-02-10T23:58:00.000Z to 2020-02-11T00:02:00.000Z, 5 minutes"

    assert_failed(prepare(), staging, "Gaps: 1", gap, "Missing minutes on 2020-02-10 to 2020-02-11")
    assert_failed(
        prepare("--accept_dates", "2020-02-10"),
        staging,
        f"{gap} (not accepted)",
        "Missing minutes on 2020-02-11",
    )
    status, report = prepare("--accept_dates", "2020-02-10,2020-02-11")

    assert status == 0
    assert f"{gap} (accepted)" in report
    assert "Rows: 41755" in report


def test_each_gap_is_reported_separately(raw, staging, prepare):
    write_month(raw, "2020-02", february_without("10 12:00", "10 12:00")[:-1])
    assert_failed(
        prepare("--accept_dates", "2020-02-10"),
        staging,
        "Gaps: 2",
        "2020-02-10T12:00:00.000Z to 2020-02-10T12:00:00.000Z, 1 minutes (accepted)",
        "2020-02-29T23:59:00.000Z to 2020-02-29T23:59:00.000Z, 1 minutes (not accepted)",
    )


@pytest.mark.parametrize(("first", "last"), [("01 00:00", "01 00:04"), ("29 23:55", "29 23:59")])
def test_minutes_missing_at_the_edge_of_the_range_fail(raw, staging, prepare, first, last):
    write_month(raw, "2020-02", february_without(first, last))
    assert_failed(prepare(), staging, "Gaps: 1", "5 minutes", f"Missing minutes on 2020-02-{first[:2]}")


def test_missing_month_fails(raw, staging, prepare):
    write_month(raw, "2020-01", month_klines(FEBRUARY_MS - JANUARY_ROWS * MINUTE_MS, JANUARY_ROWS))
    write_month(raw, "2020-03", month_klines(MARCH_MS, MARCH_ROWS))
    assert_failed(prepare(), staging, "2020-02-01T00:00:00.000Z to 2020-02-29T23:59:00.000Z, 41760 minutes")


def test_unaccepted_dates_are_listed_as_ranges(raw, staging, prepare):
    lines = february_without("10 00:00", "12 23:59")
    write_month(raw, "2020-02", lines[:-1])
    assert_failed(prepare(), staging, "Missing minutes on 2020-02-10 to 2020-02-12, 2020-02-29")


def test_existing_output_is_never_overwritten(raw, staging, prepare):
    write_month(raw, "2020-02", february())
    assert prepare()[0] == 0
    [output] = staging.rglob("*.csv")
    output.write_text("owner data")

    status, report = prepare()

    assert status != 0
    assert "already exists" in report
    assert "Rows: 41760" in report
    assert output.read_text() == "owner data"
    assert [path for path in staging.rglob("*") if path.is_file()] == [output]


def test_unfinished_output_of_an_interrupted_run_is_never_overwritten(raw, staging, prepare):
    write_month(raw, "2020-02", february())
    folder = staging / "crypto/BTCUSDT"
    folder.mkdir(parents=True)
    partial = folder / "BTCUSDT-2020-02-01-2020-02-29-OHLC-1M.csv.partial"
    partial.write_text("unfinished")

    status, report = prepare()

    assert status != 0
    assert "already exists" in report
    assert partial.read_text() == "unfinished"
    assert [path for path in staging.rglob("*") if path.is_file()] == [partial]


def test_inputs_are_unchanged_after_passing_and_failing_runs(raw, prepare):
    write_month(raw, "2020-02", february())
    before = file_hashes(raw)
    assert prepare()[0] == 0
    assert prepare()[0] != 0
    assert file_hashes(raw) == before


def test_invalid_accepted_date_is_rejected(raw, prepare):
    with pytest.raises(SystemExit):
        prepare("--accept_dates", "2020-02-30")
