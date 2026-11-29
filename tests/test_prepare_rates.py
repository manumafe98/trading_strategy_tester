from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from tools.prepare_data import main

BIS_HEADER = "FREQ,REF_AREA,UNIT_MEASURE,UNIT_MULT,TITLE,TIME_PERIOD,OBS_VALUE,OBS_STATUS"
ECB_HEADER = "KEY,FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE,OBS_STATUS,TITLE_COMPL"
DEPOSIT_KEY = "FM.D.U2.EUR.4F.KR.DFR.LEV"
MAIN_REFINANCING_KEY = "FM.D.U2.EUR.4F.KR.MRR_FR.LEV"
RATES_PATH = Path("forex/rates/policy-rates-2020-03-05-2020-03-11.csv")


def bis_row(area: str, day: str, value: str, unit: str = "368") -> str:
    return f'D,{area},{unit},0,"Policy rates, {area}",{day},{value},{"A" if value else "M"}'


def ecb_row(day: str, value: str, key: str = DEPOSIT_KEY) -> str:
    return f'{key},D,U2,{day},{value},A,"Deposit facility, level"'


def days(first: str, last: str) -> list[str]:
    return [str(day.date()) for day in pd.date_range(first, last)]


def write_csv(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join([header, *rows]) + "\n")


def us_rows() -> list[str]:
    return [bis_row("US", day, "1.125") for day in days("2020-03-05", "2020-03-11")]


def gb_rows() -> list[str]:
    return [
        bis_row("GB", "2020-03-05", "0.75"),
        bis_row("GB", "2020-03-06", "0.75"),
        bis_row("GB", "2020-03-09", ""),
        bis_row("GB", "2020-03-10", "0.25"),
        bis_row("GB", "2020-03-11", "0.25"),
    ]


def ecb_rows() -> list[str]:
    return [ecb_row(day, "-0.5") for day in days("2020-03-05", "2020-03-11")]


def gb_gap(first: str, last: str) -> list[str]:
    return [*us_rows(), bis_row("GB", first, "0.75"), bis_row("GB", last, "0.25")]


@pytest.fixture
def raw(tmp_path) -> Path:
    return tmp_path / "raw"


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "staging"


@pytest.fixture
def write_raw(raw):
    def write(bis: list[str] | None = None, ecb: list[str] | None = None) -> None:
        write_csv(raw / "bis_policy_rates.csv", BIS_HEADER, [*gb_rows(), *us_rows()] if bis is None else bis)
        write_csv(raw / "ecb_deposit_rate.csv", ECB_HEADER, ecb_rows() if ecb is None else ecb)

    return write


@pytest.fixture
def prepare(raw, staging, capsys):
    def run(start: str = "2020-03-05", end: str = "2020-03-11") -> tuple[int, str]:
        status = main(
            ["policy_rates", "--raw", str(raw), "--staging", str(staging), "--start", start, "--end", end]
        )
        return status, capsys.readouterr().out

    return run


def assert_failed(result: tuple[int, str], staging: Path, *messages: str) -> None:
    status, report = result
    assert status != 0
    for message in messages:
        assert message in report
    assert not staging.exists()


def test_every_calendar_day_has_rates_with_weekends_and_holidays_filled_forward(staging, write_raw, prepare):
    write_raw()

    status, report = prepare()

    assert status == 0, report
    assert (staging / RATES_PATH).read_text().splitlines() == [
        "date,USD,EUR,GBP",
        "2020-03-05,1.125,-0.5,0.75",
        "2020-03-06,1.125,-0.5,0.75",
        "2020-03-07,1.125,-0.5,0.75",
        "2020-03-08,1.125,-0.5,0.75",
        "2020-03-09,1.125,-0.5,0.75",
        "2020-03-10,1.125,-0.5,0.25",
        "2020-03-11,1.125,-0.5,0.25",
    ]


def test_report_gives_row_count_and_each_source_range_and_longest_gap(write_raw, prepare):
    write_raw()

    report = prepare()[1]

    assert "USD: 7 rates, 2020-03-05 to 2020-03-11, longest gap 1 days" in report
    assert "EUR: 7 rates, 2020-03-05 to 2020-03-11, longest gap 1 days" in report
    assert "GBP: 4 rates, 2020-03-05 to 2020-03-11, longest gap 4 days" in report
    assert "Rows: 7" in report


def test_source_gap_of_ten_days_passes(write_raw, prepare):
    write_raw(gb_gap("2020-03-01", "2020-03-11"))
    assert prepare()[0] == 0


def test_source_gap_over_ten_days_fails(staging, write_raw, prepare):
    write_raw(gb_gap("2020-02-29", "2020-03-11"))
    assert_failed(prepare(), staging, "GBP has no new rate for 11 days between 2020-02-29 and 2020-03-11")


def test_rows_without_a_value_do_not_shorten_a_gap(staging, write_raw, prepare):
    write_raw([*gb_gap("2020-02-29", "2020-03-11"), bis_row("GB", "2020-03-05", "")])
    assert_failed(prepare(), staging, "GBP has no new rate for 11 days between 2020-02-29 and 2020-03-11")


def test_source_ending_ten_days_before_the_end_passes(write_raw, prepare):
    write_raw()
    assert prepare(end="2020-03-21")[0] == 0


def test_source_ending_more_than_ten_days_before_the_end_fails(staging, write_raw, prepare):
    write_raw()
    assert_failed(
        prepare(end="2020-03-22"), staging, "EUR has no new rate for 11 days between 2020-03-11 and 2020-03-22"
    )


def test_gap_outside_the_requested_range_passes(write_raw, prepare):
    write_raw([*us_rows(), bis_row("GB", "2020-01-01", "0.75"), *gb_rows(), bis_row("GB", "2020-05-01", "0.1")])
    assert prepare()[0] == 0


def test_rate_is_never_filled_backward(staging, write_raw, prepare):
    write_raw([*gb_rows(), *us_rows()[1:]])
    assert_failed(prepare(), staging, "USD has no rate on or before 2020-03-05")


def test_rate_before_the_start_is_carried_into_the_range(staging, write_raw, prepare):
    write_raw([*gb_rows(), bis_row("US", "2020-03-04", "1.625"), *us_rows()[1:]])
    assert prepare()[0] == 0
    assert (staging / RATES_PATH).read_text().splitlines()[1] == "2020-03-05,1.625,-0.5,0.75"


def test_row_order_of_the_source_does_not_matter(staging, write_raw, prepare):
    write_raw([*us_rows(), *reversed(gb_rows())])
    assert prepare()[0] == 0
    assert (staging / RATES_PATH).read_text().splitlines()[-1] == "2020-03-11,1.125,-0.5,0.25"


def test_main_refinancing_rate_is_not_taken_as_eur(staging, write_raw, prepare):
    write_raw(ecb=[ecb_row(day, "0.0", MAIN_REFINANCING_KEY) for day in days("2020-03-05", "2020-03-11")])
    assert_failed(prepare(), staging, "EUR has no rates")


def test_bis_euro_series_is_ignored(staging, write_raw, prepare):
    write_raw([*gb_rows(), *us_rows(), *[bis_row("XM", day, "0.0") for day in days("2020-03-05", "2020-03-11")]])
    assert prepare()[0] == 0
    assert (staging / RATES_PATH).read_text().splitlines()[1] == "2020-03-05,1.125,-0.5,0.75"


def test_missing_bis_country_fails(staging, write_raw, prepare):
    write_raw(gb_rows())
    assert_failed(prepare(), staging, "USD has no rates")


def test_bis_rows_not_in_percent_per_year_fail(staging, write_raw, prepare):
    write_raw([*gb_rows(), *[bis_row("US", day, "112.5", unit="772") for day in days("2020-03-05", "2020-03-11")]])
    assert_failed(prepare(), staging, "USD has no rates")


def test_duplicate_date_fails(staging, write_raw, prepare):
    write_raw([*gb_rows(), *us_rows(), bis_row("US", "2020-03-06", "1.625")])
    assert_failed(prepare(), staging, "USD has 1 duplicate dates, first 2020-03-06")


@pytest.mark.parametrize("value", ["n.d.", "inf"])
def test_value_that_is_not_a_number_fails(staging, write_raw, prepare, value):
    write_raw(ecb=[*ecb_rows()[:-1], ecb_row("2020-03-11", value)])
    assert_failed(prepare(), staging, "EUR has 1 invalid rates, first 2020-03-11")


@pytest.mark.parametrize("day", ["2020-03", "2020-03-32"])
def test_date_that_is_not_a_calendar_day_fails(staging, write_raw, prepare, day):
    write_raw(ecb=[*ecb_rows(), ecb_row(day, "-0.5")])
    assert_failed(prepare(), staging, f"EUR has 1 invalid dates, first {day}")


@pytest.mark.parametrize("name", ["bis_policy_rates.csv", "ecb_deposit_rate.csv"])
def test_missing_source_file_fails(raw, staging, write_raw, prepare, name):
    write_raw()
    (raw / name).unlink()
    assert_failed(prepare(), staging, f"{name} cannot be read")


@pytest.mark.parametrize("content", ["", "<html>Service unavailable</html>\n"])
def test_source_file_that_is_not_the_dataset_fails(raw, staging, write_raw, prepare, content):
    write_raw()
    (raw / "ecb_deposit_rate.csv").write_text(content)
    assert_failed(prepare(), staging, "ecb_deposit_rate.csv cannot be read")


def test_end_before_start_fails(staging, write_raw, prepare):
    write_raw()
    assert_failed(prepare(start="2020-03-11", end="2020-03-05"), staging, "2020-03-05 is before 2020-03-11")


def test_existing_rates_are_never_overwritten(staging, write_raw, prepare):
    write_raw()
    assert prepare()[0] == 0
    (staging / RATES_PATH).write_text("owner data")

    status, report = prepare()

    assert status != 0
    assert "already exists" in report
    assert (staging / RATES_PATH).read_text() == "owner data"


def test_inputs_are_unchanged_after_passing_and_failing_runs(raw, write_raw, prepare):
    def hashes() -> dict[str, str]:
        return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in raw.iterdir()}

    write_raw()
    before = hashes()
    assert prepare()[0] == 0
    assert prepare()[0] != 0
    assert hashes() == before
