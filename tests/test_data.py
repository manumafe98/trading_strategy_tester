from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest

from tester_framework.data import load_data, normalize_data
from tester_framework.models import AssetConfig
from tests.asset_costs import fixed_costs


def test_local_timestamp_csv_resamples_within_period_as_naive_utc(test_asset_cfg):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        forex_dir = data_dir / "forex" / "TEST"
        forex_dir.mkdir(parents=True)
        (forex_dir / "TEST.csv").write_text(
            "\n".join(
                [
                    "timestamp,open,high,low,close,volume",
                    "2024-12-30T00:00:00.000Z,1,2,0,1.5,1",
                    "2025-01-01T00:00:00.000Z,10,11,9,10.5,1",
                    "2025-01-01T00:01:00.000Z,20,22,18,21,2",
                    "2025-01-01T00:02:00.000Z,30,33,28,32,3",
                    "2025-01-01T00:03:00.000Z,40,44,38,43,4",
                ]
            ),
            encoding="utf-8",
        )
        local = load_data("TEST", test_asset_cfg, "2m", "1d", data_dir=data_dir)
        assert len(local) == 2
        assert local.iloc[0]["open"] == 10
        assert local.iloc[0]["close"] == 21
        assert local.iloc[0]["volume"] == 3
        assert getattr(local.index, "tz", None) is None
        assert "contract" not in local


def test_continuous_futures_use_contract_with_most_previous_session_volume(test_asset_cfg):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        futures_dir = data_dir / "futures" / "FUT"
        futures_dir.mkdir(parents=True)
        (futures_dir / "FUT.csv").write_text(
            "\n".join(
                [
                    "ts_event,rtype,publisher_id,instrument_id,open,high,low,close,volume,symbol",
                    "2025-01-01T00:00:00.000000000Z,33,1,1,100,101,99,100.5,10,FUTZ5",
                    "2025-01-01T00:00:00.000000000Z,33,1,2,200,201,199,200.5,5,FUTH6",
                    "2025-01-02T00:00:00.000000000Z,33,1,1,101,102,100,101.5,1,FUTZ5",
                    "2025-01-02T00:00:00.000000000Z,33,1,2,201,202,200,201.5,20,FUTH6",
                    "2025-01-02T00:01:00.000000000Z,33,1,1,102,103,101,102.5,1,FUTZ5",
                    "2025-01-02T00:01:00.000000000Z,33,1,2,202,203,201,202.5,20,FUTH6",
                ]
            ),
            encoding="utf-8",
        )
        local = load_data("FUT", test_asset_cfg, "1m", "max", data_dir=data_dir)
        assert len(local) == 2
        assert local.index.name == "time"
        assert list(local["close"]) == [101.5, 102.5]
        assert list(local["contract"]) == ["FUTZ5", "FUTZ5"]


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
def test_continuous_futures_keep_chosen_contract_through_resampling(timeframe):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        futures_dir = data_dir / "futures" / "FUT"
        futures_dir.mkdir(parents=True)
        (futures_dir / "FUT.csv").write_text(
            "\n".join(
                [
                    "ts_event,open,high,low,close,volume,symbol",
                    "2025-01-01T00:00:00Z,100,101,99,100.5,10,FUTZ5",
                    "2025-01-01T00:00:00Z,200,201,199,200.5,5,FUTH6",
                    "2025-01-02T00:00:00Z,101,102,100,101.5,1,FUTZ5",
                    "2025-01-02T00:00:00Z,201,202,200,201.5,20,FUTH6",
                    "2025-01-03T00:00:00Z,202,203,201,202.5,20,FUTH6",
                    "2025-01-03T00:00:00Z,102,103,101,102.5,1,FUTZ5",
                ]
            ),
            encoding="utf-8",
        )
        cfg = AssetConfig(
            point_value=1, tick_size=0.1, qty_step=1, min_qty=1, min_risk_ticks=1,
            costs=fixed_costs(),
            session_timezone="UTC", session_start="00:00", bars_per_year={"1d": 252},
        )
        local = load_data("FUT", cfg, timeframe, "max", data_dir=data_dir)
        assert list(local["contract"]) == ["FUTZ5", "FUTH6"]
        assert list(local["close"]) == [101.5, 202.5]


def test_mixed_case_local_columns(test_asset_cfg):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        path = data_dir / "forex" / "TEST"
        path.mkdir(parents=True)
        (path / "TEST.csv").write_text(
            "Timestamp,Open,High,Low,Close,Volume\n2025-01-01T00:00:00Z,1,2,0,1.5,1\n",
            encoding="utf-8",
        )
        local = load_data("TEST", test_asset_cfg, "1m", "max", data_dir=data_dir)
        assert local.iloc[0]["close"] == 1.5


def test_daily_resample_uses_session_boundary_across_dst():
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        path = data_dir / "forex" / "TEST"
        path.mkdir(parents=True)
        (path / "TEST.csv").write_text(
            "timestamp,open,high,low,close,volume\n"
            "2025-03-08T22:00:00Z,1,2,0,1.5,1\n"
            "2025-03-09T21:00:00Z,2,3,1,2.5,1\n",
            encoding="utf-8",
        )
        cfg = AssetConfig(
            point_value=1, tick_size=0.00001, qty_step=1, min_qty=1, min_risk_ticks=1,
            costs=fixed_costs(),
            session_timezone="America/New_York", session_start="17:00", bars_per_year={"1d": 252},
        )
        local = load_data("TEST", cfg, "1d", "max", data_dir=data_dir)
        assert list(local.index) == [pd.Timestamp("2025-03-08 22:00:00"), pd.Timestamp("2025-03-09 21:00:00")]


def test_calendar_period_filters_local_data_with_inclusive_year_range(test_asset_cfg):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        path = data_dir / "forex" / "TEST"
        path.mkdir(parents=True)
        (path / "TEST.csv").write_text(
            "timestamp,open,high,low,close,volume\n"
            "2019-12-31T23:00:00Z,1,2,0,1.5,1\n"
            "2020-01-01T00:00:00Z,2,3,1,2.5,1\n"
            "2021-12-31T23:00:00Z,3,4,2,3.5,1\n"
            "2022-01-01T00:00:00Z,4,5,3,4.5,1\n",
            encoding="utf-8",
        )

        local = load_data("TEST", test_asset_cfg, "1m", "2020-2021", data_dir=data_dir)

        assert list(local.index) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31 23:00:00")]


def test_missing_local_data_names_the_asset_and_the_tester_data_dir_searched(tmp_path, monkeypatch, test_asset_cfg):
    monkeypatch.setenv("TESTER_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="MISSING") as error:
        load_data("MISSING", test_asset_cfg, "1h", "60d")
    assert str(tmp_path) in str(error.value)


def test_unsupported_local_period_rejected(test_asset_cfg):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        futures_dir = data_dir / "futures" / "FUT"
        futures_dir.mkdir(parents=True)
        (futures_dir / "FUT.csv").write_text(
            "ts_event,open,high,low,close,volume\n2025-01-01T00:00:00Z,1,2,0,1.5,1\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="--time_period must use Nd, Nmo, Ny, max"):
            load_data("FUT", test_asset_cfg, "1m", "60x", data_dir=data_dir)


def test_local_csv_with_mixed_utc_offsets_across_dst_loads_as_naive_utc(test_asset_cfg):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        path = data_dir / "futures" / "FUT"
        path.mkdir(parents=True)
        (path / "FUT.csv").write_text(
            "\n".join(
                [
                    "timestamp,open,high,low,close,volume",
                    "2025-03-07T09:30:00-05:00,1,2,0,1.5,1",
                    "2025-03-10T09:30:00-04:00,2,3,1,2.5,1",
                ]
            ),
            encoding="utf-8",
        )
        local = load_data("FUT", test_asset_cfg, "1m", "max", data_dir=data_dir)
        assert list(local.index) == [pd.Timestamp("2025-03-07 14:30"), pd.Timestamp("2025-03-10 13:30")]


def test_local_csv_naive_timestamps_are_treated_as_utc(test_asset_cfg):
    with TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        path = data_dir / "forex" / "TEST"
        path.mkdir(parents=True)
        (path / "TEST.csv").write_text(
            "timestamp,open,high,low,close,volume\n2025-03-10 13:30:00,1,2,0,1.5,1\n",
            encoding="utf-8",
        )
        local = load_data("TEST", test_asset_cfg, "1m", "max", data_dir=data_dir)
        assert list(local.index) == [pd.Timestamp("2025-03-10 13:30")]


def _bars(index, rows):
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=index)


def test_normalize_data_converts_tz_aware_index_to_naive_utc():
    index = pd.DatetimeIndex(["2025-03-10 09:30"]).tz_localize("America/New_York")
    df = normalize_data(_bars(index, [[1, 2, 0, 1.5, 1]]))
    assert list(df.index) == [pd.Timestamp("2025-03-10 13:30")]
    assert df.index.tz is None


def test_normalize_data_sorts_unsorted_bars():
    index = pd.to_datetime(["2025-01-01 00:02", "2025-01-01 00:00", "2025-01-01 00:01"])
    df = normalize_data(_bars(index, [[3, 4, 2, 3, 1], [1, 2, 0, 1, 1], [2, 3, 1, 2, 1]]))
    assert list(df["open"]) == [1, 2, 3]


def test_normalize_data_drops_rows_with_missing_prices():
    index = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 00:01"])
    df = normalize_data(_bars(index, [[1, 2, 0, 1, 1], [2, None, 1, 2, 1]]))
    assert list(df.index) == [pd.Timestamp("2025-01-01 00:00")]


def test_normalize_data_rejects_high_below_close():
    index = pd.to_datetime(["2025-01-01 00:00"])
    with pytest.raises(ValueError, match="invalid OHLC"):
        normalize_data(_bars(index, [[1, 1.5, 0, 2, 1]]))


ASK_CSV_ROWS = [
    "timestamp,ask_low,open,high,low,close,volume,Ask_Open,ask_high,ask_close",
    "2025-01-01T00:00:00.000Z,10.1,10,11,9,10.5,1,10.2,11.9,10.9",
    "2025-01-01T00:01:00.000Z,9.3,10.5,12,9.2,11,1,10.8,12.4,11.3",
    "2025-01-01T00:02:00.000Z,11.1,11,11.5,10.8,11.2,1,11.4,11.8,11.6",
]


def _write_ask_csv(tmp_path, rows):
    folder = tmp_path / "forex" / "TEST"
    folder.mkdir(parents=True)
    (folder / "TEST.csv").write_text("\n".join(rows), encoding="utf-8")


@pytest.mark.parametrize(
    ("timeframe", "bid", "ask"),
    [
        ("1m", [10.0, 11.0, 9.0, 10.5, 1.0], [10.2, 11.9, 10.1, 10.9]),
        ("2m", [10.0, 12.0, 9.0, 11.0, 2.0], [10.2, 12.4, 9.3, 11.3]),
        ("1d", [10.0, 12.0, 9.0, 11.2, 3.0], [10.2, 12.4, 9.3, 11.6]),
    ],
)
def test_ask_columns_load_after_the_bid_columns_and_resample_like_them(tmp_path, test_asset_cfg, timeframe, bid, ask):
    _write_ask_csv(tmp_path, ASK_CSV_ROWS)

    data = load_data("TEST", test_asset_cfg, timeframe, "max", data_dir=tmp_path)

    assert list(data.columns) == [
        "open", "high", "low", "close", "volume", "ask_open", "ask_high", "ask_low", "ask_close"
    ]
    assert data.iloc[0].tolist() == bid + ask


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("2025-01-01T00:03:00.000Z,,11,11.5,10.8,11.2,1,11.4,11.8,11.6", "rows without ask prices"),
        pytest.param("2025-01-01T00:03:00.000Z,10.9,11,11.5,10.8,11.2,1,10.9,11.8,11.6", "ask prices below bid", id="open below bid"),
        pytest.param("2025-01-01T00:03:00.000Z,11.1,11,11.5,10.8,11.2,1,11.2,11.4,11.3", "ask prices below bid", id="high below bid"),
        pytest.param("2025-01-01T00:03:00.000Z,10.7,11,11.5,10.8,11.2,1,11.4,11.8,11.6", "ask prices below bid", id="low below bid"),
        pytest.param("2025-01-01T00:03:00.000Z,11.1,11,11.5,10.8,11.2,1,11.4,11.8,11.1", "ask prices below bid", id="close below bid"),
        ("2025-01-01T00:03:00.000Z,11.5,11,11.5,10.8,11.2,1,11.4,11.8,11.6", "invalid ask OHLC ranges"),
        ("2025-01-01T00:03:00.000Z,x,11,11.5,10.8,11.2,1,11.4,11.8,11.6", "column ask_low is not numeric"),
    ],
)
def test_broken_ask_rows_fail_to_load(tmp_path, row, message, test_asset_cfg):
    _write_ask_csv(tmp_path, [*ASK_CSV_ROWS, row])

    with pytest.raises(ValueError, match=message):
        load_data("TEST", test_asset_cfg, "1m", "max", data_dir=tmp_path)


@pytest.mark.parametrize(("timeframe", "estimated"), [("1m", [0, 1, 0, 1]), ("2m", [1, 1])])
def test_asks_from_any_other_source_than_histdata_are_estimated(tmp_path, test_asset_cfg, timeframe, estimated):
    directory = tmp_path / "forex" / "TEST"
    directory.mkdir(parents=True)
    rows = [
        f"2025-01-01T00:0{minute}:00.000Z,1,1,1,1,1,1,1,1,1,{source}"
        for minute, source in enumerate(("histdata", "typical", "histdata", ""))
    ]
    header = "timestamp,open,high,low,close,volume,ask_open,ask_high,ask_low,ask_close,ask_source"
    (directory / "test.csv").write_text("\n".join([header, *rows]))

    data = load_data("TEST", test_asset_cfg, timeframe, "max", tmp_path)

    assert list(data.columns[-5:]) == ["ask_open", "ask_high", "ask_low", "ask_close", "ask_estimated"]
    assert data["ask_estimated"].tolist() == estimated


def test_ask_equal_to_bid_loads(tmp_path, test_asset_cfg):
    _write_ask_csv(tmp_path, [*ASK_CSV_ROWS, "2025-01-01T00:03:00.000Z,10.8,11,11.5,10.8,11.2,1,11,11.5,11.2"])

    assert len(load_data("TEST", test_asset_cfg, "1m", "max", data_dir=tmp_path)) == 4
