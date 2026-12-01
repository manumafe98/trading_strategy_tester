from __future__ import annotations

import pandas as pd
import pytest

import tester_framework.reports as reports
from tester_framework.cli import RunConfig
from tester_framework.models import AssetConfig
from tests.asset_costs import fixed_costs
from tests.bundle_pages import VARIANT


pytest_plugins = ["pytester"]


@pytest.fixture
def test_asset_cfg() -> AssetConfig:
    return AssetConfig(
        point_value=1.0,
        tick_size=0.1,
        qty_step=1.0,
        min_qty=1.0,
        min_risk_ticks=1,
        costs=fixed_costs(),
        session_timezone="UTC",
        session_start="00:00",
        bars_per_year={"1h": 1716, "1d": 252},
    )


@pytest.fixture
def cost_asset_cfg() -> AssetConfig:
    return AssetConfig(
        point_value=1.0,
        tick_size=0.1,
        qty_step=1.0,
        min_qty=1.0,
        min_risk_ticks=1,
        costs=fixed_costs(spread=0.2, slippage=0.1, commission=0.1),
        session_timezone="UTC",
        session_start="00:00",
        bars_per_year={"1h": 1716, "1d": 252},
    )


@pytest.fixture
def hourly_index() -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=4, freq="h")


@pytest.fixture
def base_data(hourly_index) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 102.0, 100.0, 100.0],
            "low": [100.0, 99.5, 100.0, 100.0],
            "close": [100.0, 101.0, 100.0, 100.0],
            "volume": [0, 0, 0, 0],
        },
        index=hourly_index,
    )


@pytest.fixture
def results_page(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "RESULTS_DIR", tmp_path)

    def write(*variants, with_costs=False, columns=None) -> str:
        config = RunConfig(("ema50",), None, None, None, "2021", "all", "1", "fixed", "1", 10_000, with_costs, None)
        path = reports.write_results_html(pd.DataFrame([VARIANT | variant for variant in variants]), config, columns)
        return path.read_text(encoding="utf-8")

    return write
