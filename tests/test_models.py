from __future__ import annotations

from dataclasses import replace

import pytest

from tester_framework.costs import AssetCosts, CashPerUnit, DataSpread, Financing, Points
from tester_framework.models import AssetConfig
from tests.asset_costs import fixed_costs


def config() -> AssetConfig:
    return AssetConfig(
        point_value=1,
        tick_size=0.1,
        qty_step=1,
        min_qty=1,
        min_risk_ticks=1,
        costs=fixed_costs(),
        session_timezone="UTC",
        session_start="00:00",
        bars_per_year={"1h": 252},
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("point_value", 0), ("tick_size", float("nan")), ("qty_step", -1)],
)
def test_asset_config_rejects_invalid_numbers(field, value):
    with pytest.raises(ValueError):
        replace(config(), **{field: value})


@pytest.mark.parametrize("costs", [None, {"spread": {"points": 0.25}}])
def test_asset_config_rejects_costs_of_another_type(costs):
    with pytest.raises(ValueError, match="costs must be an AssetCosts"):
        replace(config(), costs=costs)


def test_asset_costs_reject_a_form_another_cost_uses():
    with pytest.raises(ValueError, match="costs slippage must be exactly one of"):
        AssetCosts(Points(0.0), DataSpread.BID_ASK, CashPerUnit(0.0), Financing.NONE)


def test_asset_config_rejects_invalid_session():
    with pytest.raises(ValueError):
        replace(config(), session_timezone="Mars/Olympus")
    with pytest.raises(ValueError):
        replace(config(), session_start="25:00")


def test_asset_config_rejects_invalid_annualization():
    with pytest.raises(ValueError):
        replace(config(), bars_per_year={"1h": 0})


@pytest.mark.parametrize("value", [0, 1.5, True])
def test_asset_config_rejects_invalid_min_risk_ticks(value):
    with pytest.raises(ValueError, match="min_risk_ticks"):
        replace(config(), min_risk_ticks=value)


def test_asset_config_pip_size_defaults_to_tick_size():
    assert config().pip_size == 0.1
    assert replace(config(), pip_size=0.0001).pip_size == 0.0001
    with pytest.raises(ValueError):
        replace(config(), pip_size=0)
