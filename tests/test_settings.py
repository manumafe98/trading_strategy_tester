from __future__ import annotations

import json

import pytest

from tester_framework import settings
from tester_framework.costs import AssetCosts, Financing, Percent, Points, TakerMakerPercent
from tester_framework.settings import TIMEFRAMES, load_assets
from tests.asset_costs import fixed_costs, percent_costs


def test_configured_assets_have_complete_annualization():
    assets = load_assets()
    assert all(set(asset.bars_per_year) >= set(TIMEFRAMES) for asset in assets.values())
    assert assets["BTCUSDT"].bars_per_year["1h"] == 8760
    assert assets["EURUSD"].bars_per_year["1h"] == 6048
    assert assets["MGC"].bars_per_year["1h"] == 5796


def test_configured_assets_define_min_risk_ticks():
    assets = load_assets()
    assert {name: asset.min_risk_ticks for name, asset in assets.items()} == {
        "MNQ": 4, "MES": 4, "MGC": 4, "EURUSD": 1, "GBPUSD": 1, "BTCUSDT": 1,
    }


def test_load_assets_fails_when_min_risk_ticks_missing(tmp_path, monkeypatch):
    raw = json.loads((settings.CONFIG_DIR / "assets.json").read_text(encoding="utf-8"))
    del raw["MNQ"]["min_risk_ticks"]
    (tmp_path / "assets.json").write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError, match="MNQ missing asset config keys: min_risk_ticks"):
        load_assets()


def test_configured_pip_sizes_default_to_tick_size_outside_forex():
    assets = load_assets()
    assert {name: asset.pip_size for name, asset in assets.items()} == {
        "MNQ": 0.25, "MES": 0.25, "MGC": 0.1, "EURUSD": 0.0001, "GBPUSD": 0.0001, "BTCUSDT": 0.1,
    }


def test_default_data_dir_reads_tester_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TESTER_DATA_DIR", str(tmp_path))
    assert settings.default_data_dir() == tmp_path


def test_default_data_dir_falls_back_to_checkout_data(monkeypatch):
    monkeypatch.delenv("TESTER_DATA_DIR", raising=False)
    assert settings.default_data_dir() == settings.ROOT / "data"


def raw_assets():
    return json.loads((settings.CONFIG_DIR / "assets.json").read_text(encoding="utf-8"))


def test_configured_assets_state_their_costs():
    assert {name: asset.costs for name, asset in load_assets().items()} == {
        "MNQ": fixed_costs(spread=0.25, slippage=0.25, commission=0.75),
        "MES": fixed_costs(spread=0.25, slippage=0.25, commission=0.75),
        "MGC": fixed_costs(spread=0.1, slippage=0.1, commission=1.15),
        "EURUSD": fixed_costs(spread=0.0001, slippage=0.00005, commission=0.0),
        "GBPUSD": fixed_costs(spread=0.0001, slippage=0.00005, commission=0.0),
        "BTCUSDT": AssetCosts(Points(0.1), Percent(0.01), TakerMakerPercent(taker_percent=0.05, maker_percent=0.02), Financing.NONE),
    }


@pytest.fixture
def load_mnq_costs(tmp_path, monkeypatch):
    raw = raw_assets()["MNQ"]

    def load(costs):
        (tmp_path / "assets.json").write_text(json.dumps({"MNQ": raw | {"costs": costs}}), encoding="utf-8")
        monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path)
        return load_assets()["MNQ"].costs

    return load


MNQ_COSTS = raw_assets()["MNQ"]["costs"]
SWAP = {"base_currency": "EUR", "quote_currency": "USD", "annual_markup_percent": 1}


@pytest.mark.parametrize("cost", ["spread", "slippage", "commission", "financing"])
def test_load_assets_fails_when_a_cost_is_missing(load_mnq_costs, cost):
    costs = {name: form for name, form in MNQ_COSTS.items() if name != cost}
    with pytest.raises(ValueError, match=f"MNQ invalid asset config: costs missing: {cost}"):
        load_mnq_costs(costs)


def test_load_assets_fails_on_an_unknown_cost(load_mnq_costs):
    with pytest.raises(ValueError, match="costs unknown: spread_points"):
        load_mnq_costs(MNQ_COSTS | {"spread_points": 0.25})


@pytest.mark.parametrize("costs", [None, 5, [], "none"])
def test_load_assets_fails_when_costs_is_not_an_object(load_mnq_costs, costs):
    with pytest.raises(ValueError, match="MNQ invalid asset config: costs must be an object"):
        load_mnq_costs(costs)


@pytest.mark.parametrize(
    ("cost", "form"),
    [
        ("spread", {"points": 0.25, "percent": 0.01}),
        ("spread", {}),
        ("spread", 0.25),
        ("spread", "none"),
        ("slippage", {"points": 0.25, "percent": 0.01}),
        ("slippage", "bid_ask"),
        ("commission", {"cash_per_unit": 1.25, "taker_percent": 0.05, "maker_percent": 0.02}),
        ("commission", {"cash_per_unit": 1.25, "taker_percent": 0.05}),
        ("commission", {"taker_percent": 0.05}),
        ("commission", {"points": 0.25}),
        ("financing", {"base_currency": "EUR", "quote_currency": "USD"}),
        ("financing", ["none", "funding"]),
        ("financing", "bid_ask"),
    ],
)
def test_load_assets_fails_when_a_cost_is_not_in_exactly_one_form(load_mnq_costs, cost, form):
    with pytest.raises(ValueError, match=f"costs {cost} must be exactly one of"):
        load_mnq_costs(MNQ_COSTS | {cost: form})


def test_load_assets_accepts_percentage_costs(load_mnq_costs):
    costs = {
        "spread": {"percent": 0.4},
        "slippage": {"percent": 0.1},
        "commission": {"taker_percent": 1.0, "maker_percent": 0.5},
        "financing": "none",
    }

    assert load_mnq_costs(costs) == percent_costs(spread=0.4, slippage=0.1, taker=1.0, maker=0.5)


def test_load_assets_accepts_funding(load_mnq_costs):
    assert load_mnq_costs(MNQ_COSTS | {"financing": "funding"}).financing == Financing.FUNDING


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True, "0.25", None])
@pytest.mark.parametrize(
    ("cost", "form", "field"),
    [
        ("spread", {"points": 0}, "points"),
        ("spread", {"percent": 0}, "percent"),
        ("slippage", {"points": 0}, "points"),
        ("slippage", {"percent": 0}, "percent"),
        ("commission", {"cash_per_unit": 0}, "cash_per_unit"),
        ("commission", {"taker_percent": 0, "maker_percent": 0}, "taker_percent"),
        ("commission", {"taker_percent": 0, "maker_percent": 0}, "maker_percent"),
        ("financing", SWAP, "annual_markup_percent"),
    ],
)
def test_load_assets_fails_on_an_invalid_cost_value(load_mnq_costs, cost, form, field, value):
    with pytest.raises(ValueError, match=f"costs {cost} {field} must be finite and non-negative"):
        load_mnq_costs(MNQ_COSTS | {cost: form | {field: value}})


@pytest.mark.parametrize(("base", "quote"), [("EUR", "EUR"), ("", "USD"), ("eur", "USD"), ("EUR", 5)])
def test_load_assets_fails_on_invalid_swap_currencies(load_mnq_costs, base, quote):
    with pytest.raises(ValueError, match="costs financing .*currenc"):
        load_mnq_costs(MNQ_COSTS | {"financing": SWAP | {"base_currency": base, "quote_currency": quote}})


@pytest.mark.parametrize(
    ("cost", "form"),
    [
        ("financing", SWAP),
    ],
)
def test_load_assets_fails_on_a_cost_form_the_engine_does_not_support_yet(load_mnq_costs, cost, form):
    with pytest.raises(ValueError, match=f"MNQ invalid asset config: costs {cost} .* is not supported yet"):
        load_mnq_costs(MNQ_COSTS | {cost: form})


def test_load_assets_accepts_a_bid_ask_spread(load_mnq_costs):
    assert load_mnq_costs(MNQ_COSTS | {"spread": "bid_ask"}).uses_bid_ask
    assert not load_mnq_costs(MNQ_COSTS).uses_bid_ask
