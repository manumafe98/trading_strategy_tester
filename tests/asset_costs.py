from __future__ import annotations

from tester_framework.costs import AssetCosts, CashPerUnit, Financing, Points


def fixed_costs(spread: float = 0.0, slippage: float = 0.0, commission: float = 0.0) -> AssetCosts:
    return AssetCosts(Points(spread), Points(slippage), CashPerUnit(commission), Financing.NONE)
