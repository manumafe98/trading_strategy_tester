from __future__ import annotations

import json
import os
from pathlib import Path

from .costs import AssetCosts
from .models import AssetConfig, Margin


DEFAULT_TIMEFRAMES = ["1h"]
FINANCIAL_COLUMNS = ("Return", "Max DD", "Sharpe Ratio", "Return / DD", "Profit Factor")
OOS_FINANCIAL_COLUMNS = {
    "OOS Return": "Return", "OOS Max DD": "Max DD", "OOS Sharpe": "Sharpe Ratio", "OOS Return / DD": "Return / DD",
    "OOS Profit Factor": "Profit Factor",
}
BREAK_EVEN_COLUMN = "Break-even Cost Multiplier"
ESTIMATED_ASK_COLUMN = "Estimated Ask Trades"
SPLIT_COLUMNS = ("OOS Trades", *OOS_FINANCIAL_COLUMNS, "IS Rank", "OOS Rank", "WFE", "Spanning", "Selected")
COST_PAIR_COLUMNS = ("W", "BE", "L", "Win Rate", "Expectancy R", *FINANCIAL_COLUMNS, *OOS_FINANCIAL_COLUMNS, "WFE")
DEFAULT_SELECT_BY = "return_dd"
DEFAULT_SELECT_TOP = 5
DEFAULT_MIN_TRADES = 30
DEFAULT_MAX_VARIANTS = 2000
DEFAULT_PERMUTATION_SCHEME = "time_of_day"
DEFAULT_PERMUTATION_SEED = 0
ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
RESULTS_DIR = ROOT / "results"
STRATEGY_DIR = ROOT / "strategy"
TRADES_DIR = ROOT / "trades"
DATA_DIR_ENV = "TESTER_DATA_DIR"

TIMEFRAMES = {
    "1m": None,
    "2m": "2min",
    "5m": "5min",
    "10m": "10min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "1d": "1D",
}


def default_data_dir() -> Path:
    return Path(os.environ.get(DATA_DIR_ENV) or ROOT / "data")


def load_assets() -> dict[str, AssetConfig]:
    path = CONFIG_DIR / "assets.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing asset config: {path}")
    raw_assets = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_assets, dict):
        raise ValueError(f"{path} must contain an object of asset configurations")
    assets = {}
    required = set(AssetConfig.__dataclass_fields__) - {"pip_size", "margin"}
    for name, raw in raw_assets.items():
        if not isinstance(raw, dict):
            raise ValueError(f"{name} asset config must be an object")
        missing = sorted(required - raw.keys())
        if missing:
            raise ValueError(f"{name} missing asset config keys: {', '.join(missing)}")
        try:
            raw_bars = raw["bars_per_year"]
            if not isinstance(raw_bars, dict):
                raise ValueError("bars_per_year must be an object")
            if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_bars.values()):
                raise ValueError("bars_per_year values must be integers")
            missing_bars = sorted(set(TIMEFRAMES) - raw_bars.keys())
            if missing_bars:
                raise ValueError(f"bars_per_year missing timeframes: {', '.join(missing_bars)}")
            costs = AssetCosts.from_config(raw["costs"])
            assets[name.upper()] = AssetConfig(
                point_value=float(raw["point_value"]),
                tick_size=float(raw["tick_size"]),
                qty_step=float(raw["qty_step"]),
                min_qty=float(raw["min_qty"]),
                min_risk_ticks=raw["min_risk_ticks"],
                costs=costs,
                session_timezone=str(raw["session_timezone"]),
                session_start=str(raw["session_start"]),
                bars_per_year={str(tf): value for tf, value in raw_bars.items()},
                pip_size=float(raw["pip_size"]) if "pip_size" in raw else None,
                margin=Margin.from_config(raw["margin"]) if "margin" in raw else None,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} invalid asset config: {exc}") from exc
    return assets


__all__ = [
    "BREAK_EVEN_COLUMN",
    "CONFIG_DIR",
    "DATA_DIR_ENV",
    "DEFAULT_MAX_VARIANTS",
    "DEFAULT_PERMUTATION_SCHEME",
    "DEFAULT_PERMUTATION_SEED",
    "DEFAULT_SELECT_BY",
    "DEFAULT_SELECT_TOP",
    "DEFAULT_TIMEFRAMES",
    "ESTIMATED_ASK_COLUMN",
    "COST_PAIR_COLUMNS",
    "FINANCIAL_COLUMNS",
    "OOS_FINANCIAL_COLUMNS",
    "RESULTS_DIR",
    "ROOT",
    "SPLIT_COLUMNS",
    "STRATEGY_DIR",
    "TIMEFRAMES",
    "TRADES_DIR",
    "default_data_dir",
    "load_assets",
]
