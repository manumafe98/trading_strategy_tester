from __future__ import annotations

from functools import lru_cache
from datetime import date, time
from pathlib import Path
import re

import pandas as pd

from .costs import Financing, Swap
from .financing import FinancingSchedule, funding_schedule, swap_schedule
from .models import AssetConfig
from .settings import TIMEFRAMES, default_data_dir


__all__ = [
    "ASK_COLUMNS", "ASK_ESTIMATED", "BAR_DURATIONS", "bar_closes", "load_data", "load_financing", "load_history", "market_session_starts",
    "normalize_data", "reject_ask_below_bid", "require_ask_columns", "session_labels", "session_offset", "time_period_args",
]
OHLCV = ["open", "high", "low", "close", "volume"]
ASK_COLUMNS = ["ask_open", "ask_high", "ask_low", "ask_close"]
ASK_SOURCE = "ask_source"
REAL_ASK_SOURCE = "histdata"
ASK_ESTIMATED = "ask_estimated"
RESAMPLE_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
OPTIONAL_RESAMPLE_AGG = {
    "contract": "last", "ask_open": "first", "ask_high": "max", "ask_low": "min", "ask_close": "last", ASK_ESTIMATED: "max",
}
BAR_DURATIONS = {
    timeframe: pd.Timedelta(minutes=minutes)
    for timeframe, minutes in {"1m": 1, "2m": 2, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "1d": 1440}.items()
}
CALENDAR_PERIOD = re.compile(r"^(\d{4})(?:-(\d{4}))?$")
ROLLING_PERIOD = re.compile(r"^[1-9]\d*(d|mo|y)$")
SUPPORTED_PERIODS = "--time_period must use Nd, Nmo, Ny, max, YYYY, or YYYY-YYYY"


def time_period_args(period: str) -> dict[str, str]:
    value = str(period).strip().lower()
    match = CALENDAR_PERIOD.fullmatch(value)
    if match:
        start_year = int(match.group(1))
        end_year = int(match.group(2) or start_year)
        if end_year < start_year:
            raise ValueError(f"{SUPPORTED_PERIODS}; the year range must increase")
        try:
            start = date(start_year, 1, 1)
            end = date(end_year + 1, 1, 1)
        except ValueError:
            raise ValueError(f"{SUPPORTED_PERIODS}; it contains an unsupported year") from None
        return {"start": start.isoformat(), "end": end.isoformat()}
    if value == "max" or ROLLING_PERIOD.fullmatch(value):
        return {"period": value}
    raise ValueError(SUPPORTED_PERIODS)


def require_ask_columns(df: pd.DataFrame, asset: str) -> None:
    missing = [column for column in ASK_COLUMNS if column not in df]
    if missing:
        raise ValueError(f"{asset} costs spread bid_ask needs ask prices; data missing columns: {', '.join(missing)}")


def reject_ask_below_bid(df: pd.DataFrame) -> None:
    if any((df[f"ask_{price}"] < df[price]).any() for price in ("open", "high", "low", "close")):
        raise ValueError("Data contains ask prices below bid")


def _has_invalid_ranges(df: pd.DataFrame, prefix: str = "") -> bool:
    opened, high, low, close = (f"{prefix}{price}" for price in ("open", "high", "low", "close"))
    invalid = (df[high] < df[[opened, low, close]].max(axis=1)) | (df[low] > df[[opened, high, close]].min(axis=1))
    return bool(invalid.any())


def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    if "volume" not in df:
        df["volume"] = 0
    missing = [c for c in OHLCV if c not in df]
    if missing:
        raise ValueError(f"Data missing columns: {', '.join(missing)}")
    idx = pd.to_datetime(df.index, utc=True).tz_convert(None)
    df = df[OHLCV + [column for column in ("contract", *ASK_COLUMNS, ASK_ESTIMATED) if column in df]]
    df.index = idx
    df.index.name = "time"
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_index()
    if _has_invalid_ranges(df):
        raise ValueError("Data contains invalid OHLC ranges")
    ask_columns = [column for column in ASK_COLUMNS if column in df]
    if df[ask_columns].isna().any(axis=None):
        raise ValueError("Data has rows without ask prices")
    if ask_columns == ASK_COLUMNS:
        if _has_invalid_ranges(df, "ask_"):
            raise ValueError("Data contains invalid ask OHLC ranges")
        reject_ask_below_bid(df)
    return df


def session_offset(session_start: str) -> pd.Timedelta:
    value = time.fromisoformat(session_start)
    return pd.Timedelta(hours=value.hour, minutes=value.minute, seconds=value.second)


def session_labels(index, timezone: str, session_start: str) -> pd.DatetimeIndex:
    local = pd.DatetimeIndex(pd.to_datetime(index, utc=True)).tz_convert(timezone).tz_localize(None)
    return (local - session_offset(session_start)).normalize()


def market_session_starts(labels: pd.DatetimeIndex, asset_cfg: AssetConfig) -> pd.DatetimeIndex:
    return (
        (pd.DatetimeIndex(labels) + session_offset(asset_cfg.session_start))
        .tz_localize(asset_cfg.session_timezone, ambiguous="raise", nonexistent="raise")
        .tz_convert("UTC")
        .tz_localize(None)
    )


def bar_closes(starts: pd.DatetimeIndex, low_timeframe: str, asset_cfg: AssetConfig) -> pd.DatetimeIndex:
    if low_timeframe != "1d":
        return starts + BAR_DURATIONS[low_timeframe]
    labels = session_labels(starts, asset_cfg.session_timezone, asset_cfg.session_start)
    return market_session_starts(labels + pd.Timedelta(days=1), asset_cfg)


def resample_data(df: pd.DataFrame, rule: str | None, asset_cfg: AssetConfig | None = None) -> pd.DataFrame:
    if rule:
        agg = RESAMPLE_AGG | {column: how for column, how in OPTIONAL_RESAMPLE_AGG.items() if column in df}
        if rule == "1D" and asset_cfg is not None:
            df = df.copy()
            offset = session_offset(asset_cfg.session_start)
            df.index = (
                pd.DatetimeIndex(df.index).tz_localize("UTC").tz_convert(asset_cfg.session_timezone).tz_localize(None)
                - offset
            )
            df = df.resample(rule, closed="left", label="left").agg(agg)
            df.index = market_session_starts(df.index, asset_cfg)
        else:
            df = df.resample(rule).agg(agg)
        df = df.dropna(subset=["open", "high", "low", "close"])
    return df


def load_history(asset: str, asset_cfg: AssetConfig) -> pd.DataFrame:
    path = local_csv_path(asset, default_data_dir())
    return read_local_csv(path, asset_cfg.session_timezone, asset_cfg.session_start)


def load_data(asset: str, asset_cfg: AssetConfig, timeframe: str, period: str, data_dir: Path | None = None) -> pd.DataFrame:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unknown timeframe {timeframe}. Add it to TIMEFRAMES in tester_framework/settings.py")
    path = local_csv_path(asset, data_dir or default_data_dir())
    try:
        df = read_local_csv(path, asset_cfg.session_timezone, asset_cfg.session_start)
    except ValueError as exc:
        raise ValueError(f"{asset} {timeframe}: {exc}") from exc
    rule = TIMEFRAMES[timeframe]
    if rule == "1D":
        df = filter_local_period(resample_data(df, rule, asset_cfg), period)
    else:
        df = resample_data(filter_local_period(df, period), rule, asset_cfg)
    if df.empty:
        raise ValueError(f"No local data for {asset} {timeframe} {period}")
    return df


def load_financing(
    asset: str,
    asset_cfg: AssetConfig,
    low_timeframe: str,
    data: pd.DataFrame,
    data_dir: Path | None = None,
) -> FinancingSchedule | None:
    financing = asset_cfg.costs.financing
    if financing == Financing.NONE:
        return None
    data_dir = data_dir or default_data_dir()
    path = policy_rates_csv_path(asset, data_dir) if isinstance(financing, Swap) else funding_csv_path(asset, data_dir)
    try:
        data_end = bar_closes(data.index[-1:], low_timeframe, asset_cfg)[0]
        if isinstance(financing, Swap):
            rates = read_rates(path, "date", [financing.base_currency, financing.quote_currency])
            return swap_schedule(financing, rates, data.index[0], data_end)
        return funding_schedule(read_rates(path, "timestamp", ["rate"])["rate"], data.index[0], data_end)
    except ValueError as exc:
        raise ValueError(f"{asset} {low_timeframe}: {exc}") from exc


def read_rates(path: Path, time_column: str, rate_columns: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [column for column in (time_column, *rate_columns) if column not in df]
    if missing:
        raise ValueError(f"{path} missing columns: {', '.join(missing)}")
    for column in rate_columns:
        if not df.empty and not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"{path} column {column} is not numeric")
    times = pd.DatetimeIndex(pd.to_datetime(df[time_column], utc=True)).tz_convert(None)
    return df[rate_columns].astype(float).set_index(times)


def local_csv_path(asset: str, data_dir: Path) -> Path:
    return _only_csv("local", asset, data_dir, f"*/{asset.upper()}/*.csv")


def funding_csv_path(asset: str, data_dir: Path) -> Path:
    return _only_csv("funding", asset, data_dir, f"*/{asset.upper()}/funding/*.csv")


def policy_rates_csv_path(asset: str, data_dir: Path) -> Path:
    return _only_csv("policy rates", asset, data_dir, "forex/rates/*.csv")


def _only_csv(kind: str, asset: str, data_dir: Path, pattern: str) -> Path:
    matches = sorted(data_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {kind} CSV for {asset} under {data_dir}")
    if len(matches) > 1:
        found = ", ".join(str(path) for path in matches)
        raise ValueError(f"Multiple {kind} CSVs for {asset}: {found}")
    return matches[0]


def _continuous_futures(df: pd.DataFrame, timezone: str, session_start: str) -> pd.DataFrame:
    work = df.copy()
    work["_session"] = session_labels(work.index, timezone, session_start)
    volume = work.groupby(["_session", "symbol"])["volume"].sum().unstack(fill_value=0)
    available = work.groupby(["_session", "symbol"]).size().unstack(fill_value=0).gt(0)
    ranked = volume.shift(1).where(available)
    valid = ranked.notna().any(axis=1)
    chosen = ranked[valid].idxmax(axis=1).rename("_chosen")
    work = work.join(chosen, on="_session")
    work = work[work["symbol"] == work["_chosen"]].drop(columns=["symbol", "_session"])
    work = work.rename(columns={"_chosen": "contract"})
    if work.index.has_duplicates:
        raise ValueError("continuous futures selection produced duplicate timestamps")
    return work


@lru_cache(maxsize=1)
def read_local_csv(path: Path, session_timezone: str = "UTC", session_start: str = "00:00") -> pd.DataFrame:
    try:
        columns = pd.read_csv(path, nrows=0).columns
    except pd.errors.ParserError as exc:
        raise ValueError(f"{path} is not a valid CSV: {exc}") from exc
    original = {str(column).lower(): column for column in columns}
    time_column = original.get("timestamp") or original.get("ts_event")
    if time_column is None:
        raise ValueError(f"{path} missing timestamp or ts_event column")
    missing = [column for column in OHLCV if column not in original]
    if missing:
        raise ValueError(f"{path} missing columns: {', '.join(missing)}")
    symbol_column = original.get("symbol")
    price_columns = OHLCV + [column for column in ASK_COLUMNS if column in original]
    usecols = [time_column] + [original[column] for column in price_columns]
    source_column = original.get(ASK_SOURCE)
    if source_column is not None:
        usecols.append(source_column)
    if symbol_column is not None:
        usecols.append(symbol_column)
    try:
        df = pd.read_csv(path, usecols=usecols, index_col=time_column)
    except pd.errors.ParserError as exc:
        raise ValueError(f"{path} is not a valid CSV: {exc}") from exc
    renames = {original[column]: column for column in price_columns}
    if symbol_column is not None:
        renames[symbol_column] = "symbol"
    df = df.rename(columns=renames)
    for column in price_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"{path} column {original[column]} is not numeric")
    if source_column is not None:
        df[ASK_ESTIMATED] = (df.pop(source_column) != REAL_ASK_SOURCE).astype(float)
    if symbol_column is not None:
        df = _continuous_futures(df, session_timezone, session_start)
    return normalize_data(df)


def filter_local_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    period_args = time_period_args(period)
    if "start" in period_args:
        start = pd.Timestamp(period_args["start"])
        end = pd.Timestamp(period_args["end"])
        return df[(df.index >= start) & (df.index < end)]
    value = period_args["period"]
    if value == "max":
        return df
    if value.endswith("d") and value[:-1].isdigit():
        delta = pd.Timedelta(days=int(value[:-1]))
    elif value.endswith("mo") and value[:-2].isdigit():
        delta = pd.DateOffset(months=int(value[:-2]))
    elif value.endswith("y") and value[:-1].isdigit():
        delta = pd.DateOffset(years=int(value[:-1]))
    latest = df.index.max()
    return df[df.index >= latest - delta]
