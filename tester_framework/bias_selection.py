from __future__ import annotations

from dataclasses import dataclass

from .bias_rows import BiasRelation, baselines_by_bias_timeframe, gain


TOO_FEW_TRADES = "too few trades"
NO_GAIN = "no gain over baseline"
CANDIDATE_ROWS = (BiasRelation.WITH, BiasRelation.WITH_OR_FLAT)


@dataclass(frozen=True)
class BiasSelection:
    row: dict[str, object] | None
    baseline: dict[str, object] | None
    reason: str


def has_too_few_trades(row: dict[str, object], min_trades: int) -> bool:
    return row["Trades"] < min_trades


def select_bias(rows: list[dict[str, object]], min_trades: int) -> BiasSelection:
    baselines = baselines_by_bias_timeframe(rows)
    candidates = [row for row in rows if row["Row"] in CANDIDATE_ROWS and not has_too_few_trades(row, min_trades)]
    if not candidates:
        return BiasSelection(None, None, TOO_FEW_TRADES)

    methods = list(dict.fromkeys(row["Method"] for row in rows))
    bias_timeframes = list(dict.fromkeys(row["Bias TF"] for row in rows))

    def order(row: dict[str, object]) -> tuple[int, int, int]:
        return methods.index(row["Method"]), bias_timeframes.index(row["Bias TF"]), CANDIDATE_ROWS.index(row["Row"])

    gaining = sorted((row for row in candidates if gain(row, baselines) > 0), key=order)
    if not gaining:
        return BiasSelection(None, None, NO_GAIN)
    selected = max(gaining, key=lambda row: gain(row, baselines))
    return BiasSelection(selected, baselines[selected["Bias TF"]], "")


def beat_baseline_out_of_sample(selection: BiasSelection) -> bool:
    return selection.row["_oos_expectancy"] > selection.baseline["_oos_expectancy"]


__all__ = ["BiasSelection", "TOO_FEW_TRADES", "beat_baseline_out_of_sample", "has_too_few_trades", "select_bias"]
