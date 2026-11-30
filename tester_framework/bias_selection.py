from __future__ import annotations

from dataclasses import dataclass

from .bias_rows import BASELINE, BiasRelation


MIN_TRADES = 30
TOO_FEW_TRADES = "too few trades"
NO_GAIN = "no gain over baseline"
CANDIDATE_ROWS = (BiasRelation.WITH, BiasRelation.WITH_OR_FLAT)


@dataclass(frozen=True)
class BiasSelection:
    row: dict[str, object] | None
    baseline: dict[str, object] | None
    reason: str


def has_too_few_trades(row: dict[str, object]) -> bool:
    return row["Trades"] < MIN_TRADES


def select_bias(rows: list[dict[str, object]]) -> BiasSelection:
    baselines = {row["Bias TF"]: row for row in rows if row["Row"] == BASELINE}
    candidates = [row for row in rows if row["Row"] in CANDIDATE_ROWS and not has_too_few_trades(row)]
    if not candidates:
        return BiasSelection(None, None, TOO_FEW_TRADES)

    def gain(row: dict[str, object]) -> float:
        return row["_expectancy"] - baselines[row["Bias TF"]]["_expectancy"]

    methods = list(dict.fromkeys(row["Method"] for row in rows))
    bias_timeframes = list(dict.fromkeys(row["Bias TF"] for row in rows))

    def order(row: dict[str, object]) -> tuple[int, int, int]:
        return methods.index(row["Method"]), bias_timeframes.index(row["Bias TF"]), CANDIDATE_ROWS.index(row["Row"])

    gaining = sorted((row for row in candidates if gain(row) > 0), key=order)
    if not gaining:
        return BiasSelection(None, None, NO_GAIN)
    selected = max(gaining, key=gain)
    return BiasSelection(selected, baselines[selected["Bias TF"]], "")


def beat_baseline_out_of_sample(selection: BiasSelection) -> bool:
    return selection.row["_oos_expectancy"] > selection.baseline["_oos_expectancy"]


__all__ = ["BiasSelection", "TOO_FEW_TRADES", "beat_baseline_out_of_sample", "has_too_few_trades", "select_bias"]
