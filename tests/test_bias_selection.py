from __future__ import annotations

import math

import pytest

from tester_framework.bias_rows import BASELINE, BiasRelation
from tester_framework.bias_selection import select_bias

NEAR, FAR = "15m", "1h"


def group(bias_timeframe, baseline, methods) -> list[dict]:
    def row(method, name, expectancy, trades=30):
        return {"Method": method, "Bias TF": bias_timeframe, "Row": str(name), "Trades": trades, "_expectancy": expectancy}

    rows = [row("", BASELINE, baseline)]
    for method, relations in methods.items():
        values = {relation: (baseline, 30) for relation in BiasRelation} | relations
        rows += [row(method, relation, *value) for relation, value in values.items()]
    return rows


def selected(*groups, min_trades=30):
    selection = select_bias([row for rows in groups for row in rows], min_trades)
    row = selection.row
    return row and (row["Method"], row["Bias TF"], row["Row"]), selection.reason


WITH, WITH_OR_FLAT = BiasRelation.WITH, BiasRelation.WITH_OR_FLAT
NO_GAIN, TOO_FEW = (None, "no gain over baseline"), (None, "too few trades")


def test_the_largest_gain_wins():
    rows = group(NEAR, 0.1, {"rsi50": {WITH: (0.2, 30)}, "vote": {WITH: (0.15, 30), WITH_OR_FLAT: (0.3, 30)}})

    assert selected(rows) == (("vote", NEAR, "With + flat"), "")


def test_near_and_far_rows_are_compared_with_their_own_baselines():
    near = group(NEAR, 0.3, {"rsi50": {WITH: (0.35, 30)}})
    far = group(FAR, -0.2, {"rsi50": {WITH: (0.0, 30)}})

    assert selected(near, far) == (("rsi50", FAR, "With"), "")


@pytest.mark.parametrize(
    ("min_trades", "trades", "outcome"),
    [(30, 29, TOO_FEW), (30, 30, (("rsi50", NEAR, "With"), "")), (12, 11, TOO_FEW), (12, 12, (("rsi50", NEAR, "With"), ""))],
)
def test_a_candidate_needs_the_trade_floor(min_trades, trades, outcome):
    rows = group(NEAR, 0.1, {"rsi50": {WITH: (0.9, trades), WITH_OR_FLAT: (0.0, trades)}})

    assert selected(rows, min_trades=min_trades) == outcome


def test_a_lower_trade_floor_lets_a_larger_gain_on_fewer_trades_win():
    rows = group(NEAR, 0.1, {"rsi50": {WITH: (0.9, 20), WITH_OR_FLAT: (0.2, 30)}})

    assert selected(rows, min_trades=20) == (("rsi50", NEAR, "With"), "")


def test_a_larger_gain_on_too_few_trades_does_not_win():
    rows = group(NEAR, 0.1, {"rsi50": {WITH: (0.9, 29), WITH_OR_FLAT: (0.2, 30)}})

    assert selected(rows) == (("rsi50", NEAR, "With + flat"), "")


def test_against_and_flat_rows_are_never_candidates():
    against, flat = BiasRelation.AGAINST, BiasRelation.FLAT

    assert selected(group(NEAR, 0.1, {"rsi50": {against: (0.9, 99), flat: (0.9, 99)}})) == NO_GAIN
    assert selected(
        group(NEAR, 0.1, {"rsi50": {WITH: (0.9, 5), WITH_OR_FLAT: (0.9, 5), against: (0.9, 99), flat: (0.9, 99)}})
    ) == TOO_FEW


@pytest.mark.parametrize("expectancy", [0.1, 0.05, math.nan])
def test_a_gain_must_be_positive(expectancy):
    assert selected(group(NEAR, 0.1, {"rsi50": {WITH: (expectancy, 30), WITH_OR_FLAT: (0.0, 2)}})) == NO_GAIN


def test_a_row_over_a_baseline_without_trades_has_no_gain():
    assert selected(group(NEAR, math.nan, {"rsi50": {WITH: (0.5, 30)}})) == NO_GAIN


def test_one_row_reaching_the_trade_floor_makes_the_reason_no_gain():
    assert selected(group(NEAR, 0.1, {"rsi50": {WITH: (0.9, 29)}}), group(FAR, 0.1, {"rsi50": {WITH: (0.0, 30)}})) == NO_GAIN


def test_gains_are_compared_unrounded():
    rows = group(NEAR, 0.1, {"rsi50": {WITH: (0.100001, 30)}, "vote": {WITH: (0.100002, 30)}})

    assert selected(rows) == (("vote", NEAR, "With"), "")


def test_a_tie_goes_to_the_first_method_before_the_near_bias_timeframe():
    near = group(NEAR, 0.0, {"vote": {}, "rsi50": {WITH: (0.2, 30)}})
    far = group(FAR, 0.0, {"vote": {WITH_OR_FLAT: (0.2, 30)}, "rsi50": {}})

    assert selected(near, far) == (("vote", FAR, "With + flat"), "")


def test_a_tie_within_a_method_goes_to_near_before_with():
    near = group(NEAR, 0.0, {"rsi50": {WITH_OR_FLAT: (0.2, 30)}})
    far = group(FAR, 0.0, {"rsi50": {WITH: (0.2, 30)}})

    assert selected(near, far) == (("rsi50", NEAR, "With + flat"), "")


def test_a_tie_within_a_bias_timeframe_goes_to_with_before_with_or_flat():
    assert selected(group(NEAR, 0.0, {"rsi50": {WITH: (0.2, 30), WITH_OR_FLAT: (0.2, 30)}})) == (("rsi50", NEAR, "With"), "")


def test_no_rows_select_nothing():
    assert selected() == TOO_FEW
