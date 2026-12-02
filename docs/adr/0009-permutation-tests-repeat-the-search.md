# Permutation tests repeat the search and shuffle one period

A permutation test asks whether luck could produce a score, so each permutation repeats whatever produced the real one: the whole sweep in-sample, the rank 1 variant out-of-sample, every choice in a walk-forward. The in-sample test shuffles only bars before the cutoff. The other two shuffle only bars from the cutoff on. Each permutation is one price history per asset, with every low timeframe built from it. The default scheme swaps bars at the same local time of the market session, because our strategies depend on session windows; the other swaps any bars.

## Considered Options

- **Re-scoring only the chosen variant in-sample**: rejected because it leaves out the luck of choosing among many variants.
- **Shuffling whole days (`day_blocks`)**: left out because it keeps each opening range together with its outcome, so it has little power on the intraday strategies.
- **Shuffling each low timeframe on its own**: rejected because one permutation would then mix unrelated price histories.
- **Including the selected bias**: left out because shuffled prices test the strategy and the bias together. A test that shifts the bias in time is separate work (see ADR 0008).

## Consequences

- Both schemes lose volatility clustering, and `time_of_day` mixes bars of different days, so p-values can be too good.
- Futures contracts and roll gaps stay at their real bars, and FX ask prices move with their bid.
- A run with a smaller low timeframe shuffles smaller bars for every timeframe, so p-values of different sweeps are not comparable.
- A p-value covers only the variants of its own run. Earlier searches are not included.
- A full sweep per permutation is expensive, so the tests are off unless asked for.
