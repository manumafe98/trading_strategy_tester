# Trading Strategy Tester

Vocabulary for backtesting strategies ported from TradingView reference scripts: the market structure they read, the strategies themselves, and the engine that simulates their trades.

## Market structure

**CHoCH (Change of Character)**:
The first break of an active swing in the direction opposite to the previous break. It describes a change in the direction of breaks; on its own it does not confirm a trend reversal.

**Support/resistance channel**:
A price band built from pivots. It is called support when it lies below the reference price, resistance when it lies above it, and an in-price channel when the price is inside the band.
_Avoid_: S/R zone, level

**Touch**:
A low-timeframe price range overlapping a support/resistance channel: the developing high-timeframe bar's range, assembled from closed low-timeframe bars, reaching into a support or resistance channel. A pending touch keeps the first and latest bar of its current contact; a high-timeframe bar that opens clear of the channel interrupts the contact, and the next contact starts a new one.

**Fair value gap (FVG)**:
A three-bar price gap where the first bar's high stays below the third bar's low (bullish), or the first bar's low stays above the third bar's high (bearish).
_Avoid_: imbalance, gap

## Strategies

**Opening Range Breakout (ORB)**:
A strategy family that marks the high and low of the opening range, the first high-timeframe bar of a session window, and trades the first close beyond it.
_Avoid_: ORB as a name for the range itself

**`choch_sr`**:
A strategy that trades a setup: long after a touch on a support channel, short after a touch on a resistance channel.

**Setup**:
A touch followed by the first CHoCH in the opposite direction: a bullish CHoCH after a support touch, a bearish CHoCH after a resistance touch.

## Time

**Market session**:
The configured trading day of an asset, starting at its local session start time; daily bars and futures contract selection follow it.
_Avoid_: session, trading day

**Session window**:
A named local time range that limits entries for a variant and, for ORB strategies, anchors the opening range; it may cross midnight, and its window day starts at its own start time.
_Avoid_: session, trading hours

**Window day**:
The day a session window instance starts on; a bar after midnight in a window that crosses midnight belongs to the window day before.
_Avoid_: session date, trading day

**Daily break**:
The span around the 17:00 New York close when FX spreads widen until liquidity returns, taken as 16:45-18:15 New York time.
_Avoid_: rollover, spread hours

**High timeframe**:
The bar size a strategy builds its context on, selected per variant.
_Avoid_: signal timeframe, timeframe, interval

**Low timeframe**:
The bar size the strategy reads for its triggers and the engine uses to simulate fills and exits; it equals the high timeframe unless the strategy declares `LOW_TIMEFRAME`.
_Avoid_: execution timeframe, timeframe, base timeframe

**Bias timeframe**:
A bar size above a variant's high timeframe that a bias is read on; each high timeframe has a near one and a far one.
_Avoid_: level, higher timeframe

**Cutoff**:
The first bar of the out-of-sample period, always the first bar of a market session; it is set by `--oos_start` or `--oos_fraction` per asset and low timeframe, and once per asset in a run with a permutation test or a walk-forward.
_Avoid_: split date, holdout start

**In-sample period**:
The bars of the loaded time period before the cutoff, or all of them when an in-sample permutation test runs without a cutoff; variants are judged on it.
_Avoid_: training period, training set, IS data

**Out-of-sample period**:
The bars from the cutoff to the end of the loaded time period, kept back to check whether in-sample results hold.
_Avoid_: test period, test set, holdout, forward period

**Spanning trade**:
A trade that enters in the in-sample period and exits in the out-of-sample period; it counts as in-sample, while its P&L lands in the out-of-sample equity curve.
_Avoid_: straddling trade, crossover trade

## Backtest engine

**Signal**:
A strategy's request to enter: a time, a side, and a stop.
_Avoid_: order

**Bias**:
The side, long or short, or flat for no side, that a bias method reads from the closed bars of a bias timeframe; it is unavailable while there is too little history to read it. Write "lookahead bias" in full for the other meaning.
_Avoid_: trend, direction, regime

**Bias method**:
A named rule, the same for every strategy, that turns bias timeframe bars into a bias.
_Avoid_: bias indicator, bias strategy

**Close entry**:
A signal that fills at a given price on its own bar instead of at the next bar's open.

**Stop entry**:
A signal that fills when price reaches a given level during its own bar, or at the open if the bar opens beyond it.
_Avoid_: break entry, intrabar entry

**Setup time**:
The start of the latest bar a signal's setup depends on; a signal whose setup time is before the first high-timeframe bar after the previous trade's exit is discarded.

**Trade**:
A filled signal, from entry to its final exit.
_Avoid_: position, deal

**R**:
The entry-to-stop price distance of a trade, used as the unit for targets and results.
_Avoid_: risk unit

**Stop distance limits**:
The smallest and largest R a variant accepts, set per asset as a percentage of the fill price or in pips; a signal whose R falls outside them is discarded.
_Avoid_: SL size, stop size, risk bounds, R limits

**RR (risk/reward ratio)**:
The final target distance expressed as a multiple of R.

**Exit mode**:
How the engine takes profit: fixed (one target), trailing (a stop that follows the favorable extreme), or partial (equal tranches at whole-R targets and the final target).

**Session exit**:
An exit rule that closes an open trade at the end of its variant's session window.
_Avoid_: EOD exit, end-of-day exit

**Roll**:
The first bar of a market session where the chosen contract of a continuous series changes.
_Avoid_: rollover

**Roll exit**:
The forced close of a trade at the close of the last bar before a roll.

**End exit**:
The close of a trade still open on the last bar of the data, at that bar's close.

**Target fill**:
The rule for when a target counts as reached: touch (price reaches the target) or tick-through (price trades at least one tick beyond it, the default).

**Intrabar rule**:
The rule for ordering prices inside a bar: path (TradingView's open-high-low-close order, the default) or stop-first (a bar that can reach both the stop and a target exits at the stop).

**Gap exit**:
An exit filled at a bar's open because the price gapped through the stop or a target; under tick-through, a target gap fills at the target price instead.
_Avoid_: slippage exit

**Discarded signal**:
A signal that never became a trade, because of an invalid stop or entry, a short's stop at or below ask at its fill, R below the asset's minimum risk, R outside the stop distance limits, an open trade, a close entry on the last bar, a stop entry whose bar never reaches its level, a calendar filter, a fill in the 60 minutes before a roll or across one, a setup time before the first high-timeframe bar after the previous trade's exit, a size below the minimum quantity after rounding to the quantity step (the size reason), or an earlier closed trade that left net equity at or below zero (a wipe-out).
_Avoid_: skipped signal, rejected signal

**Sizing mode**:
The rule a run uses to size every trade: risk (`--risk`, the stop loses a percent of net equity), leverage (`--leverage`, the position is worth a multiple of net equity) or quantity (`--quantity`, a fixed size in the asset's own unit). Without a flag a run uses leverage 1.
_Avoid_: position sizing method

**Leverage**:
The position value of a trade divided by net equity at its fill. In leverage mode it is the value the run asks for; in risk mode it follows from the risk percent and R.
_Avoid_: gearing

**Margin**:
The equity an asset needs to hold a trade, declared per asset as a percent of position value or as cash per unit; a trade whose margin exceeds net equity at the fill is shrunk to fit.
_Avoid_: deposit, collateral

**Capped**:
A trade whose size the margin check shrank to the largest size net equity can margin; a trade shrunk below the minimum quantity is a discarded signal instead.
_Avoid_: clipped, limited

**Variant**:
One combination of strategy, asset, high timeframe, low timeframe, RR, exit mode, stop distance limits, session window, and strategy parameter values, backtested independently.
_Avoid_: run, scenario

**Strategy parameter**:
A setting a strategy declares with a default and the framework can sweep per variant.

**Selected variant**:
One of the top N variants of a strategy and asset, ranked on an in-sample metric (`--select_by`, `--select_top`) in split mode.
_Avoid_: winner, best variant, optimized variant

**Trade floor**:
The minimum in-sample trades a variant needs to be ranked with the others and selected, and a bias row needs to be selected; set by `--min_trades`, default 30.

**Bias row**:
A variant backtested on only the signals that stand in one relation to a bias: with it, with it or flat, against it, or flat.
_Avoid_: bias variant, bias filter

**Baseline**:
A variant backtested on every signal whose bias is available, whatever its side; bias rows are compared with it.
_Avoid_: no-bias run, control

**Selected bias**:
The bias row of a variant, with it or with it or flat, whose in-sample expectancy gains most over its baseline in split mode; a variant has none when no such row with enough trades gains.
_Avoid_: best bias, optimized bias

**Walk-forward efficiency (WFE)**:
A variant's out-of-sample annualized return as a percentage of its in-sample annualized return; blank when the in-sample annualized return is zero or negative.
_Avoid_: efficiency ratio, robustness score

**Walk-forward**:
A procedure that chooses a variant on a training window, trades it in the next walk-forward window, moves forward and repeats. The out-of-sample period is the bars it trades on; a split without walk-forward chooses once.
_Avoid_: rolling optimization, out-of-sample test

**Training window**:
The fixed-length stretch of bars just before a walk-forward window, on which that window's variant is chosen; a later one can include out-of-sample bars already traded.
_Avoid_: in-sample window, lookback

**Walk-forward window**:
A stretch of the out-of-sample period traded with the variant chosen on its training window; the first starts at the cutoff.
_Avoid_: test window, fold, step

**Walk-forward curve**:
The equity curve joined from the chosen variant's returns in each walk-forward window.
_Avoid_: stitched curve

**Permutation**:
A price history made by shuffling the moves of real bars and joining them again, so the bars keep their sizes and lose their order.
_Avoid_: simulation, synthetic data, shuffle

**Permutation scheme**:
The rule for which bars a permutation may swap: any bars (`free`), or only bars at the same local time of the market session (`time_of_day`).
_Avoid_: shuffle type

**Permutation p-value**:
The share of price histories, the real one included, whose score reaches the real score.
_Avoid_: significance, confidence, probability of luck

**In-sample permutation test**:
A permutation test of the search: each permutation of the in-sample period repeats the whole sweep, and its best score is compared with the real best score.
_Avoid_: Monte Carlo test

**Out-of-sample permutation test**:
A permutation test of the rank 1 variant: each permutation of the out-of-sample period keeps the in-sample period real, so the choice never changes, and the variant's out-of-sample score is compared with the real one.
_Avoid_: Monte Carlo test

**Walk-forward permutation test**:
A permutation test of the walk-forward: each permutation of the out-of-sample period repeats every choice, and the score of its walk-forward curve is compared with the real one.
_Avoid_: Monte Carlo test

**Daily Sharpe**:
The annualized mean over standard deviation of per-market-session equity returns, counting market sessions without trades.

**Result bundle**:
The output folder of one run, holding the results page, variant pages, and trade charts.
_Avoid_: report

**Gross / Net**:
A value before and after trading costs (spread, slippage, commission, financing).

**Break-even cost multiplier**:
How many times over a variant's trades could pay their spread and slippage (slippage only where the spread is the real bid/ask) before average net R reaches zero, with commission and financing fixed.
_Avoid_: cost tolerance, breakeven

**Financing**:
The charge or credit for keeping a trade open over time: swap on FX, funding on a perpetual.
_Avoid_: carry, interest, overnight fee

**Swap**:
Financing on an FX trade open through 17:00 New York, from the policy-rate difference between its two currencies and a broker markup.
_Avoid_: rollover, overnight fee

**Funding**:
Financing on a perpetual trade open at a funding time: a long pays and a short receives when the rate is positive, and the reverse when it is negative.
_Avoid_: swap, funding fee

**MFE R**:
The peak favorable value a trade reached, in R, including banked partial fills.
_Avoid_: max run-up

**Giveback R**:
The part of a trade's MFE R not kept at exit.

**Continuous series**:
An unadjusted futures price series that uses, for each market session, the contract with the highest volume in the previous market session. Roll exits keep the price difference between contracts out of trades; indicators still see it.
_Avoid_: back-adjusted series, front month
