# A directional bias filter above the high timeframe

Question: what do traders and quants mean by a directional "bias", how do they decide whether a bias filter
helps a strategy, which backtest pitfalls come with higher-timeframe and macro data, and how should an on/off
bias flag owned by the engine be designed and evaluated in this repo? Engine claims come from official docs
or source code at a pinned commit. Statistical claims come from the original papers. Doc pages were read
through a fetch tool and paper PDFs through `pdftotext`, so code lines are preferred where both exist.
"Abstract only" marks a paper read through its publisher, OpenAlex or repository abstract. "Search summary"
marks one whose abstract I saw only as a search tool quoted it. "Practitioner convention" marks ideas that
live only in trading literature. "Citation only" marks a paper whose DOI I resolved to the title but whose
text I did not read. "Unverified" means I could not trace the claim to a primary source.

**The problem.** No strategy here has a directional filter today, and none of the Pine references in
`pine_scripts_examples/` has one either. `choch_sr`'s Pine computes MA 1 and MA 2 on 15m bars, but only to
plot them (`choch_sr_mtf_strategy.pine:115-118,264-267`).

**Decided by the user.** The engine owns the bias, not a strategy. It is read a couple of levels above the
variant's high timeframe: a 15m `choch_sr` variant is judged against 1h or 4h. Which rule forms the bias is not
known, so the design must let several be compared.

## Summary

- **Ownership: the engine.** ADR 0006 is the precedent: stop distance limits moved out of `choch_sr` so that
  every strategy gets them and dropped signals show in `Discarded`.
- **Timeframe: derived from the variant's high timeframe.** The next two steps of 5m, 15m, 1h, 4h, 1d that are
  at least 3× larger: 15m gives 1h and 4h, 1h gives 4h and 1d. No academic source sets this ratio.
- **Recipe: no proven intraday one found.** An EMA stack, RSI, MACD and price versus daily levels are
  popular, but as a combination they are practitioner convention. Most are trend measures of one price, so
  their votes overlap. The closest intraday test found no profit after data-snooping correction.
- **Macro has two parts:**
  - **Regime (VIX, rates):** says when or how hard to trade. It is not a side.
  - **Cross-asset bias (DXY):** can say a side, but on EURUSD it is largely the pair itself inverted.
- **Macro data is not in the repo.** `data/` holds six 1m series and no macro series. Daily VIX and real-yield
  files are free; the real cost is publication lag and few independent regimes in seven years.
- **Evaluate by tagging, not by many reruns.** Stamp every signal with every bias component on one baseline
  run. Compare with-bias against against-bias trades **within each side**, so a rising market does not make
  "long" look skilful. Then confirm the one chosen rule with a real filter-on run, out of sample.
- **The search must be paid for.** With several methods and timeframes, use one permutation test of the best
  method, not a p-value per method.
- **Lookahead is the main implementation risk.** Use only bias bars closed at or before the signal bar's
  start, and macro values only after their publication time.
- **Build order:** (1) engine tagging with price-only components, (2) the on/off axis, (3) own volatility, then
  VIX, as a regime tag, (4) anything else only if a tag shows something.

## 1. What "bias" means

A directional or higher-timeframe bias is a rule that reads a larger bar size and permits only one side on
the bar size the strategy trades. The definitions in use:

| Definition | Rule (long allowed when ...) | Evidence |
|---|---|---|
| Moving-average trend | the higher-timeframe close is above its SMA/EMA | On the daily Dow Jones Index from 1897 to 1986, moving-average buy signals earned more than sell signals, with less volatility, in [Brock, Lakonishok & LeBaron (1992)](https://doi.org/10.1111/j.1540-6261.1992.tb04681.x) (abstract only). [Sullivan, Timmermann & White (1999)](https://doi.org/10.1111/0022-1082.00163) re-tested an expanded set of those rules on 100 years of daily DJIA data with White's Reality Check (abstract only; the abstract text I read stops before its conclusion, so the outcome is **unverified** here). Faber's 10-month SMA timing filter is often cited as SSRN 962461; I could not open that record: **unverified**. |
| Time-series momentum | the past return over a lookback is positive | [Moskowitz, Ooi & Pedersen (2012)](https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250), JFE 104(2), found it in each of 58 liquid futures across equity indices, currencies, commodities and bonds, persisting about 1-12 months (abstract only). |
| Market structure | the higher timeframe makes higher highs and higher lows | Practitioner convention, from Dow theory. The repo's own swing labels and CHoCH (`pine_scripts_examples/indicators/market_structure.pine`, `GLOSSARY.md`) are this idea on one bar size. No academic test found: **unverified**. |
| Candle direction | the last closed higher-timeframe bar closed above its open | Practitioner convention. No primary source found: **unverified**. |
| Previous market session levels | price is above the previous market session's high (or mid) | Practitioner convention. `sr_zone_methods.md` covers these levels as channels, not as a bias. |
| VWAP | price is above VWAP anchored at the market session start | Practitioner convention. The TradingView [VWAP help](https://www.tradingview.com/support/solutions/43000502018-volume-weighted-average-price-vwap/) defines the indicator but not a bias rule. It needs volume, which forex lacks (`sr_zone_methods.md`). |
| Multi-screen | a long-term trend screen, then an intermediate one, then an entry | Elder's Triple Screen, practitioner convention (described in his book *Trading for a Living*; book and year not checked: **unverified**). |

Two cheap rules cover most of the table: **close versus a moving average** and **candle direction**. The
moving average and time-series momentum are the only definitions with academic evidence, and both are
trend-following. That evidence is on daily and monthly data, not on intraday bars like this repo's high
timeframes, so it says nothing direct about a 1h or 4h bias on an intraday entry.

Close versus an average and the past return are closely related: Levine and Pedersen show time-series momentum
and moving-average crossovers are equivalent in their most general forms, along with all other linear filters
([2016](https://doi.org/10.2139/ssrn.2603731), abstract only). Trying EMA, SMA, MACD and momentum is therefore
closer to trying one idea at several speeds than four ideas.

### How far above the high timeframe

- **Ratio.** Elder's Triple Screen is commonly described with a factor of about five between charts. I did not
  reach the book: practitioner convention, **unverified**. I found no academic source for a ratio.
- **The user's example** is 15m to 1h (4×) or 4h (16×).
- **A ladder instead of a ratio.** The steps 5m, 15m, 1h, 4h, 1d are familiar chart sizes. The near bias timeframe
  is the first at least 3× the high timeframe and the far one is the next:

| High timeframe | Near | Far |
|---|---|---|
| 1m | 5m | 15m |
| 2m, 5m | 15m | 1h |
| 10m, 15m | 1h | 4h |
| 30m, 1h | 4h | 1d |
| 1d | none | none |

The ladder is this note's proposal. It also removes the earlier objection that "the high timeframe" means
something different per strategy: whatever it means (ORB's opening-range length, `ema50`'s own bars), there is
a bias timeframe above it, except at 1d.

### Composite recipes

The recipe the user quoted from Reddit: from sixty-minute candles, EMA 9 > 21 > 50 is bullish and the inverse
bearish, plus RSI trend, MACD histogram direction, and price relative to daily open, high, low and
support/resistance. I searched for the post and did not find it. "Trend Agent" looks like the poster's own
tool, so its "key levels" cannot be reproduced. The rest can, once its ambiguities are fixed:

| Part | Computable rule (bullish; bearish is the mirror) | What it measures | Ambiguity |
|---|---|---|---|
| EMA stack | EMA 9 > EMA 21 > EMA 50; anything else is flat | Trend | None. It can be flat in a range, so check how many trades it labels at all |
| RSI trend | RSI 14 > 50, **or** RSI rising over 5 bars | Recent speed | Two different rules. TradingView's [RSI help](https://www.tradingview.com/support/solutions/43000502338-relative-strength-index-rsi/) also describes Wilder's 70/30 overbought and oversold use, which points the other way |
| MACD histogram | histogram rising, **or** histogram > 0 | Change in trend | "Direction" could be either. Histogram = MACD − signal, and MACD = fast MA − slow MA ([TradingView](https://www.tradingview.com/support/solutions/43000502344-moving-average-convergence-divergence-macd/)), so it derives from averages too |
| Daily levels | price above the market session open; above the previous market session's high or mid | Location | Today's high and low must be the developing ones. The final ones are lookahead |
| Support/resistance | price above the nearest channel | Location | Channels exist only for `choch_sr`, on its high timeframe |

- **The "5 candles" are a reading window, not the history.** EMA 50 and MACD need far more bars behind them.
- **The votes overlap.** EMA stack, RSI and MACD are all functions of one series' closes. Three agreeing votes
  are not three independent confirmations. Daily levels add different information.
- **Simple combinations to test:** each part alone, all agree, and the sign of the sum of votes. Weights
  fitted to the trades would add trials.
- **Combining has support, but far from here.** Neely, Rapach, Tu and Zhou
  ([2014](https://doi.org/10.1287/mnsc.2013.1838), abstract only) find technical indicators and macro
  variables complement each other for the US equity premium. That is not an intraday filter.

### Intraday evidence

- **Against.** Marshall, Cahan and Cahan
  ([2008](https://ideas.repec.org/a/eee/empfin/v15y2008i2p199-210.html), abstract only) test 7,846 popular
  rules on intraday US equity data (5-minute S&P 500 ETF bars for 2002-2003, per a search summary). None is profitable after data-snooping correction. They
  test stand-alone rules, not a filter on another entry.
- **For intraday momentum.** Baltussen, Da, Lammers and Martens
  ([2021](https://econpapers.repec.org/RePEc:eee:jfinec:v:142:y:2021:i:1:p:377-403), abstract only) find on
  over 60 futures, 1974-2020, that the return from the previous market close to the last 30 minutes predicts
  those last 30 minutes. This backs a "return since the previous close" vote, but only for that last half hour.
- **For levels.** Osler ([2000](https://www.newyorkfed.org/research/epr/00v06n2/0007osle.html), abstract only)
  finds that published support and resistance levels help predict intraday trend interruptions in exchange
  rates, with strength varying by currency and firm. Those are analysts' levels, not this repo's channels.

I found no source that tests a 1h or 4h bias on top of a 15m or 1m entry. The repo's own measurement would be
the evidence.

### Macro regimes and cross-asset bias

Keep two things apart, because they need different switches:

- **A bias** names a side, so it can block longs or shorts.
- **A regime** names a condition, so it can block both sides or tag trades for a split.

| Series | Use | What is known | Caveat here |
|---|---|---|---|
| VIX | Regime | Estimates 30-day expected volatility from S&P 500 options ([Cboe](https://cdn.cboe.com/resources/indices/Volatility_Index_Methodology_Cboe_Volatility_Index.pdf)). Short-term reversal returns in equities are highly predictable with VIX ([Nagel 2012](https://doi.org/10.1093/rfs/hhs066), abstract only). Momentum crashes come in panic states: after declines, with high volatility ([Daniel & Moskowitz 2016](https://doi.org/10.1016/j.jfineco.2015.12.002), abstract only) | Direct for MES and MNQ, indirect for MGC, forex and BTCUSD. My inference from the two papers: test whether trend filters weaken and fades strengthen at high VIX. Neither studies intraday entries |
| DXY | Cross-asset bias | Geometric average of six currencies, 57.6% euro and 11.9% sterling ([ICE methodology](https://www.nyse.com/publicdocs/nyse/indices/ICE_FX_Indexes_Methodology.pdf), [brochure](https://www.ice.com/publicdocs/ICE_USDX_Brochure.pdf)) | On EURUSD it mostly repeats the pair inverted, so it duplicates the price bias. Less so on GBPUSD. It adds most where the asset is not a component: MGC, BTCUSD, MES, MNQ |
| Real yields, 10-year TIPS | Regime or bias for MGC | Popular gold driver; I found no abstract that tests it. Capie, Mills & Wood ([2005](https://doi.org/10.1016/j.intfin.2004.07.002), citation only) is on gold as a hedge against the dollar | Daily, published after the fact |
| Yield curve, credit spreads, stock/bond correlation | Regime | Practitioner convention at intraday horizons: **unverified**. Mulliner, Harvey, Xia, Fang & Van Hemert ([2026](https://scholars.duke.edu/publication/1704567), search summary) score how similar today is to past dates on seven variables to predict returns. I did not see their variable list | Slow: few distinct regimes between 2019 and 2026 |
| Economic releases, FOMC | Regime | Scheduled, so known ahead | Needs a calendar file. Not researched here |

- **Volatility scaling is contested.** Cederburg, O'Doherty, Wang and Yan
  ([2020](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117), abstract only) find across
  103 equity strategies that volatility-managed versions do not systematically beat the originals, and
  reasonable out-of-sample versions generally do worse. A VIX rule that helps in sample deserves suspicion.
- **Few regimes means little evidence.** Local data starts in May 2019. A state that lasts months gives a
  handful of independent episodes however many trades fall inside them.
- **A cheap substitute.** Realised volatility of the asset's own closed market sessions is a regime tag that
  needs no new data, works for all six assets and has no publication lag. Test it before VIX.

### Where the macro data would come from

No macro data was added to the repo. I read the first and last rows of the public files to check that they
exist. `data/futures/Databento/metadata.json` lists only MGC, MNQ and MES.

| Series | Source | Checked | When a backtest may use it |
|---|---|---|---|
| VIX daily OHLC | [Cboe CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) | 1990-01-02 to 2026-11-27 | After that day's close, conservatively from the asset's next market session |
| VIX close | FRED `VIXCLS` | 1990-01-02 to 2026-11-26 | Same, plus its publication lag |
| 10-year real yield | FRED `DFII10` | 2003-01-02 to 2026-11-25 | After publication; the exact time was not checked |
| Broad dollar | FRED `DTWEXBGS` | last row 2026-11-20 | Not DXY. The [H.10 release](https://www.federalreserve.gov/releases/h10/) publishes the previous business week on Mondays at 4:15pm, so joining by observation date is up to a week of lookahead |
| DXY daily | Yahoo `DX-Y.NYB` | Yahoo's metadata gives a first trade date in 1971; values not checked | After that day's close. Unofficial source; ICE owns the index |
| Intraday VIX or DXY | yfinance | no | The [yfinance wiki](https://github.com/ranaroussi/yfinance/wiki/Ticker) says 1h bars reach back at most 730 days and other intraday bars 60, per a search summary. If so, too short for 2019-2026 |

- **VIX hours.** Cboe's methodology PDF lists dissemination at 09:31-16:15 ET and 03:15-09:25 ET. Outside those,
  the last value is stale.
- **Revisions.** Use archived vintages ([ALFRED](https://alfred.stlouisfed.org/help)) for a series that gets
  revised. The Fed corrected some dollar-index history after its January 2025 release (search summary).

## 2. How to judge whether a filter helps

### A/B on the same data

The standard design is two backtests that differ only in the filter, on the same data, costs and exits.
Compare them side by side:

- **Trade count.** A filter always removes trades, so a better ratio from fewer trades must clear a noisier
  bar.
- **Expectancy R and Win Rate.** These say whether the average trade improved.
- **Profit factor.** Gross profit over gross loss. The repo does not report it today, so it would be a new
  metric.
- **Max DD, Daily Sharpe and Return / DD.** These say whether the path improved, not only the mean.
- **The removed trades.** The filter helps only if the trades it drops have negative expectancy. If they are
  break-even, the filter just shrinks the sample.

That last check needs care in an engine with one open trade at a time. Dropping a signal frees the engine,
so a later signal that was discarded may now fill. The on variant's trades are therefore not the off
variant's trades minus the removed ones. Two practical answers:

- **Tag, don't drop.** Run with the filter off, but record on each trade whether it agreed with the bias.
  Then split those trades into with-bias and against-bias. This isolates the signal's quality.
- **The real filtered variant.** Run with the filter on. This gives the path-dependent result, the one that
  would actually be traded.

### Is the difference real?

- **Bootstrap.** Resample per-trade R with replacement and read a confidence interval for the difference in
  mean R between with-bias and against-bias trades
  ([Efron 1979](https://doi.org/10.1214/aos/1176344552), citation only). Trades that cluster in time break
  the i.i.d. assumption. A block bootstrap keeps that dependence by resampling contiguous blocks, for example
  by market session; the stationary bootstrap is one form
  ([Politis & Romano 1994](https://doi.org/10.1080/01621459.1994.10476870), citation only).
- **Random-filter permutation.** Draw many random subsets of the baseline trades of the same size as the
  with-bias set, and take the share whose mean R is at least the with-bias mean as a p-value. This asks
  whether the bias does better than dropping the same number of trades at random. Practitioner convention:
  I found no paper that owns this exact form.
- **Three traps the plain random subset misses:**
  - **Drift.** In a market that rose over the sample, longs tend to win more, so a bias that is mostly long
    looks good. Compare with-bias and against-bias longs, then shorts, and only then pool. Permute within each
    side.
  - **Clustering.** A 4h bias can last days and a VIX regime months. Shuffling single trades treats them as
    independent and tends to make p-values too small. Shift the whole bias series in time by a random number of
    market sessions, re-tag the trades and recompute. That keeps the bias's own persistence.
  - **The search.** For several methods, recompute every method on each shift and keep the best gap. Comparing
    the real best gap with those maxima covers the whole search and allows for correlated methods. It follows
    the Reality Check's idea but is a permutation, not White's bootstrap: this note's design, not a cited test.
- **Out of sample.** Choose filter on or off in sample, then check the choice out of sample. Walk-forward
  repeats this over rolling cutoffs.
- **Minimum sample.**
  - **The papers' answer:** Bailey and López de Prado relate the sample length needed to trust a Sharpe to
    the number of trials and the returns' shape. Their terms are minimum track record length and minimum
    backtest length (keywords of the [DSR paper](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
    and the [PBO paper](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)).
  - **What I did not find:** a primary source for a fixed minimum trade count such as "30 trades". Treat any
    such number as practitioner convention.
  - **The cheap guard:** report the trade count and the standard error of mean R, `sd / sqrt(n)`, next to
    Expectancy R.

### Many toggles are many trials

Trying one filter, then another, and keeping the best is a specification search. The p-value of the winner
must account for every variant tried:

- **White's Reality Check** bootstraps the best of N rules against a benchmark, so the test reflects the
  whole search. Its null is that the best model of a specification search is no better than the benchmark
  ([White 2000](https://doi.org/10.1111/1468-0262.00152), Econometrica 68(5), 1097-1126, abstract read from
  the [PDF](https://users.ssc.wisc.edu/~bhansen/718/White2000.pdf)).
- **Hansen's SPA test** refines the Reality Check. Adding many bad rules to the search weakens it less,
  and it rejects more often when a rule really is better
  ([Hansen 2005](https://doi.org/10.1198/073500105000000063), JBES 23(4), 365-380; title and journal from
  Crossref, content from a search summary of the abstract, so **unverified** beyond that).
- **Deflated Sharpe Ratio.** The DSR is a Probabilistic Sharpe Ratio whose threshold rises with the number of
  independent trials. Its inputs are:
  - the number of independent trials and the variance of their Sharpe ratios;
  - the sample length;
  - the skewness and kurtosis of the returns.

  Source: Bailey & López de Prado 2014, *Journal of Portfolio Management*, from the
  [PDF](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf). The paper also stresses that N must
  count independent trials, not every run.
- **Probability of Backtest Overfitting (PBO).** PBO is the probability that the configuration that is best
  in sample ranks below the median out of sample. CSCV cuts the time-ordered performance matrix into S
  blocks and uses every combination of S/2 blocks as in-sample, with the rest as out-of-sample. Source: Bailey, Borwein, López de Prado
  & Zhu, revised February 2015, from the [PDF](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).
  The journal and year of final publication are not in the PDF I read: **unverified**.
- **Harvey & Liu** turn a Sharpe into a t-ratio and adjust its p-value for the number of tests with
  Bonferroni, Holm or BHY. The result is a "haircut" Sharpe. They call the common flat 50% discount
  "only a rule of thumb" and derive the haircut instead ("Backtesting", *Journal of Portfolio Management*, Fall 2015,
  [PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF)).

For a single fixed on/off flag the correction is small: two settings. It is not small here, because the rule
is unknown: five methods at two bias timeframes are already ten trials, before any combination, length or macro series.

## 3. Higher-timeframe pitfalls

### Lookahead and repainting

- **TradingView.** The TradingView pages below were read through a fetch tool, so they are paraphrased.
  - **When values change:** `request.security` with `lookahead_off`, the default, gives a historical
    higher-timeframe value at the end of each higher-timeframe period. With `lookahead_on` it gives the
    value at the start of the period, so it can show values that were not yet known
    ([other timeframes and data](https://www.tradingview.com/pine-script-docs/concepts/other-timeframes-and-data/)).
  - **Realtime bars:** both settings show the unconfirmed developing value, and that value can change after
    a restart, which is repainting
    ([repainting](https://www.tradingview.com/pine-script-docs/concepts/repainting/)).
  - **The recommended pattern:** request `expression[1]` with `lookahead_on`, which always uses the last
    confirmed higher-timeframe value. The repainting page says `lookahead_on` without the offset leaks future
    data on historical bars, and that such publications are moderated.
  - **In the repo's reference:** `choch_sr_mtf_strategy.pine:113,264` uses exactly this pattern.
- **backtrader.**
  - **Resampling:** `Resampler.__call__` pushes the stored bar onto the stack only when it is over: on a
    boundary, or after `_checkbarover`. It then restarts the bar
    (`backtrader/resamplerfilter.py:525-553` at commit
    [`b853d7c`](https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/resamplerfilter.py)).
    With the default `rightedge=True`, the bar is stamped with its ending boundary
    ([resampling docs](https://www.backtrader.com/docu/data-resampling/data-resampling/)).
  - **Replay:** `replaydata` delivers the developing bar on every update instead, while `len()` stays the
    same until a new bar starts ([replay docs](https://www.backtrader.com/docu/data-replay/data-replay/)).
    Replay is the backtest form of an unclosed bar.
- **QuantConnect LEAN.**
  - **Timestamps:** bars carry `Time` and `EndTime = Time + period`, and are delivered at their end time, so
    that an algorithm does not see a bar before it was available
    ([periods](https://www.quantconnect.com/docs/v2/writing-algorithms/key-concepts/time-modeling/periods)).
  - **Consolidators:** a time-based consolidator fires when data arrives at or past the working bar's start
    plus the period, or on a scan at that time
    (`Common/Data/Consolidators/PeriodCountConsolidatorBase.cs:204-206,262-268` at commit
    [`32a302a`](https://github.com/QuantConnect/Lean/blob/32a302a9a0fde64c0435798c0c4cb2c2309873ed/Common/Data/Consolidators/PeriodCountConsolidatorBase.cs)).
- **vectorbt.**
  - **Open-source vectorbt:** it documents `resample_apply`, but I found no alignment guidance there
    ([generic accessors](https://vectorbt.dev/api/generic/accessors/)).
  - **vectorbt PRO:** it realigns by when a value became known. `realign_closing` is for values built from
    close, high, low or volume, and `realign_opening` for values built from the open. The vendor pages warn
    that a plain `reindex(..., method="ffill")` exposes a daily close about a day early
    ([multi-timeframe analysis](https://vectorbt.pro/features/data/multi-timeframe-analysis/), vendor
    feature page, not reference docs).
- **Zipline** was not checked for this note.

The common rule: **a low-timeframe bar may use a higher-timeframe value only from bars that closed at or
before the low-timeframe bar's start.** Bars stamped at their start, as pandas `resample` does by default,
must be shifted one bar before they are joined.

### Other biases, briefly

- **Survivorship bias.** Only instruments that survived are in the data
  ([Brown, Goetzmann, Ibbotson & Ross 1992](https://doi.org/10.1093/rfs/5.4.553), citation only). It matters
  little here: the assets are a fixed list of futures, forex and crypto. Unadjusted futures still show a
  jump at each roll, and a moving average sees it (README "Execution Model").
- **Selection bias and overfitting.** Reporting the best of many variants is covered by section 2.

## 4. How platforms expose a filter toggle

- **Pine.** `input.bool` makes a checkbox in the script's Settings/Inputs tab. Changing any input
  re-executes the script over all available data
  ([inputs](https://www.tradingview.com/pine-script-docs/concepts/inputs/)). A Pine bias filter is
  usually written as `if bias_on and not up: skip long`. That is practitioner usage, with no docs page that
  owns it.
- **TradingView Strategy Tester.** It reports one set of inputs at a time, so an A/B means toggling the
  checkbox and reading the report twice. I found no built-in paired comparison: **unverified**.
- **backtrader.**
  - **Declaring:** a strategy declares `params = dict(...)` and reads them as `self.p.name`.
    `addstrategy(..., name=value)` overrides a default ([concepts](https://www.backtrader.com/docu/concepts/)).
  - **Sweeping:** `optstrategy` takes iterables and runs the `itertools.product` of all of them
    (`backtrader/cerebro.py:859-905` at
    [`b853d7c`](https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/cerebro.py)),
    so `use_bias=(False, True)` gives a paired sweep.
- **QuantConnect LEAN.** `get_parameter("name", default)` reads a project parameter. Values are typed by
  the default (`str`, `int`, `double`), and the optimizer steps through ranges
  ([parameters](https://www.quantconnect.com/docs/v2/writing-algorithms/optimization/parameters)). A bool
  has to go through an int or a string (from the types listed; not checked in source).
- **This repo.** An engine setting that makes variants, such as `--stop_distance`, is the closest mechanism: it
  is swept, part of the variant, and independent of any strategy.

## 5. Implications for this repo

### The engine owns it

- **Precedent.** [ADR 0006](../adr/0006-engine-owned-stop-distance-limits.md) gives the same reasons: a
  strategy-owned filter reaches no other strategy and never shows in `Discarded`. freqtrade has a comparable
  gate right before an order: `confirm_trade_entry` can refuse it and receives `side`
  (`freqtrade/strategy/interface.py:359` at
  [`e7408a6`](https://github.com/freqtrade/freqtrade/blob/e7408a6d17cd8ef4d96165540d14f7fe90d07bca/freqtrade/strategy/interface.py)),
  though there the strategy implements it.
- **What stays with the strategy.** Entries, stops and its own indicators. It never sees the bias. As in ADR
  0006, it cannot fall back to another setup when its signal is refused.
- **Where it runs.** `run_variants` (`tester_framework/runner.py`) loads the low-timeframe data, generates and
  session-filters signals once, then loops over the RR, exit mode and stop distance variants. The bias is
  computed after the session filter and stamped on the signals. No strategy changes.
- **How trades get it.** `_prepare_trade` copies extra signal columns onto the trade
  (`tester_framework/backtest.py:216-218`).
- **How the filter acts.** A bias setting is a fourth element of the variant tuple, so on and off share one
  signal pass. Filtered signals are discarded in the `run_backtest` loop and counted in `Discarded`, unlike
  `--operation`, which drops them uncounted (`backtest.py:484-487`). `Discarded` is one count with no reasons
  today, so a separate bias count is worth adding.

### Settings to start with

- **`--bias none|<method>`**, a comma list swept like RR. `none` is the default, and `--bias none,ema_stack`
  is the on/off comparison.
- **`--bias_distance near|far`**, resolved per variant from the ladder. A fixed `--bias_timeframe` can wait. A 1d
  high timeframe has no bias timeframe and should be rejected.
- **Methods are named and swappable**, in one engine module: closed bars in, `+1`, `-1` or `0` per bar out.
  Start with `close_ema50`, `ema_stack`, `macd_hist`, `rsi50`, `session_levels`, and `vote`, the sign of their
  sum. Thresholds stay fixed: each tuned length is another trial.
- **Flat** (`0`, or not warmed up) blocks nothing by default, so that missing history is not mistaken for
  filter quality. Report flat trades as a third group.
- **Regimes are a separate axis**, for example `--regime`. Start as a tag only, not a filter.

### Timeframes, warm-up and rolls

- **4h does not exist here.** `TIMEFRAMES` goes from 1h to 1d, and `load_assets` requires a `bars_per_year` for
  every entry. Bias bars need neither: the engine can resample the low-timeframe frame it already holds.
- **4h boundaries.** pandas `resample("4h")` anchors to midnight UTC (checked: a frame starting 23:00 UTC gives
  bars at 20:00, 00:00, 04:00). Session-aligned 4h bars would start at `session_start` in the asset's timezone:
  18:00 New York for MNQ, 17:00 for forex. Build them like `resample_data`'s 1D branch, which shifts by
  `session_start`, and not with a UTC rule. Whether this matches TradingView's 4h bars is **unverified**.
- **Market session levels.** `session_labels` and `market_session_starts` (`tester_framework/data.py`) already
  give the market session boundaries the daily levels need. Strategies do not receive them; the engine has them.
- **Warm-up.** `filter_local_period` cuts intraday history before any bias. An EMA 50 keeps about 13.5% of its
  seed after 50 bars and 0.25% after 150. 150 4h bars are 600 hours, roughly 26 market sessions of 23 hours.
  Load this ahead of the period with the mechanism in `backtest_warmup.md`; otherwise the first weeks are flat
  or seeded.
- **Rolls.** ADR 0002 leaves the series unadjusted, so an average sees the jump. Restarting at each roll, as
  `contract_segments` does for `choch_sr`, costs that same warm-up after every roll on 4h. Options: accept the
  jump; restart; or shift earlier bars by the gap inside the bias series only, which uses a gap already known by
  then. The loaded frame keeps only the chosen contract, so the gap would be estimated from the bars on either
  side of the roll and would include real movement. Start by accepting the jump, and report how many trades
  fall shortly after a roll.

### Avoiding lookahead

- **The rule.** For a signal with bar start `t`, use the last bias bar that **closed at or before `t`**. A close
  entry could use slightly fresher data, but one rule for next-open, close and stop entries is easier to trust.
- **Why a shift is needed.** `resample_data` uses pandas' default left labels for intraday rules, so a row is
  stamped with its start. Index each bias value by its bar's close time and look it up with an as-of search.
  freqtrade does the equivalent: it moves the informative row forward by its own period less one base candle
  before merging (`freqtrade/strategy/strategy_helper.py:34-47`, same commit).
- **Pattern already here.** `build_channels` writes results on row `bar + 1`
  (`strategy/utils/sr_channels.py:66-69`), matching Pine's `[1]` with `lookahead_on`.
- **Macro.** Store the publication time with each value and use the same as-of search. Never join on the
  observation date.
- **The test.** Cut the data at a random bar inside a bias bar. Every earlier bias value must not change.

### What to report and test

- **One baseline run, all components.** Emit one column per component and bias timeframe (for example
  `bias_ema_stack_near`) whether or not a filter is on.
- **Split.** For each, with, against and flat: Trades, Win Rate, Expectancy R (net with `--with_costs`) and the
  standard error, per side and pooled. `trade_stats(trades, label)` in `tester_framework/analytics.py:50`
  already computes a group. It belongs in `analyze_trades`, not in a strategy's `calculate_metrics`.
- **In-sample only.** In split mode the with/against split and the permutation must read in-sample trades only.
  Today `_run_variant` passes every trade to `analyze_trades`; only the trade counts use `entered_in_sample`
  (`tester_framework/runner.py`). Otherwise choosing a method from the tags uses the out-of-sample period.
- **Coverage.** Show the share of trades against the bias. A filter that removes 3% cannot change much.
- **Consistency.** Show the gap per asset and per year. A rule that only helps one asset in one year is weak
  evidence.
- **Significance.** The within-side, time-shifted, best-of-N permutation from section 2 with a fixed seed. It
  needs only the trades and bias series, no resimulation. It is not the matched random-trade baseline that ADR
  0003 deferred: it compares a variant's own trades with each other.
- **Then the real run.** Choose one method and bias timeframe on in-sample trades only, run `--bias none,<method>` with
  the split flags, and read the out-of-sample columns once.
- **`Tried` undercounts here.** It counts variants in the run, so methods compared through tags never reach it.
  Record the number of methods and bias timeframes looked at with the result. This replaces the earlier advice in this
  note to skip correction because there was one flag.
- **DSR** stays optional. The trials are correlated, so its independent-trial count is hard to state; the
  best-of-N permutation avoids that.
- **Smoke tests.** Default `none` must leave today's results unchanged.

### Docs to change when built

- A new ADR for the engine-owned bias, and the AGENTS.md line giving strategies the indicators.
- `GLOSSARY.md`: **Bias** (a side from a timeframe above the high timeframe), **Bias timeframe**, **Regime**, plus
  **Variant** and **Discarded signal**. "Bias" also appears in "lookahead bias", so name the latter in full.
- README "Differences From Pine": no reference script has a bias.

## Open questions

- **Near or far, or both?** Testing both doubles the trials; requiring both to agree is a third rule.
- **Which first methods?** The list above is a proposal.
- **Does a flat bias allow or block?** Proposed: allow.
- **Is macro worth a second data input?** Proposed: own-volatility tag first, then daily VIX.
- **Does a trend bias suit `choch_sr` at all?** It buys support and sells resistance, so a trend bias may remove
  good trades. The with/against split answers this, and the answer may differ from ORB's.

## Sources

- TradingView Pine docs: other timeframes and data https://www.tradingview.com/pine-script-docs/concepts/other-timeframes-and-data/ ; repainting https://www.tradingview.com/pine-script-docs/concepts/repainting/ ; inputs https://www.tradingview.com/pine-script-docs/concepts/inputs/ ; VWAP help https://www.tradingview.com/support/solutions/43000502018-volume-weighted-average-price-vwap/
- Backtrader `b853d7c`: https://github.com/mementum/backtrader/tree/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader (`resamplerfilter.py`, `cerebro.py`); docs https://www.backtrader.com/docu/data-resampling/data-resampling/ , https://www.backtrader.com/docu/data-replay/data-replay/ , https://www.backtrader.com/docu/concepts/
- LEAN `32a302a`: https://github.com/QuantConnect/Lean/tree/32a302a9a0fde64c0435798c0c4cb2c2309873ed (`Common/Data/Consolidators/PeriodCountConsolidatorBase.cs`); docs https://www.quantconnect.com/docs/v2/writing-algorithms/key-concepts/time-modeling/periods , https://www.quantconnect.com/docs/v2/writing-algorithms/optimization/parameters
- vectorbt: https://vectorbt.dev/api/generic/accessors/ ; vectorbt PRO feature page https://vectorbt.pro/features/data/multi-timeframe-analysis/
- White, H. (2000). A reality check for data snooping. *Econometrica* 68(5), 1097-1126. https://doi.org/10.1111/1468-0262.00152
- Hansen, P. R. (2005). A test for superior predictive ability. *JBES* 23(4), 365-380. https://doi.org/10.1198/073500105000000063
- Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio. *J. Portfolio Management*. https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
- Bailey, D. H., Borwein, J. M., López de Prado, M. & Zhu, Q. J. The probability of backtest overfitting (revised Feb 2015). https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf
- Harvey, C. R. & Liu, Y. (2015). Backtesting. *J. Portfolio Management*, Fall 2015. https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF
- Brock, W., Lakonishok, J. & LeBaron, B. (1992). *J. Finance* 47(5). https://doi.org/10.1111/j.1540-6261.1992.tb04681.x
- Sullivan, R., Timmermann, A. & White, H. (1999). *J. Finance* 54(5). https://doi.org/10.1111/0022-1082.00163
- Moskowitz, T., Ooi, Y. H. & Pedersen, L. H. (2012). Time series momentum. *JFE* 104(2), 228-250. https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250
- White (2000) PDF: https://users.ssc.wisc.edu/~bhansen/718/White2000.pdf
- Citation only: Efron (1979) https://doi.org/10.1214/aos/1176344552 ; Politis & Romano (1994) https://doi.org/10.1080/01621459.1994.10476870 ; Brown, Goetzmann, Ibbotson & Ross (1992) https://doi.org/10.1093/rfs/5.4.553
- freqtrade `e7408a6`: https://github.com/freqtrade/freqtrade/tree/e7408a6d17cd8ef4d96165540d14f7fe90d07bca (`freqtrade/strategy/strategy_helper.py`, `freqtrade/strategy/interface.py`)
- Cboe VIX methodology https://cdn.cboe.com/resources/indices/Volatility_Index_Methodology_Cboe_Volatility_Index.pdf ; history https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv
- ICE FX Indexes methodology https://www.nyse.com/publicdocs/nyse/indices/ICE_FX_Indexes_Methodology.pdf ; USDX brochure https://www.ice.com/publicdocs/ICE_USDX_Brochure.pdf
- Federal Reserve H.10 https://www.federalreserve.gov/releases/h10/ ; FRED https://fred.stlouisfed.org/ (`VIXCLS`, `DFII10`, `DTWEXBGS`) ; ALFRED https://alfred.stlouisfed.org/help
- TradingView help: RSI https://www.tradingview.com/support/solutions/43000502338-relative-strength-index-rsi/ ; MACD https://www.tradingview.com/support/solutions/43000502344-moving-average-convergence-divergence-macd/
- Abstract only: Levine & Pedersen (2016) https://doi.org/10.2139/ssrn.2603731 ; Nagel (2012) https://doi.org/10.1093/rfs/hhs066 ; Daniel & Moskowitz (2016) https://doi.org/10.1016/j.jfineco.2015.12.002
- Abstract only: Marshall, Cahan & Cahan (2008) https://ideas.repec.org/a/eee/empfin/v15y2008i2p199-210.html ; Baltussen et al. (2021) https://www3.nd.edu/~zda/intramom.pdf ; Osler (2000) https://www.newyorkfed.org/research/epr/00v06n2/0007osle.html ; Neely et al. (2014) https://doi.org/10.1287/mnsc.2013.1838, read in its [2010 working paper](https://files.stlouisfed.org/files/htdocs/wp/2010/2010-008.pdf) ; Cederburg et al. (2020) https://www.lehigh.edu/~xuy219/research/COWY.pdf
- Search summary only: Mulliner et al. (2026) https://scholars.duke.edu/publication/1704567 ; yfinance wiki https://github.com/ranaroussi/yfinance/wiki/Ticker
- Citation only: Capie, Mills & Wood (2005) https://doi.org/10.1016/j.intfin.2004.07.002
- Repo: `docs/adr/0002-roll-exit-not-back-adjustment.md`, `docs/adr/0006-engine-owned-stop-distance-limits.md`, `tester_framework/runner.py`, `tester_framework/settings.py`, `tester_framework/data.py`, `tester_framework/backtest.py`, `tester_framework/analytics.py`, `tester_framework/split.py`, `strategy/choch_sr.py`, `strategy/utils/sr_channels.py`, `strategy/ema50.py`, `pine_scripts_examples/choch_sr_mtf_strategy.pine`, `docs/adr/0003-deferred-research-controls.md`, `docs/research/backtest_warmup.md`, README "Execution Model", "Strategy API", "Strategy parameters", "Differences From Pine"
