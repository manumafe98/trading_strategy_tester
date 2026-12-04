# Leverage

Question: should the engine support leverage, and if so how? It matters because the engine sizes every trade from R
and applies no cap on the size it buys. A tight stop can therefore give a trade a notional many times equity. Five of
the repo's six Pine references (the four ORB scripts and `choch_sr`) limit that size through TradingView's margin settings, and the README lists this as a
difference from Pine.

Sources and labels:

- **Repo claims** are read at `be57b1e`, with file and line.
- **Engine claims** come from source at a pinned commit: backtrader `b853d7c`, backtesting.py `ca2e261`, vectorbt
  `16eae93`, NautilusTrader `1687ad0`, zipline-reloaded `bdf356f`.
- **TradingView claims** come from the Pine v6 reference manual, the Pine User Manual "Strategies" page and two Help
  Center articles. All four were rendered in a browser on 2026-12-03 and their text was read raw.
- **"Read through a summary"** marks a page fetched by a summarising tool whose wording I did not re-check in the raw
  text. That covers the Binance, OANDA, TradingView blog, Pine FAQ and vectorbt PRO pages.
- **"Own calculation"** marks numbers I computed, and **"own reasoning"** marks conclusions no source states.

No backtest was run and no TradingView chart was driven for this note, so it makes no claim about any strategy's
results. Prices in the worked examples are assumed round numbers, not read from `data/`.

This note describes the engine before sizing modes. The decisions it led to (sizing modes, an optional per-asset
margin that shrinks an over-margin trade at entry, no margin calls, leverage 1 by default) are in
[ADR 0010](../adr/0010-margin-shrinks-at-entry-and-leverage-1-is-the-default.md) and the README's sizing section.

Terms: "R", "trade", "discarded signal", "variant", "financing" and "Gross / Net" are used as `GLOSSARY.md` defines
them. "Leverage", "margin", "notional" and "risk sizing" are not glossary terms. In this note:

- **notional** is `qty × price × point_value`;
- **leverage** is notional / net equity at the fill;
- **risk sizing** is the engine's `--risk` rule.

## Summary

- **The engine has no notion of margin or leverage today.** Size is
  `floor_to_step(net_equity × risk% / (R × point_value))` (`tester_framework/backtest.py:187`). Nothing caps the
  notional, and the README says so: "apply no margin cap" (`README.md:560`).
- **Leverage under risk sizing is set by the stop, not by a setting.** Leverage = `risk% / (R / price)` (own
  calculation from line 187). For example:
  - 1% risk and an R of 0.1% of price give 10×.
  - MNQ's 4-tick minimum R at an illustrative price of 20,000 gives 200×.
  - The engine's own test trades 50× (`tests/test_pine_differences.py:82-93`).
- **A cap on leverage does not change a fixed or trailing trade's R.** R is `(exit − entry) / initial_risk` and net R
  divides net PnL by `initial_risk × qty × point_value` (`backtest.py:312,375-376`), so neither depends on size. A
  cap changes how much money a capped trade risks, and so Return, Max DD and Sharpe. Three effects reach R-based
  results anyway:
  - in `partial` mode a smaller size changes the split, and the trade's R is weighted by stage quantity (`:341`);
  - a size below `min_qty` discards the trade;
  - the changed equity can change which later signals floor below `min_qty`, so Avg R and win rate can move too.
- **TradingView uses one margin percentage for both entry and upkeep, with no separate maintenance level.**
  - An order the strategy can't afford is not entered, and "nothing less" is bought. The Help Center says this about
    capital. That TradingView likewise drops, rather than shrinks, an order over its *margin* limit is my reading and
    is unverified.
  - A margin call fires when `CurrentEquity <= MarginRequired` and liquidates **four times** the units needed to cover
    the shortfall.
  - The default margin is 100 in v6 and was 0 in v5. At 0 there is no limit on size.
- **Other engines split two ways.** backtrader, backtesting.py and NautilusTrader reject or cancel an order they can't
  margin. Of those, only backtesting.py (equity ≤ 0 stops the run) and NautilusTrader (opt-in maintenance-margin
  liquidation) force anything closed. Open-source vectorbt has no `leverage` parameter, which is a vectorbt PRO
  feature. zipline reports infinite buying power and zero margin.
- **Financing is already modelled on notional** (funding for `BTCUSDT`, swap for FX; `README.md:41-45`). A leverage
  setting adds nothing there.
- **Recommendation: option A only.** Add an optional, engine-owned cap on notional, `equity × L`, set per asset like
  `--risk` and `--stop_distance`, off by default. Leave margin-call liquidation (option B) out until a strategy needs
  it. Section 6 lists the open questions, the main one being whether a capped signal is clamped (Pine ORB) or
  discarded (TradingView's own rule).

## 1. Concepts

**Margin and leverage.** TradingView defines margin as "the minimum percentage of a market position that a trader must
hold in their account as collateral to open and maintain that position", with "leverage is the inverse of margin":
4:1 equals 25%, giving "four times the purchasing power"
([Pine User Manual, Strategies, Margin and leverage](https://www.tradingview.com/pine-script-docs/concepts/strategies/)).
"Purchasing power" is the nearest primary-source term I found for "buying power". I found no first-party definition
of "buying power" itself; zipline's account field of that name is in section 3.

**Leverage is not sizing.** Leverage bounds how large a trade *may* be. Sizing decides how large it *is*. vectorbt PRO
says leverage "does not change the size of an order by itself", and "the size type decides how much of the borrowing
capacity an order asks for"
([vectorbt PRO, Fees, slippage and leverage](https://vectorbt.pro/features/backtesting/fees-slippage-and-leverage/),
read through a summary). The Pine FAQ makes the same point from the other side. Under fixed-risk sizing, "smaller stop
distances require larger position sizes", and margin 100% prevents "entering trades with increased leverage"
([Pine FAQ, Strategies](https://www.tradingview.com/pine-script-docs/faq/strategies/), read through a summary).

**Initial and maintenance margin, futures.**

- CME: futures margin "is not a down payment and you do not own the underlying commodity". It is "typically 3-12%" of
  notional.
- Initial margin "is the amount of funds required by CME Clearing to initiate a futures position", and "your broker
  may be required to collect additional funds".
- Maintenance margin "is the minimum amount that must be maintained at any given time in your account".
- Below it you may get a margin call to bring the account "back up to the initial margin level". Otherwise you "may be
  able to reduce your position", or "your position may be liquidated automatically"
  ([CME, Margin: Know What's Needed](https://www.cmegroup.com/education/courses/introduction-to-futures/margin-know-what-is-needed),
  read raw).

**Crypto perpetuals (Binance USDⓈ-M).**

- "Maintenance Margin = Notional Position Value × Maintenance Margin Rate − Maintenance Amount". Maximum leverage
  falls as notional grows
  ([Binance, Leverage and Margin of USDⓈ-M Futures](https://www.binance.com/en/support/faq/leverage-and-margin-of-usd%E2%93%A2-m-futures-360033162192),
  read through a summary).
- Liquidation triggers when collateral (initial collateral plus realised and unrealised PnL) falls below maintenance
  margin, and it is priced on **mark price**, not last price.
- Binance first tries to reduce the position with IOC orders, stops liquidating once enough margin remains, and
  charges a clearance fee
  ([Binance, Liquidation Protocols](https://www.binance.com/en/support/faq/binance-futures-liquidation-protocols-360033525271),
  read through a summary).

**FX/CFD (OANDA).** At 30:1 "you would be asked to deposit margin of 3.3% of the full value of the trade". The
closeout level is "50% of the margin needed to open the position". On v20 accounts closeout closes "all of your open
positions", while on OANDA One accounts the position with the largest unrealised loss closes first
([OANDA, margin rules](https://help.oanda.com/uk/en/faqs/margin-terminology.htm), read through a summary).

**Financing.**

- Binance funding is "Nominal Value of Positions × Funding Rate", every 8 hours by default, paid between longs and
  shorts. The formula has no leverage term
  ([Binance, Funding Rates](https://www.binance.com/en/support/faq/introduction-to-binance-futures-funding-rates-360033525031),
  read through a summary).
- OANDA financing is `position value × rate / 365` (as recorded in `docs/research/cost_models.md:48`).
- Both are charged on notional, so for a given size leverage doesn't change them.
- Futures carry no separate financing; it sits in the price.
- Securities bought on margin pay interest on the borrowed part. Not verified here, and none of the repo's assets is a
  stock.

## 2. TradingView

### Parameters (Pine v6 reference, read raw)

From [`strategy()`](https://www.tradingview.com/pine-script-reference/v6/#fun_strategy):

- `margin_long` is "the percentage of the purchase price of a security that must be covered by cash or collateral for
  long positions". "If the value is 0, the strategy does not enforce any limits on position size. The default is 100,
  in which case the strategy only uses its own funds and the long positions cannot be margin called."
- `margin_short` has the same wording, plus: "even with no margin used, short positions can be margin called if the
  loss exceeds available funds."
- `default_qty_type` is `strategy.fixed` (contracts), `strategy.cash` (currency) or `strategy.percent_of_equity`
  ("a percentage of available equity"). The default is `strategy.percent_of_equity`, and `default_qty_value` defaults
  to 100.
- These defaults apply only when `strategy.entry()` or `strategy.order()` has no `qty`
  ([`strategy.percent_of_equity`](https://www.tradingview.com/pine-script-reference/v6/#const_strategy.percent_of_equity)).
- `initial_capital` defaults to 100000.
- [`strategy.margin_liquidation_price`](https://www.tradingview.com/pine-script-reference/v6/#var_strategy.margin_liquidation_price)
  is the price where a simulated margin call "will occur", and is `na` without a margin argument.

**Defaults over time.**

- v6: "The default margin percentage for strategies is now 100"; in v5 "the default value of the `margin_long` and
  `margin_short` parameters is 0"
  ([Pine v6 migration guide](https://www.tradingview.com/pine-script-docs/migration-guides/to-pine-version-6/), read
  through a summary).
- When margin was introduced in May 2021, new strategies defaulted to 100% and older scripts to 0
  ([TradingView blog, Strategy leverage](https://www.tradingview.com/blog/en/strategy-leverage-24638/), read through a
  summary).

### Entry check

- "It will not enter a trade if it does not have sufficient capital to cover the cost." "Strategies will always try to
  purchase the specified number of contracts/shares/lots/units and nothing less." For futures, "multiply the chart
  price by the Point Value"
  ([Help Center, strategy doesn't generate orders](https://www.tradingview.com/support/solutions/43000478450-i-ve-successfully-added-a-strategy-to-my-chart-but-it-doesn-t-generate-orders/),
  read raw).
- The margin settings "validate position sizes"; at 0% "the script can simulate positions of any size"
  ([Help Center, simulate trading with leverage](https://www.tradingview.com/support/solutions/43000717375-how-do-i-simulate-trading-with-leverage/),
  read raw).
- The same Help Center article defines the margin inputs as "the minimum percentage of a position's value required in
  the account balance for the strategy to simulate opening and sustaining the position". One percentage covers both;
  there is no separate maintenance level.
- My reading of these pages is that an order needing more than `equity / margin%` of notional is dropped whole, not
  reduced. No page states the margin case in exactly those words. **Unverified** against a chart.

### Margin call

From the same Help Center article (read raw):

- **Trigger:** `CurrentEquity <= MarginRequired`, where
  - `CurrentEquity = PriceChange × Direction × PointValue × AbsPositionSize + InitialCapital + NetProfit`;
  - `MarginRequired = LastPrice × PointValue × AbsPositionSize × MarginPercent / 100`, with `LastPrice` described only
    as "the chart price for the calculation".
- **Liquidation price:** `((InitialCapital + NetProfit) / (PointValue × AbsPositionSize) − Direction × EntryPrice) /
  (MarginPercent/100 − Direction)`, rounded to the tick. The Help Center adds that a margin call "is not guaranteed to
  trigger at this calculated price".
- **Size closed:** Money Spent, then market value MVS, then Open Profit and Equity. Then `Margin = MVS × margin ratio`,
  `Available Funds = Equity − Margin`, `Loss = Available Funds / margin ratio` and
  `Cover Amount = TRUNCATE(Loss / Current Price)`. Finally `Margin Call Size = Cover Amount × 4`, "to ensure a Margin
  Call event isn't constantly triggered".

The Strategies page gives the same ten steps and the same TSLA example
([Pine User Manual, Strategies](https://www.tradingview.com/pine-script-docs/concepts/strategies/), read raw):

- 682,438 shares bought at 4.43 with 25% margin.
- At a "Current Price" of 3.9: equity 638,307.86, margin 665,377.05, available funds −27,069.19 and money lost
  −108,276.76.
- Cover −27,763, so 111,052 shares are liquidated.

The two pages disagree on step 3:

- The Help Center writes Open Profit as `ABS(MVS − Money Spent) × −1`.
- The Strategies page writes "the difference between MVS and Money Spent. If the position is short, multiply this value
  by −1."
- The example only has a losing long, where both agree.

**Not stated in TradingView's docs:**

- which intrabar price triggers the check (the bar's low, close, or a bar-magnifier tick);
- the fill price of the forced close, beyond "Current Price";
- how a margin call orders against a stop that is reached on the same bar.

The blog says the closure is "by a market order" (read through a summary). These questions are for a parity check
following `docs/agents/pine-parity.md`.

### The repo's Pine references

| Script | `margin_long/short` | Size rule | Below-minimum size | Effect |
|---|---|---|---|---|
| `orb_candle`, `orb_fvg`, `orb_combined`, `orb_strategies` | 5 / 5 (`orb_candle.pine:9-10`) | Fixed `i_accountSize × i_riskPercent` (10000 × 1%) over R, so risk **does not compound**; then clamped to `max(1, floor(strategy.equity / (price × pointvalue × 0.05)))` (`orb_candle.pine:279-290`, `orb_fvg.pine:614-624`, `orb_combined.pine:620-630`, `orb_strategies.pine:173-183`). The first three use the signal bar's `close`, `orb_strategies` the entry price | `max(1, floor(risk / R))`: at least one contract | In-script clamp at 20×, which still keeps one contract when equity can't margin it, plus TradingView's own entry check and margin call |
| `choch_sr_mtf_strategy` | 5 / 5 (`choch_sr_mtf_strategy.pine:7`) | `strategy.equity × riskPercent` over R (`:511-518`), so it compounds | Dropped below `syminfo.mincontract` (`:510, :518-520`) | No in-script clamp; any limit is TradingView's entry check. The status text says "Orders sent; check margin" (`:595`) |
| `asian_range_limit_strategy` | 0 / 0 (`asian_range_limit_strategy.pine:2`) | Fixed `accountSize × riskPercent` over R (`:119-121`) | `na` below `syminfo.mincontract` (`:117-122`) | No size limit at all |

All six are `//@version=6`.

Own calculation, not checked against TradingView: a 5% margin binds only when stop% < risk% / 20, below 0.05% at
1% risk. `choch_sr`'s default 0.1-0.5% stop filter never reaches 20×, so the margin should not bind for it at 1% risk.

`strategy.risk.max_position_size()` limits position size per the Strategies page, read through a summary. Its exact
semantics were not verified.

## 3. Other engines

### Default sizing and risk sizers

| Engine | Default sizing | Stop-distance risk sizer built in |
|---|---|---|
| TradingView `strategy()` | `default_qty_type` and `default_qty_value` (section 2, which read `strategy.percent_of_equity` and 100 in the v6 reference; a summarised read of [Declaration statements](https://www.tradingview.com/pine-script-docs/language/declaration-statements/) gave `strategy.fixed` and 1, see Unverified); a non-na `qty` on `strategy.entry` overrides them | No; scripts compute `qty` themselves |
| backtrader | `FixedSize(stake=1)` on every strategy ([`strategy.py` L81](https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/strategy.py#L81)) | No; [`sizers/`](https://github.com/mementum/backtrader/tree/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/sizers) holds only `FixedSize`, `PercentSizer` (20% of cash) and `AllInSizer` (100%) ([`percents_sizer.py` L29-90](https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/sizers/percents_sizer.py#L29-L90)) |
| vectorbt (open source) | `size=np.inf`, `size_type="amount"`, `init_cash=100`, `allow_partial=True`, `lock_cash=False` ([`_settings.py` L385-396](https://github.com/polakowo/vectorbt/blob/9ac1b697166b00911def494cf95937274218aa54/vectorbt/_settings.py#L385-L396)); size types `Amount`, `Value`, `Percent`, `TargetAmount`, `TargetValue`, `TargetPercent` ([`enums.py` L384-425](https://github.com/polakowo/vectorbt/blob/9ac1b697166b00911def494cf95937274218aa54/vectorbt/portfolio/enums.py#L384-L425)). Besides the cash limit, `max_size` clips (or rejects without partial fills) and `min_size` rejects | No |
| NautilusTrader | None; the strategy submits a quantity | `FixedRiskSizer` takes entry, stop, equity and risk as a fraction of equity, less 2× commission, floors to `unit_batch_size` and clips only to `hard_limit` and the instrument's `max_quantity`. It ignores margin and leverage, which the `RiskEngine` checks separately: `InitialMarginExceedsFreeBalance` on margin accounts, `NotionalExceedsFreeBalance` on cash accounts ([`sizing.rs` L47-185](https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/sizing.rs#L47-L185); [Python binding](https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/python/sizing.rs#L120-L215); [`engine/mod.rs` L2709-2735](https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/engine/mod.rs#L2709-L2735), L2860-2880). Backtest margin accounts fall back to a **10×** `default_leverage`, others to 1× ([`backtest/config.rs` L280-284](https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/backtest/src/config.rs#L280-L284); [`exchange.rs` L244-250](https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/backtest/src/exchange.rs#L244-L250)). An optional `max_notional_per_order` per instrument denies larger orders as `NotionalExceedsMaxPerOrder` ([`engine/config.rs` L58-59](https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/engine/config.rs#L58-L59); `engine/mod.rs` L2574-2581) |
| backtesting.py | `size=_FULL_EQUITY`, just under 1, all available liquidity; `0 < size < 1` is a fraction of equity, a whole number is units ([L215-240](https://github.com/kernc/backtesting.py/blob/ca2e2611621e472542ba90f7243a1fa06a7d7108/backtesting/backtesting.py#L215-L240)) | No |
| QuantConnect LEAN | Not researched | Not researched. Buying power is per asset class: [`FutureMarginModel`](https://github.com/QuantConnect/Lean/blob/f696c556828e9b3ea6695cb4ac41ff233ba5f430/Common/Securities/Future/FutureMarginModel.cs#L32-L68) uses exchange margin tables, fixed per contract, and US equities get 2× by default. An order failing the check is invalidated with `InsufficientBuyingPower` ([`BrokerageTransactionHandler.cs` L1215-1260](https://github.com/QuantConnect/Lean/blob/f696c556828e9b3ea6695cb4ac41ff233ba5f430/Engine/TransactionHandlers/BrokerageTransactionHandler.cs#L1215-L1260)), and a maintenance breach gives a margin call ([QuantConnect, Buying power](https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/buying-power)) |

So risk sizing and a margin limit are two layers: the strategy or a sizer picks a risk-based size, and the account
model then rejects what it can't margin. Margin comes in two forms, a percentage of notional (TradingView
`margin_long`, Nautilus `margin_init`, backtesting.py `margin`, backtrader `automargin`) or fixed cash per contract
(backtrader `margin`, LEAN `FutureMarginModel`). Real CME micro margins are cash per contract; their values were not
fetched. Defaults are 1:1 in TradingView v6, backtrader and backtesting.py, cash-only in open-source vectorbt, and
10× on Nautilus margin accounts.

### Margin checks and forced closes

| Engine | Leverage / margin input | Entry check | Forced close | Source |
|---|---|---|---|---|
| backtrader | `CommInfoBase` params `margin`, `mult`, `automargin`, `leverage` (default 1.0) | With `checksubmit` (default True) the order is pseudo-executed. If cash would go negative it gets status `Margin` and is not accepted. Opening cash is `value / leverage` | None found | [`comminfo.py` L104-130, L169-219](https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/comminfo.py#L104-L219); [`bbroker.py` L558-582, L771-788](https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/brokers/bbroker.py#L558-L788) |
| backtesting.py | `Backtest(margin=1.)`, leverage `1/margin`; "No difference is made between initial and maintenance margins" | Order cancelled "due to insufficient margin" if `size × price > margin_available × leverage`. A relative size is sized from available margin | When equity ≤ 0 at a bar's close, every trade closes at `last_price` (the close) and the run stops (`_OutOfMoneyError`) | [`backtesting.py` L727-748, L850-873, L966-1013, L1167-1170](https://github.com/kernc/backtesting.py/blob/ca2e2611621e472542ba90f7243a1fa06a7d7108/backtesting/backtesting.py#L850-L873) |
| vectorbt (open source) | No `leverage` parameter: zero hits in `portfolio/nb.py`. Its only mention in `base.py` is a link to PRO | `buy_nb` shrinks a buy to the size the cash limit affords. With `allow_partial=False` (default True) it rejects the order instead (`PartialFill`). Shorts are limited by free cash only with `lock_cash` or an infinite percent size | None | [`nb.py` buy_nb L94-215, sell_nb L236-345](https://github.com/polakowo/vectorbt/blob/16eae937db92ce990db544af5ac9434b1b1f4226/vectorbt/portfolio/nb.py#L94-L345); [`base.py` L64-70](https://github.com/polakowo/vectorbt/blob/16eae937db92ce990db544af5ac9434b1b1f4226/vectorbt/portfolio/base.py#L64-L70) |
| vectorbt PRO (closed source, docs only) | `leverage`, `leverage_mode` "lazy" (borrow once cash runs out) or "eager" | Size type decides how much capacity is used | "The engine does not liquidate positions when equity reaches zero" | [docs](https://vectorbt.pro/features/backtesting/fees-slippage-and-leverage/), read through a summary |
| NautilusTrader | Margin account; `LeveragedMarginModel` (default): `notional / leverage × margin_init`. `StandardMarginModel`: `notional × margin_init`, leverage ignored | RiskEngine denies the order with `InitialMarginExceedsFreeBalance` | Opt-in `liquidation_enabled` (default false), with `liquidation_trigger_ratio` 1.0 on equity / maintenance margin. Closes **every** open position in the breached currency with reduce-only IOC market orders at best bid/ask | [accounting.md L76-95, L405-470](https://github.com/nautechsystems/nautilus_trader/blob/1687ad0469476166d816ec7f52c916b7f67b9386/docs/concepts/accounting.md#L405-L470); [`margin_model.rs` L237-350](https://github.com/nautechsystems/nautilus_trader/blob/1687ad0469476166d816ec7f52c916b7f67b9386/crates/model/src/accounts/margin_model.rs#L237-L350); [`risk/engine/mod.rs` L2633-2730](https://github.com/nautechsystems/nautilus_trader/blob/1687ad0469476166d816ec7f52c916b7f67b9386/crates/risk/src/engine/mod.rs#L2633-L2730); [`backtest/config.rs` L353-362](https://github.com/nautechsystems/nautilus_trader/blob/1687ad0469476166d816ec7f52c916b7f67b9386/crates/backtest/src/config.rs#L353-L362); [`exchange.rs` L1944-2100](https://github.com/nautechsystems/nautilus_trader/blob/1687ad0469476166d816ec7f52c916b7f67b9386/crates/backtest/src/exchange.rs#L1944-L2100); [`matching_engine/mod.rs` L3192-3290](https://github.com/nautechsystems/nautilus_trader/blob/1687ad0469476166d816ec7f52c916b7f67b9386/crates/execution/src/matching_engine/mod.rs#L3192-L3290) |
| zipline-reloaded | No margin model: `buying_power = np.inf`, `regt_margin = np.inf`, initial and maintenance requirement `0.0` unless overridden | Optional `set_max_leverage(L)` registers `MaxLeverage`. It raises `AccountControlViolation` when gross leverage exceeds L, failing the run rather than resizing | None | [`ledger.py` L741-797](https://github.com/stefan-jansen/zipline-reloaded/blob/bdf356fa8af4673a87fa9544d5e2040d826b78d8/src/zipline/finance/ledger.py#L741-L797); [`controls.py` L284-342](https://github.com/stefan-jansen/zipline-reloaded/blob/bdf356fa8af4673a87fa9544d5e2040d826b78d8/src/zipline/finance/controls.py#L284-L342); [`algorithm.py` L2011-2021](https://github.com/stefan-jansen/zipline-reloaded/blob/bdf356fa8af4673a87fa9544d5e2040d826b78d8/src/zipline/algorithm.py#L2011-L2021) |

The commonest form is an entry-time affordability check that cancels the order (backtrader, backtesting.py,
Nautilus, TradingView). A *forced close* is rarer:

- backtesting.py stops the run only at zero equity.
- Nautilus liquidates only when opted in.
- TradingView closes four times the shortfall's units, the only partial rule among the engines read here.

None of them shrinks an over-size order to fit, except vectorbt's partial buys and Pine scripts that clamp in their own
code, as the repo's ORB references do.

## 4. Leverage and risk sizing in this engine

### Today

- `_prepare_trade` sizes from current net equity:
  `qty = rounded_qty((current_net × risk_pct / 100) / (risk_points × point_value), qty_step)`. A size below `min_qty`
  is discarded (`backtest.py:187-189`).
- R, targets and size use the bid at the fill (`README.md` "Bid and ask").
- Only one trade is open per asset and timeframe (`README.md:214`).
- There is no margin, buying power or notional check anywhere in `tester_framework/`. A recursive grep of its `.py`
  files for `margin|leverage|notional` returns no hits.

### Implied leverage (own calculation)

Notional / equity = `qty × price × pv / E` = `risk% × price / R` = **risk% / (R as a fraction of price)**. The point
value cancels out.

| Case | risk | R / price | Leverage |
|---|---|---|---|
| `choch_sr` with `--stop_distance 0.1-0.5%` (Pine default) | 1% | 0.1% to 0.5% | 10× to 2× |
| MNQ at its 4-tick minimum R (1 point) at an illustrative 20,000 | 1% | 0.005% | 200× (50 contracts on $10,000) |
| EURUSD, 5-pip R at 1.10 | 1% | 0.045% | about 22× |
| `test_sizing_discards_below_min_qty_and_has_no_margin_cap`: capital 10,000, 5%, R 0.1 at 100 | 5% | 0.1% | 50× (qty 5,000) |

Worked examples at $10,000 net equity and 1% risk ($100), floored with the repo's `rounded_qty` and the
`config/assets.json` values at `be57b1e`. Assumed prices: MNQ 21,000, MGC 4,000, EURUSD 1.10, BTCUSDT 95,000.

| Asset | Stop | Stop points | Qty | Notional | Leverage |
|---|---|---|---|---|---|
| MNQ | min (4 ticks) | 1.0 | 50 | $2,100,000 | 210× |
| MNQ | 0.1% | 21.0 | 2 | $84,000 | 8.4× |
| MNQ | 0.5% | 105.0 | 0 (discarded, < `min_qty`) | - | - |
| MGC | min (4 ticks) | 0.4 | 25 | $1,000,000 | 100× |
| MGC | 0.1% | 4.0 | 2 | $80,000 | 8.0× |
| EURUSD | min (1 tick) | 0.00001 | 10,000,000 | $11,000,000 | 1,100× |
| EURUSD | 0.1% | 0.0011 | 90,000 | $99,000 | 9.9× |
| EURUSD | 0.5% | 0.0055 | 18,000 | $19,800 | 2.0× |
| BTCUSDT | min (1 tick) | 0.1 | 1,000 | $95,000,000 | 9,500× |
| BTCUSDT | 0.1% | 95.0 | 1.052 | $99,940 | 10.0× |
| BTCUSDT | 0.5% | 475.0 | 0.210 | $19,950 | 2.0× |

From these:

- The `min_risk_ticks` floor bounds the size but not the leverage: it still allows 100× to 9,500× on these assets.
- A `--stop_distance` range with a `%` minimum is already a leverage cap of `risk% / min%`; `0.1-0.5%` at 1% risk
  caps it at 10×. A `pips` minimum caps it only at a given price.
- Costs charged as a percentage of notional scale with leverage. BTCUSDT's `taker_percent: 0.05` per side at 9,500×
  costs about 4.75× equity on entry alone.
- The same stop% gives the same leverage at any equity: compounding grows the notional, not the ratio.

So `choch_sr` at its Pine stop distance limits stays under the 20× that `margin_long=5` allows, and TradingView's entry
check never binds for it. An ORB trade with a few-tick stop is where the engine and Pine part: Pine clamps MNQ at
`floor(10,000 / (20,000 × 2 × 0.05)) = 5` contracts, while the engine trades 50.

### Where leverage does not matter

Under risk sizing a trade loses about `risk%` at its stop whatever the leverage. R, Avg R, win rate and MFE R don't
depend on size:

- R is `(raw_exit − raw_entry) × direction / initial_risk` (`backtest.py:312`).
- Net R divides net PnL by `initial_risk × qty × point_value` (`backtest.py:375-376`).
- Every cost is per unit or a percentage of notional, so net R doesn't depend on size either (own reasoning).

So in `fixed` and `trailing` mode a cap doesn't change a capped trade's R. It changes the money at stake on that trade,
and so Return, Max DD, Return / DD, Sharpe and later compounding. The exceptions are the partial split, `min_qty`
discards, and later sizes that change with equity (summary).

### Where leverage does matter

1. **A notional cap with a tight stop.** A capped trade risks less than `risk%`. Equity-based metrics differ from an
   uncapped run, while R-based ones don't.
   - If the cap pushes the size below `min_qty`, the signal becomes a discarded signal.
   - In `partial` exit mode a smaller size can change the split, or discard the trade when a stage falls below
     `min_qty` (`partial_targets`, `backtest.py:139-152`).
2. **A margin call before the stop** (own calculation from the TradingView formulas).
   - With margin ratio `m` and leverage `L` at entry, a long reaches `CurrentEquity = MarginRequired` after an adverse
     move of `d* = (1/L − m) / (1 − m)` of price. A short reaches it after `(1/L − m) / (1 + m)`.
   - Under risk sizing `L = r / d_stop`, so a long is margin-called before its stop when
     `d_stop < m / (1/r − 1 + m)`. With r = 1% and m = 5% that is a stop tighter than about 0.0505%, i.e. L above
     about 19.8×.
   - At `L = 1/m` exactly, `d* = 0`: a trade opened right at the cap is margin-callable on its first adverse tick.
   - Pine ORB clamps to `floor(equity / one contract's margin)`. A clamped trade therefore starts with only the
     flooring slack, less than one contract's margin, before TradingView would liquidate four times the cover amount.
   - A plain cap that never liquidates (option A) can then differ from TradingView on exactly the trades it clamps.
3. **Gaps through the stop.** A gap fills at the open (`README.md` Execution Model), so the loss is
   `L × gap fraction`. At 200× a 0.5% gap costs the whole account. The engine has no floor: net equity can go
   negative, after which every size is below `min_qty` and every later signal is discarded (own reasoning from
   `backtest.py:187-189`).
4. **Intrabar ordering.** Venues trigger liquidation on their own price (Binance's mark price; TradingView's "chart
   price"), which can come before the stop on the bar's path. Simulating this would need a second exit level inside
   the path loop (`backtest.py:656-708`).
5. **Financing** is charged on notional (`README.md:41`), so it scales with size and leverage adds nothing. Only a
   cash-margin stock account, where interest falls on the borrowed part, would need a leverage-aware charge, and the
   repo has none.

### Fixed-fraction and percent-of-equity sizing

When size is a percentage of equity (Pine's `default_qty_type = strategy.percent_of_equity` with values above 100,
such as the TSLA example's 300%), leverage is the size setting:

- Each trade's return is `L ×` the price return, so the equity curve's swings and drawdown grow roughly with L.
  Compounding makes it not exactly proportional.
- With no stop, ruin comes at an adverse move of `1/L` (own reasoning).

The engine has no such mode: its only size rule is risk sizing. This case matters only if one is added.

## 5. Options

### A. Cap notional at `equity × L` (recommended)

`qty = min(risk_qty, rounded_qty(current_net × L / (fill_price × point_value), qty_step))`. Details:

- Use the same bid-at-fill price as R, and `current_net` as sizing does.
- Off by default, so every existing result and smoke test is unchanged.
- Set it like `--risk`: global or per asset (`--max_leverage 20` or `--max_leverage MNQ=20,EURUSD=30`). It could also
  be a per-asset field in `config/assets.json`.
- ADR 0006 is the precedent for an engine-owned, per-asset limit that discards in the engine and counts in
  `Discarded`.

Pros:

- Small: one line of sizing plus a flag.
- Matches the ORB Pine's in-script clamp at `L = 20`, except for Pine's `max(1, …)` floor, its fixed account size for
  risk, and its use of the signal bar's `close` (`orb_candle.pine:286`).
- Makes the MNQ/EURUSD tight-stop results realistic.

Cons:

- It is not TradingView's own rule. TradingView drops an unaffordable order rather than shrinking it, so the
  `choch_sr` Pine would *skip* such a trade where option A would shrink it.
- It doesn't simulate the margin call that can hit a trade clamped near `1/m`.

A per-trade `capped` flag and a count of capped trades in the variant results would keep the effect visible.

Tests (unit, in the style of `tests/test_pine_differences.py`):

- the cap binds and gives `floor(E × L / (P × pv))`;
- the cap doesn't bind and the size is unchanged;
- the cap goes below `min_qty` and the signal is discarded and counted;
- the cap compounds with `current_net`;
- a `"bid_ask"` asset uses the bid at the fill;
- `partial` mode with a capped size.

Files to update:

- `test_sizing_discards_below_min_qty_and_has_no_margin_cap` (it asserts "no margin cap");
- the README Sizing bullet (`README.md:560`) and sizing paragraph (`:214`);
- the GLOSSARY "Discarded signal" entry, plus new glossary terms for the cap and leverage;
- an ADR.

### B. Pine-style `margin_long` / `margin_short` with margin-call liquidation

This would add the entry check and, each bar, `CurrentEquity <= MarginRequired`, with a forced partial exit of
4 × cover amount.

Pros: parity with TradingView's report, including its "Margin calls" count.

Cons:

- Large: a new exit reason, partial forced exits interleaved with stops, targets and trailing, and R accounting for a
  partly liquidated trade.
- It depends on undocumented TradingView choices: which intrabar price, the fill price, and ordering against the stop.
  Each would need a chart check before it could be pinned by a test.
- Under the repo's 1% risk sizing it only bites above about 20× at 5% margin (section 4).

Not recommended now.

### C. Financing

Already done for the assets that have it: funding and swap, on notional. Futures need none. Nothing to add unless a
stock-like asset arrives.

## 6. Open questions for the user

1. **Clamp or discard** when the risk size exceeds the cap?
   - Clamp matches the ORB Pine and keeps the trade.
   - Discard matches TradingView's capital rule (and, unverified, its margin rule) and so the `choch_sr` Pine. It also
     matches backtrader, backtesting.py and NautilusTrader, which reject the order. Open-source vectorbt shrinks a
     buy instead, and zipline has no check.
   - Either could be a choice, but one default is simpler.
2. **Run flag or asset config?** A flag sweeps like `--risk`. An asset field records a venue fact (ESMA-style 30:1 FX,
   a futures broker's day margin). Real limits are per broker and per account, and I did not verify any specific
   broker's figures for MNQ, MES, MGC or BTCUSDT.
3. **Is TradingView parity for margin calls worth a check?** Questions for `docs/agents/pine-parity.md`:
   - Does an unaffordable `qty` get dropped or shrunk with `margin_long=5`?
   - Which price triggers a margin call within a bar?
   - Does a clamped ORB trade get margin-called before its stop?
4. **Should the engine floor equity at zero** and end the variant, as backtesting.py does, instead of discarding every
   later signal?

## 7. Sources and what stayed unverified

Read raw:

- [Pine v6 reference `strategy()`, `strategy.margin_liquidation_price`, `strategy.cash`, `strategy.percent_of_equity`](https://www.tradingview.com/pine-script-reference/v6/#fun_strategy)
- [Pine User Manual, Strategies, "Margin and leverage"](https://www.tradingview.com/pine-script-docs/concepts/strategies/)
- [TradingView Help Center, How to simulate trading with leverage](https://www.tradingview.com/support/solutions/43000717375-how-do-i-simulate-trading-with-leverage/)
- [TradingView Help Center, strategy doesn't generate orders](https://www.tradingview.com/support/solutions/43000478450-i-ve-successfully-added-a-strategy-to-my-chart-but-it-doesn-t-generate-orders/)
- [CME, Margin: Know What's Needed](https://www.cmegroup.com/education/courses/introduction-to-futures/margin-know-what-is-needed)
- Source at the pinned commits linked in section 3. The default sizing table pins backtrader `b853d7c`, vectorbt
  `9ac1b69`, NautilusTrader `6702552`, backtesting.py `ca2e261` and LEAN `f696c55`.

Read through a summary:

- [Pine v6 migration guide](https://www.tradingview.com/pine-script-docs/migration-guides/to-pine-version-6/)
- [Pine FAQ, Strategies](https://www.tradingview.com/pine-script-docs/faq/strategies/)
- [Pine User Manual, Declaration statements](https://www.tradingview.com/pine-script-docs/language/declaration-statements/)
- [TradingView blog, Strategy leverage (2021-05-26)](https://www.tradingview.com/blog/en/strategy-leverage-24638/)
- [Binance, Leverage and Margin](https://www.binance.com/en/support/faq/leverage-and-margin-of-usd%E2%93%A2-m-futures-360033162192)
- [Binance, Liquidation Protocols](https://www.binance.com/en/support/faq/binance-futures-liquidation-protocols-360033525271)
- [Binance, Funding Rates](https://www.binance.com/en/support/faq/introduction-to-binance-futures-funding-rates-360033525031)
- [OANDA, margin rules](https://help.oanda.com/uk/en/faqs/margin-terminology.htm)
- [vectorbt PRO, Fees, slippage and leverage](https://vectorbt.pro/features/backtesting/fees-slippage-and-leverage/)
- [QuantConnect, Buying power](https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/buying-power)

Unverified:

- Which intrabar price triggers a TradingView margin call, its fill price, and its order against a stop on the same
  bar.
- Whether TradingView drops or shrinks an order that exceeds the margin. The Help Center says "nothing less", but
  about capital, not margin specifically.
- A first-party definition of "buying power".
- Current CME margins for MNQ, MES and MGC, and Binance's BTCUSDT tier table (published as images).
- Interest on stock margin loans.
- The MNQ prices of 20,000 and 21,000 are illustrative, not read from data.
- TradingView's `default_qty_type` and `default_qty_value` defaults: the v6 reference read raw gave
  `strategy.percent_of_equity` and 100, a summarised read of the Declaration statements page gave `strategy.fixed`
  and 1. None of the repo's Pine references depends on them, since all pass `qty`.
