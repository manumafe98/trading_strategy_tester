# Risk sizing and leverage: established engines vs trading_strategy_tester

Input for a discussion about whether risk-based sizing needs a leverage or notional cap. Engine claims come from
official docs or source at the pinned commit in Sources, fetched on 2026-12-03. TradingView pages were read through
a summarising fetch, so they are paraphrased, not quoted. "Not found" means not found in the named file or tree at
that commit. It does not prove the feature is absent. Prices in the worked examples are assumed round numbers, not
read from `data/`.

## Our engine today

| Topic | Ours (repo at `be57b1e`) |
|---|---|
| Sizing rule | `qty = rounded_qty((current_net * risk_pct / 100) / (risk_points * point_value), qty_step)` (`tester_framework/backtest.py:187`); `rounded_qty` floors to `qty_step` (`:127-129`) |
| Risk default | `--risk` default `"1"` (percent), global or per asset (`tester_framework/__main__.py:518`) |
| Equity base | `current_net` starts at `--capital` (`backtest.py:556`) and adds each closed trade's `net_pnl` (`:723`), so sizing compounds on realised net equity (README:214) |
| Discards | Stop distance below `min_risk_ticks * tick_size` (`backtest.py:183-184`, README:216); outside `--stop_distance` limits (`:185-186`, README:229); `qty < min_qty` (`:188-189`) |
| Margin / leverage / notional cap | None. `margin` and `leverage` appear in no `.py` or config file, only in README:560 and the Pine references. `tests/test_pine_differences.py:82-93` pins the missing cap: 5% risk on a 0.1-point stop gives `qty == 5000` |
| Positions | One open trade per asset/timeframe (README:214), so per-trade notional is the whole exposure |

Per-asset inputs (`config/assets.json`):

| Asset | `point_value` | `tick_size` | `min_risk_ticks` | `qty_step` = `min_qty` |
|---|---|---|---|---|
| MNQ | 2.0 | 0.25 | 4 | 1 |
| MGC | 10.0 | 0.1 | 4 | 1 |
| MES | 5.0 | 0.25 | 4 | 1 |
| EURUSD / GBPUSD | 1.0 | 0.00001 | 1 | 1000 |
| BTCUSDT | 1.0 | 0.1 | 1 | 0.001 |

### Leverage implied by fixed-fractional sizing

Before rounding, notional / equity = `qty * price * point_value / equity` = `(risk_pct / 100) * price / risk_points` =
**risk% / stop%**, where stop% is the stop distance as a percentage of price. Equity and `point_value` cancel. Notional
compounds with equity, but the leverage ratio depends only on the risk percentage and the stop distance in percent. Flooring to
`qty_step` lowers it, which matters only when the qty is a few contracts. At 1% risk, a 0.1% stop is 10x, 0.05% is 20x,
and 0.01% is 100x.

Worked examples, $10,000 net equity, 1% risk ($100), computed with the repo's `rounded_qty`. Prices are assumed:
MNQ 21,000, MGC 4,000, EURUSD 1.10, BTCUSDT 95,000.

| Asset | Stop | Stop points | Qty | Notional | Notional / equity |
|---|---|---|---|---|---|
| MNQ | min (4 ticks) | 1.0 | 50 | $2,100,000 | 210x |
| MNQ | 0.1% | 21.0 | 2 | $84,000 | 8.4x |
| MNQ | 0.5% | 105.0 | 0 (discarded, < `min_qty`) | - | - |
| MGC | min (4 ticks) | 0.4 | 25 | $1,000,000 | 100x |
| MGC | 0.1% | 4.0 | 2 | $80,000 | 8.0x |
| EURUSD | min (1 tick) | 0.00001 | 10,000,000 | $11,000,000 | 1,100x |
| EURUSD | 0.1% | 0.0011 | 90,000 | $99,000 | 9.9x |
| EURUSD | 0.5% | 0.0055 | 18,000 | $19,800 | 2.0x |
| BTCUSDT | min (1 tick) | 0.1 | 1,000 | $95,000,000 | 9,500x |
| BTCUSDT | 0.1% | 95.0 | 1.052 | $99,940 | 10.0x |
| BTCUSDT | 0.5% | 475.0 | 0.210 | $19,950 | 2.0x |

Consequences:

- The `min_risk_ticks` floor bounds the qty but not the leverage. It still allows 100x to 9,500x on these assets.
- A `--stop_distance` range with a `%` minimum is already an implicit leverage cap of `risk% / min%`. For example,
  `0.1-0.5%` at 1% risk caps it at 10x (README:229, :565). A `pips` minimum caps it only for a given price level.
- Costs charged as a percentage of notional scale with leverage. BTCUSDT's `taker_percent: 0.05` per side, at
  9,500x, costs about 4.75x equity on entry alone. README:214 already notes that costs can push a loss past the risk %.
- With no cap, the same stop% gives the same leverage at any equity. Compounding grows the notional, not the ratio.

## 1. Per-engine summary

| Engine | Default sizing | Risk (stop-distance) sizer built in | Leverage allowed / default | Order exceeds buying power |
|---|---|---|---|---|
| TradingView `strategy()` | `default_qty_type = strategy.fixed`, `default_qty_value = 1`; also `strategy.cash`, `strategy.percent_of_equity` [1]. A non-na `qty` on `strategy.entry` overrides the default [2] | No; scripts compute `qty` themselves (see below) | `margin_long` / `margin_short` default 100 = 1:1 [1]; in v5 the default was 0 (no funds check) [3]. The values become the "Long/Short leverage" inputs [2] | v6 defaults: an entry that needs more than the available funds is not opened [3][4]. No source found says it is resized. Margin call events later liquidate 4x the shortfall quantity [2] |
| Backtrader | `FixedSize(stake=1)` set on every strategy (`strategy.py:81`) [5] | No; `sizers/` holds only `fixedsize.py` and `percents_sizer.py` (`PercentSizer` 20% of cash, `AllInSizer` 100%) [6][7] | `CommInfoBase.leverage` default 1.0; futures-like via fixed cash `margin` per contract or `automargin` (`margin = price * automargin`) [8] | `checksubmit=True` by default: each submitted order is pseudo-executed against cash and, if cash would go < 0, gets status `Margin` and is not accepted [9]. At fill time an unaffordable opening is nullified and also gets `Margin` [9]. No clipping |
| vectorbt (open source) | `size=np.inf`, `size_type="amount"`, `init_cash=100`, `allow_partial=True`, `lock_cash=False` [10]. `size_type`s: `Amount`, `Value`, `Percent` (of cash when buying), `TargetAmount`, `TargetValue`, `TargetPercent` [11] | No | `leverage` not found in `portfolio/nb.py`, `enums.py`, `base.py` [10][11][12]. Longs are limited by cash. Shorts are not limited unless `lock_cash` [11] | Longs: clipped to what cash buys (partial fill) by default, or rejected with `allow_partial=False`. Also `max_size` (clip, or reject without partial) and `min_size` (reject) [12] |
| vectorbt PRO (docs only) | Not checked | Not checked | `leverage` plus `leverage_mode` (`"lazy"` default: borrows only after own cash runs out; `"eager"`). The default `leverage` value is not stated on the page [13] | Orders stop filling when equity reaches zero; no liquidation [13] |
| NautilusTrader | No default size; the strategy submits a quantity | `FixedRiskSizer.calculate(entry, stop_loss, equity, risk, ..., hard_limit=None, unit_batch_size, units)` [14][15] | `CASH` accounts: no leverage [16]. `MARGIN`: per-instrument `leverages`, `default_leverage` falls back to **10x** for margin accounts in backtests, else 1x [17][18]. `LeveragedMarginModel` (default: margin = notional / leverage * `margin_init`) or `StandardMarginModel` (notional * `margin_init`) [16] | `RiskEngine` denies the order: `InitialMarginExceedsFreeBalance` (margin), `NotionalExceedsFreeBalance` (cash, unless borrowing) [19]. Optional `max_notional_per_order` per instrument, denied as `NotionalExceedsMaxPerOrder` [19][20] |
| backtesting.py | `size=_FULL_EQUITY` (just under 1 = all available liquidity); `0 < size < 1` is a fraction of equity, a whole number is units [21] | No | `Backtest(margin=1.)`; leverage = 1 / margin, e.g. `margin=0.02` for 50:1 [21] | Broker cancels the order with an "insufficient margin" warning. A relative size is computed from `margin_available * leverage`. At equity <= 0 all trades close and the run stops [21] |
| QuantConnect LEAN | Not researched (`SetHoldings`, `CalculateOrderQuantity`) | Not researched | Per asset-class buying-power model: `FutureMarginModel` (exchange margin tables, fixed per contract), `CashBuyingPowerModel` / `BuyingPowerModel` for FX and crypto; US equities 2x by default; settable per security [22][23] | Submission fails the buying-power check; orders are invalidated with `InsufficientBuyingPower` [24]. Maintenance-margin breach gives a margin call [22] |

### TradingView: what the reference scripts do

The Pine references size in three ways. README:560 describes only the ORB family.

| Script | `margin_long/short` | Risk base | Below-minimum size | Notional cap |
|---|---|---|---|---|
| `orb_candle`, `orb_fvg`, `orb_combined`, `orb_strategies` | 5 / 5 (`orb_candle.pine:9-10`) | Fixed `i_accountSize` input (default 10000) * `i_riskPercent` (`orb_candle.pine:62-70, :280`): **does not compound** | `max(1, floor(risk / R))`, so at least one contract | In script: `contracts := min(contracts, max(1, floor(strategy.equity / (close * pointvalue * 0.05))))` (`orb_candle.pine:286-290`; `orb_fvg.pine:619-624`; `orb_combined.pine:625-630`; `orb_strategies.pine:179-182` uses the entry price). Notional is at most 20x equity, but the `max(1, ...)` keeps one contract even when equity cannot cover its margin |
| `choch_sr_mtf_strategy` | 5 / 5 (`:7`) | `strategy.equity * riskPercent / 100` (`:511`): compounds | Discards if `quantity < syminfo.mincontract` (`:510, :518-520`) | None in script. It relies on the broker emulator, whose v6 rule skips unaffordable entries [3]. The status line "Orders sent; check margin" points at that (`:595`) |
| `asian_range_limit_strategy` | 0 / 0 (`:2`) | Fixed `accountSize` input * `riskPercent` (`:44-45, :119`) | Returns `na` below `mincontract` (`:117-122`) | None. Margin 0 means no funds check, i.e. unlimited leverage [3]; the docs call 0% margin misleading [2] |

Derived from the formula above, not checked against TradingView: a 5% margin binds only when stop% < risk% / 20,
which is below 0.05% at 1% risk. On MNQ at 21,000 that is about 10.5 points, where the emulator or script allows
4 contracts (16.8x) and ours trades 4 contracts too. At a 1-point MNQ stop the cap gives 4 contracts and ours
gives 50. `choch_sr`'s default 0.1-0.5% stop filter (README:565) never reaches 20x, so the margin cap should not
bind for it at 1% risk.

`strategy.risk.max_position_size()` limits position size per the TradingView strategies page as summarised [2].
Its exact semantics were not verified.

## 2. How engines combine risk% sizing with a cap

- **No engine found here ships a stop-distance risk sizer, except Nautilus `FixedRiskSizer`.** Even that one does
  not look at margin or leverage. It clips only to `hard_limit` (an absolute quantity) and the instrument's
  `max_quantity`, floors to `unit_batch_size`, and takes `risk` as a fraction of equity (`equity * risk`, less
  2x commission) [14]. The leverage limit is enforced separately, when the `RiskEngine` denies the order [19].
- **Two layers are the usual pattern.** The strategy or sizer computes a risk-based qty. The broker or account model
  then applies a margin or cash check that **rejects** the order. Backtrader [9], Nautilus [19], backtesting.py
  [21], LEAN [24] and TradingView v6 [3] all reject. vectorbt OSS is the only one found that **clips** by
  default (`allow_partial=True`) [12].
- **Clipping inside the strategy** is what the ORB Pine scripts do by hand: risk qty, then `min` with an
  equity / margin-per-contract bound.
- **Margin is defined in two forms.** One is a percentage of notional (TradingView `margin_long`, Nautilus
  `margin_init`, backtesting.py `margin`, backtrader `automargin`). The other is fixed cash per contract
  (backtrader `margin` [8], LEAN `FutureMarginModel` exchange tables [23]). Real CME micro margins are fixed cash
  per contract. Their values were not fetched here.
- **Defaults are conservative:** 1:1 in TradingView v6 [1], backtrader [8] and backtesting.py [21]; cash-only in
  vectorbt OSS. Nautilus is the exception, with a 10x default on margin accounts [18].
- **What happens after entry** varies. TradingView simulates margin calls that liquidate part of the position [2].
  backtesting.py stops the run at zero equity [21]. LEAN has a margin call model [22]. vectorbt PRO and our engine
  do not liquidate.

## 3. Implications for us

Options seen across engines. These are listed as facts, not recommendations:

| Option | Seen in | Effect on our engine | Pine parity |
|---|---|---|---|
| Per-asset margin % of notional that **clips** qty to `equity / (price * point_value * margin)` | ORB Pine scripts (hand-coded), vectorbt partial fill | Lowers qty on tight stops. Trades still happen; realised risk is below 1% | Matches ORB scripts if margin = 5% and `max(1, ...)` is kept. The ORB scripts also size risk on a fixed account size, which we do not |
| Per-asset margin % that **discards** the trade (counted in `Discarded`) | TradingView v6 emulator, backtrader, Nautilus, backtesting.py, LEAN | Same shape as the existing `min_qty` / `min_risk_ticks` discards | Matches `choch_sr_mtf_strategy` (margin 5, emulator skips) if the emulator's check is what fires. Not verified against TradingView |
| Fixed cash margin per contract (futures) | backtrader `margin`, LEAN `FutureMarginModel` | Needs a new `assets.json` field; does not fit FX/BTC as well | No Pine script uses it; Pine margin is a percentage [1] |
| Max notional % of equity (a leverage limit) | backtesting.py `margin`, vectorbt PRO `leverage`, Nautilus `default_leverage` | Equivalent to margin % = 1 / leverage | Same as a Pine margin %, expressed the other way |
| Absolute max qty or max notional per order | Nautilus `hard_limit`, `max_notional_per_order`; vectorbt `max_size` | Does not scale with equity | No Pine equivalent in the reference scripts |
| Stop-distance floor in % | Ours already (`--stop_distance`), `choch_sr` Pine `f_stop_distance_ok` | Bounds leverage at risk% / min% without a new concept | Already matches CHoCH |
| Nothing (today) | asian_range Pine (`margin 0`), our engine | Leverage up to risk% / stop%; 210x-9,500x at the minimum stop above | Matches only `asian_range_limit_strategy` |

Parity notes:

- Adding any cap changes the smoke results wherever a trade exceeds it, and changes
  `test_sizing_discards_below_min_qty_and_has_no_margin_cap` (`tests/test_pine_differences.py:82`).
- README:560 would need splitting by script. Only the ORB scripts trade `max(1, ...)` and clip at 5%. CHoCH relies
  on the emulator, and asian_range has no check at all.
- Not found in any source read: whether the TradingView emulator rejects or reduces an entry that a nonzero margin
  cannot cover. The sources say it is "not opened" [3][4], which is a reject, but none states the exact rule for
  `qty` passed on `strategy.entry`.

## 4. Sources

Commits: Backtrader `b853d7c`; vectorbt `9ac1b69`; NautilusTrader `6702552`; backtesting.py `ca2e261`; LEAN
`f696c55`; TradingView docs live, fetched 2026-12-03.

1. TradingView, Declaration statements (`strategy()` `default_qty_type`, `margin_long/short` defaults): https://www.tradingview.com/pine-script-docs/language/declaration-statements/
2. TradingView, Concepts / Strategies (position sizing, margin, margin call algorithm and TSLA example): https://www.tradingview.com/pine-script-docs/concepts/strategies/#margin
3. TradingView, Migration to Pine v6, "Default margin percentage": https://www.tradingview.com/pine-script-docs/migration-guides/to-pine-version-6/
4. TradingView support, "Strategy doesn't generate orders" (not enough capital): https://www.tradingview.com/support/solutions/43000478450-i-ve-successfully-added-a-strategy-to-my-chart-but-it-doesn-t-generate-orders/
5. Backtrader `strategy.py` default sizer: https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/strategy.py#L81
6. Backtrader `sizers/` tree: https://github.com/mementum/backtrader/tree/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/sizers
7. Backtrader `percents_sizer.py`: https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/sizers/percents_sizer.py#L29-L90
8. Backtrader `comminfo.py` margin, automargin, leverage, getsize: https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/comminfo.py#L41-L197
9. Backtrader `bbroker.py` checksubmit (L88, L226), `check_submitted` (L558-581), cash nullify in `_execute` (L770-789), Margin at fill (L840-843): https://github.com/mementum/backtrader/blob/b853d7c90b6721476eb5a5ea3135224e33db1f14/backtrader/brokers/bbroker.py#L558-L581
10. vectorbt `_settings.py` portfolio defaults: https://github.com/polakowo/vectorbt/blob/9ac1b697166b00911def494cf95937274218aa54/vectorbt/_settings.py#L385-L396
11. vectorbt `portfolio/enums.py` `SizeType` (L384-425), `Order` docs incl. `lock_cash`, `allow_partial`, `max_size` (L1503-1621): https://github.com/polakowo/vectorbt/blob/9ac1b697166b00911def494cf95937274218aa54/vectorbt/portfolio/enums.py#L384-L425
12. vectorbt `portfolio/nb.py` `buy_nb` (cash limit L115-136, max_size L159, partial fill L180-200, rejects L206-210): https://github.com/polakowo/vectorbt/blob/9ac1b697166b00911def494cf95937274218aa54/vectorbt/portfolio/nb.py#L94-L215
13. vectorbt PRO, Fees, slippage and leverage: https://vectorbt.pro/features/backtesting/fees-slippage-and-leverage/
14. Nautilus `crates/risk/src/sizing.rs` `calculate_fixed_risk_position_size` (L47-150), `calculate_riskable_money` (L166-185): https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/sizing.rs#L47-L185
15. Nautilus Python `FixedRiskSizer` binding: https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/python/sizing.rs#L120-L215
16. Nautilus, Accounting (account types L11-29, margin accounts L74-78, margin models L402-497): https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/docs/concepts/accounting.md#L402-L497
17. Nautilus backtest `config.rs` `default_leverage`, `leverages`: https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/backtest/src/config.rs#L280-L284
18. Nautilus backtest `exchange.rs` leverage fallback: https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/backtest/src/exchange.rs#L244-L250
19. Nautilus `RiskEngine` margin check (L2709-2735), cash balance check (L2860-2880), max notional per order (L2574-2581): https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/engine/mod.rs#L2709-L2735
20. Nautilus `RiskEngineConfig.max_notional_per_order`: https://github.com/nautechsystems/nautilus_trader/blob/6702552d2e0653ced9581b0d86701594b165cbc0/crates/risk/src/engine/config.rs#L58-L59
21. backtesting.py `backtesting.py`: size default and rule (L215-240), margin to leverage (L727-748), `margin_available` (L850-853), equity <= 0 stop (L866-872), relative-size and insufficient-margin cancels (L966-977, L1005-1014), `margin` doc and default (L1167-1170, L1202): https://github.com/kernc/backtesting.py/blob/ca2e2611621e472542ba90f7243a1fa06a7d7108/backtesting/backtesting.py#L1005-L1014
22. QuantConnect, Buying power: https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/buying-power
23. LEAN `FutureMarginModel.cs`: https://github.com/QuantConnect/Lean/blob/f696c556828e9b3ea6695cb4ac41ff233ba5f430/Common/Securities/Future/FutureMarginModel.cs#L32-L68
24. LEAN `BrokerageTransactionHandler.cs` `HasSufficientBuyingPowerForOrders`: https://github.com/QuantConnect/Lean/blob/f696c556828e9b3ea6695cb4ac41ff233ba5f430/Engine/TransactionHandlers/BrokerageTransactionHandler.cs#L1215-L1260
