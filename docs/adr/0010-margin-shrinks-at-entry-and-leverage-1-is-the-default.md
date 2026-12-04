# Margin shrinks a trade once, at entry, and leverage 1 is the default

An asset's margin is checked once, when a trade enters, in every sizing mode. A trade that needs more margin than net equity is shrunk to the largest size equity can margin and marked Capped; only a size below `min_qty` is discarded. Nothing is checked while the trade is open, so there are no margin calls and no forced liquidation. A run with no sizing flag uses leverage 1, a position worth the account. The comparison with other engines and TradingView is in `docs/research/leverage.md`.

## Considered Options

- **Discarding an over-margin trade**: what backtrader, backtesting.py, NautilusTrader and LEAN do, and probably TradingView's emulator (unverified), but under risk sizing it drops exactly the tight-stop signals, so the strategy's R results would depend on the margin setting. Shrinking keeps the signal and changes only the money at stake, as the ORB Pine scripts do by hand.
- **Margin calls with partial liquidation, as TradingView simulates**: left out because it needs a new exit reason interleaved with stops and targets, and depends on TradingView choices its docs don't state: which intrabar price triggers it, its fill price, and its order against a stop on the same bar.
- **Risk 1 as the default**: rejected because it gives a tight stop unbounded leverage (a 4-tick MNQ stop at $10,000 buys 50 contracts, about 210×) and implies a risk rule the user never asked for.

## Consequences

- A Capped trade risks less than its sizing asks for, so dollar results differ from an uncapped run while R results do not, apart from the partial split and `min_qty` discards.
- A trade shrunk to the margin limit could be margin-called on its first adverse tick in TradingView, so a port with a margin can differ from Pine on exactly those trades.
- Net equity can still go to zero or below through a gap or costs; trading stops there instead of liquidating earlier.
- At leverage 1 one futures contract is often worth more than the account, so futures runs usually need `--quantity`, `--leverage` or a larger `--capital`.
