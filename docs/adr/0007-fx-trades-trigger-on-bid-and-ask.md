# FX trades trigger on bid and ask when costs are on

With `--with_costs`, FX buys trigger and fill on ask and sells on bid: a long enters on ask and exits on bid, a short enters on bid and exits on ask. Without costs everything stays on bid bars. Our FX bars behave like bid prices, dipping around 17:00 New York and then recovering (see `docs/research/cost_models.md` for how other engines use bid and ask). A short's stop on bid bars therefore fires too late, which no adjustment to the fill price can correct.

Indicators, R, target prices and position size still come from bid prices. FX data without ask prices is an error when costs are on.

## Considered Options

- **Fixed spread charged on each fill** (what the engine did): rejected because a round trip can cost the right total and still trigger short exits at the wrong price, and because a fixed value misses the wider spread in the daily break.
- **Spread schedule for the daily break**: rejected because the size of the widening would be a guess, and we found no engine that uses a clock-based schedule.
- **Fixed spread as a fallback for missing ask prices**: rejected because a run would silently mix two cost models.

## Consequences

- Gross removes each fill's spread, slippage, commission and financing from the same trades Net uses. Gross in a run with costs can differ from a run without costs, because short exits and long stop entries trigger at different times.
- A long's stop loses R plus the spread, because R is measured from the bid entry.
- Parity checks against TradingView run without costs.
