# The engine owns the bias and compares it by simulation

The bias is an engine feature (`--bias`), not a strategy filter: every strategy gets the same methods, read above its own high timeframe, and no strategy sees them. It doesn't filter the main result. Each bias row is its own simulation of the allowed signals, compared with a baseline of every signal that has a bias available. In split mode the engine, not the reader, names the selected bias from in-sample trades.

## Considered Options

- **Strategy-owned filters**: rejected for the reasons in ADR 0006, and because a comparison across strategies needs one rule.
- **Tagging the trades of one run and splitting them**: rejected although it costs almost nothing. With one open trade at a time, removing a signal lets a blocked one fill, so the tagged trades aren't what the filter would trade. On `ema50` MNQ 1h, 2023-2026, with a 4h EMA stack, the tagged with-bias trades made +0.125R (29 trades) and the real run -0.050R (288 trades).
- **The bias as a swept variant setting**: rejected because it multiplies variants and puts the extra trials into Tried and Selected.
- **Showing every out-of-sample result**: rejected because a reader would choose on them, and the out-of-sample period would stop being one.

## Consequences

- Each method and bias timeframe costs up to four simulations per variant (rows with the same signals share one), and each bias timeframe one more for its baseline when some signals have no bias available, so the bias is off unless asked for.
- Choosing among many rows can still pick a lucky one. Nothing tests that yet; permutation tests are separate work.
- The bias reads history before the loaded time period, so it doesn't depend on the period start.
