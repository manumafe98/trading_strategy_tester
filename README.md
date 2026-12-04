# trading_strategy_tester

Minimal Python backtesting runner.

Requires Python 3.11 or newer.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Checks

```bash
PY="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/Scripts/python.exe"
"$PY" -m pytest -q -n auto
```

`"$PY" -m pytest -q -m smoke` runs reference backtests on local `data/` and asserts their known results; it skips without the data.

## Run

`PY` is defined in Checks.

```bash
"$PY" -m tester_framework --strategies ema50 --asset MGC --high_timeframe 1h --time_period 60d --operation all --risk_reward_ratio 1 --risk 1 --capital 10000 --with_costs
```

Each normal run clears `results/` and `trades/` first, then writes a result bundle with `index.html`, paginated variant pages, and trade charts. Move or share the result folder as a unit. Use `--trade_html N` to limit charts per variant, or `--trade_html 0` to disable them. Omitting the flag writes every chart.

When `--operation all` is used, the console table has total, long, and short trade counts. For `long_only` or `short_only`, only total trades is shown. The results page shows total trades, and a variant page splits its outcomes into long and short.

Tick/point values, trading-session boundaries, annualization factors, and cost assumptions live in `config/assets.json`. Every configured asset must provide every supported timeframe's `bars_per_year`; there are no cross-market fallbacks.

Each asset's `costs` object states its spread, slippage per side, commission per side and financing, each in exactly one form. A missing cost, a cost with two units, or a negative or non-finite value fails at config load. The engine supports a spread in `points`, in `percent` or as `"bid_ask"`, slippage in `points` or `percent`, a commission in `cash_per_unit` or as `taker_percent` and `maker_percent`, and financing `"none"`, `"funding"` or a swap with `base_currency`, `quote_currency` and `annual_markup_percent`. A percentage is a percentage of that fill's price before spread and slippage (with `"bid_ask"`, its bid or ask price before slippage), written as a number of percent: 0.05 means 0.05%.

With `--with_costs`, every fill pays commission: where an asset has both rates, targets pay the maker rate and every other fill the taker rate. Entries, stops, session exits, roll exits and end exits also pay half the spread plus slippage; a target, filled as a limit order, pays neither, also when it is gapped. Each exit books the entry costs of the size it closes, at the entry price, and its own costs at its exit price. Net equity values an open trade with slippage, spread, both commissions and the financing accrued so far, as if it closed at the market at the taker rate. Each trade, and each of its exits, records `commission`, `spread`, `slippage` and `financing` in account currency; net PnL is gross PnL minus the four, which are 0 without `--with_costs`.

With `--with_costs`, an asset with financing pays or earns it from a schedule of events, each with a time and a long and a short rate as fractions of notional; the holder pays a positive rate and receives a negative one. An event applies to the size open at its time, so the entry must fill strictly before it and a partial exit reduces later charges. A close entry fills at its bar's close, and any other entry counts as filled at its bar's start. An exit inside a bar counts as happening at that bar's start: an event at the start applies and later ones in the bar don't. A session, roll or end exit, and net equity at a bar's close, include the events strictly before that close. The notional uses the open of the bar containing the event, or the last close before it when no bar contains it, on bid for a `"bid_ask"` asset. Each exit books the financing accrued by the size it closes, as a positive cost when paid. Financing is never in Gross.

With `"funding"`, longs pay the recorded rate and shorts receive it, reversed when negative, at each record of `data/<any folder>/<ASSET>/funding/*.csv` (`timestamp,rate`, with the rate as a fraction). A run with costs stops and names the UTC dates when the records don't cover its data: a step of more than 8 hours between records, or before the first or after the last one, counts as missing from 8 hours after its start. Intervals shorter than 8 hours are charged as recorded, but a record missing from them is not detected. The real charge uses the mark price, which the bar price approximates.

With a swap, every weekday 17:00 New York is an event, with three days' charge on Wednesday and one otherwise, holidays included. The yearly long charge is the quote currency's policy rate minus the base currency's plus the markup, and the short charge is the base rate minus the quote rate plus the markup, each in percent, divided by 365 and multiplied by the days. Rates come from the one CSV in `data/forex/rates/` (`date`, then a column in percent per year for each currency), using the latest row on or before the event's New York date. A run with costs stops and names the New York dates when an event inside its data falls before the first row or after the last one, or its row has no rate for one of the two currencies. Swap is an estimate from policy rates, not a broker's history.

An asset with spread `"bid_ask"` trades on the bid and ask prices in its CSV when costs are on (see Bid and ask under Execution Model). Its fills pay no half spread: the spread each trade records is the real one at its fills, and slippage is added on top for market and stop fills. Its data must have `ask_open`, `ask_high`, `ask_low` and `ask_close`, none of them below its bid price, or the run stops.

Futures commission per side is $0.75 for MNQ and MES and $1.15 for MGC, rounded averages of published all-in fees from three firms; their spread and slippage per side are one tick each.

`EURUSD` and `GBPUSD` trade on bid and ask, with 0.2 pip slippage per side, $0.00005 commission per unit and side ($5 per 100,000 units, a midpoint between two brokers) and a swap with a 1% markup. Their slippage is an assumption. About 2% of their asks, mostly from February to July 2023, are estimated from the typical HistData spread, which has no spikes; the Estimated Ask Trades column counts the trades that used one. The bid CSVs run from 2019-05-05 to 2026-06-17 and the policy rates from 2019-05-01 to 2026-06-30.

`BTCUSDT` pays a 0.10-point spread, 0.01% slippage per side, and 0.05% taker and 0.02% maker commission; its spread and slippage are assumptions. Its financing is `"funding"`, so a run with costs needs its funding file and stops where the records do not cover its data: they run from 2020-01-01 to 2026-10-31.

Every run reads one CSV per asset from `data/<any folder>/<ASSET>/*.csv` in the checkout, or under the folder the `TESTER_DATA_DIR` environment variable names, such as the main checkout's `data/` from a linked worktree.

`BTCUSDT` is the Binance USDS-M perpetual and needs its own price file, and a run that includes it stops without one; the old `BTCUSD` spot file is not read. Results treat 1 USDT as 1 USD. Its tick size is 0.10 for the whole period, although Binance prices were quoted to 0.01 until 15 February 2022.

## Data Preparation

`tools/prepare_data.py` turns raw downloads into the files a run reads, one step per dataset. Downloading is separate, so preparing works offline. Every step:

- prints a report, also when it fails;
- writes one file under `--staging`, in the folders it belongs to below the data folder, and only when validation passes;
- never overwrites or deletes a file, and exits with a non-zero status on failure or when the output already exists. A `.partial` file is left by an interrupted write; remove it before running the step again.

Moving a staged file into the data folder is done by hand.

```text
crypto/BTCUSDT/<one price CSV>
crypto/BTCUSDT/funding/<one funding CSV>
crypto/Binance/            raw zips and checksums
forex/rates/<one policy-rate CSV>
forex/rates/raw/           raw BIS and ECB downloads
forex/<PAIR>/<one bid and ask CSV>
forex/old_bid/             older bid CSVs that the bid and ask CSVs are built from
forex/HistData/            raw monthly HistData tick zips
```

Binance BTCUSDT prices come from the monthly USDS-M perpetual 1-minute zips on `data.binance.vision`. Download each with its checksum:

```bash
RAW=/path/to/data/crypto/Binance
BASE=https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m
mkdir -p "$RAW"
for month in {2020..2025}-{01..12} 2026-{01..10}; do
  for file in "BTCUSDT-1m-$month.zip" "BTCUSDT-1m-$month.zip.CHECKSUM"; do
    [ -e "$RAW/$file" ] || curl -fsS -o "$RAW/$file" "$BASE/$file"
  done
done
"$PY" tools/prepare_data.py btcusdt_prices --raw "$RAW" --staging /path/to/staging
```

The step reads every `BTCUSDT-1m-YYYY-MM.zip` in `--raw`, with or without a header row. Each zip must match its `.CHECKSUM` file, and every `open_time` must be a whole minute inside its file's month when read as milliseconds. Duplicate, unsorted or invalid rows fail. Minutes missing between the start of the first month and the end of the last fail unless `--accept_dates 2020-02-10,2020-02-11` lists every UTC date they fall on; the report lists each gap. Zero-volume rows are kept and counted.

Funding rates come from the monthly funding zips of the same site, downloaded into the same folder:

```bash
BASE=https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT
for month in {2020..2025}-{01..12} 2026-{01..10}; do
  for file in "BTCUSDT-fundingRate-$month.zip" "BTCUSDT-fundingRate-$month.zip.CHECKSUM"; do
    [ -e "$RAW/$file" ] || curl -fsS -o "$RAW/$file" "$BASE/$file"
  done
done
"$PY" tools/prepare_data.py btcusdt_funding --raw "$RAW" --staging /path/to/staging
```

All 82 funding files from 2020-01 to 2026-10 have the header `calc_time,funding_interval_hours,last_funding_rate`. `calc_time` is in milliseconds, and 3363 of the 7488 records are less than 100 ms past a whole minute. The step writes `timestamp,rate` with one row per record: a time past a whole minute is rounded down to it, and a whole-minute time is kept even when it is off the 8-hour schedule. `rate` is the recorded fraction, so 0.0001 is 0.01%. `funding_interval_hours` is checked to be a number but not used; intervals come from the records. Checksum, month, duplicate and order rules match the price step, applied to the rounded times, and a rate that is not a finite number fails. The report lists every step longer than 8 hours between records, which does not fail the run. The price loader ignores the `funding` folder.

Policy rates, for estimating swap, are written as `date,USD,EUR,GBP` in percent per year with one row per calendar day:

```bash
RAW=/path/to/data/forex/rates/raw
mkdir -p "$RAW"
curl -fsS -o "$RAW/bis_policy_rates.csv" "https://stats.bis.org/api/v1/data/WS_CBPOL/D.US+GB?startPeriod=2019-05-01&endPeriod=2026-06-30&format=csv"
curl -fsS -o "$RAW/ecb_deposit_rate.csv" "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV?startPeriod=2019-05-01&endPeriod=2026-06-30&format=csvdata"
"$PY" tools/prepare_data.py policy_rates --raw "$RAW" --staging /path/to/staging --start 2019-05-01 --end 2026-06-30
```

If Git Bash's `curl` rejects the ECB certificate, use `/c/Windows/System32/curl.exe`, which verifies it against the Windows certificate store.

The step fills weekends and holidays forward and never backward. A currency fails without a rate on or before `--start`, with more than ten days between two rates in the range, or when its last rate is more than ten days before `--end`. Duplicate dates and values that are not numbers fail.

| Currency | Rate | Source | Terms |
|---|---|---|---|
| USD | Middle of the Federal Reserve target range | BIS, [Central bank policy rates](https://data.bis.org/topics/CBPOL) (`WS_CBPOL`, `D.US`), from the Federal Reserve | [BIS terms](https://data.bis.org/help/legal): cite the BIS as the source |
| GBP | Bank of England official bank rate | BIS, same dataset (`D.GB`), from the Bank of England | as above |
| EUR | ECB deposit facility rate | ECB Data Portal, [`FM.D.U2.EUR.4F.KR.DFR.LEV`](https://data.ecb.europa.eu/data/datasets/FM/FM.D.U2.EUR.4F.KR.DFR.LEV) | [ECB terms](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html): cite the ECB as the source and state modifications |

The EUR rate is not the BIS euro series, which is the main refinancing rate before September 2024. The EUR series was confirmed to have a value for every calendar day from 2019-05-01 to 2026-06-30, so it needs no forward fill in that range. The only changes made to the sources are the choice of series and the forward fill.

FX prices are an older bid CSV with ask prices added from HistData ticks:

- The bid CSV, 1-minute rows of `timestamp,open,high,low,close,volume` in ISO UTC.
- [HistData](https://www.histdata.com/download-free-forex-data/?/ascii/tick-data-quotes) monthly "ASCII / Tick Data Quotes" zips, one per pair and month in one folder, named like `HISTDATA_COM_ASCII_EURUSD_T201906.zip`. Each holds `DAT_ASCII_EURUSD_T_201906.csv`, with rows of `YYYYMMDD HHMMSSmmm,bid,ask,0` and no header, and a text status file that the step does not read.

```bash
FOREX=/path/to/data/forex
for pair in EURUSD GBPUSD; do
  "$PY" tools/prepare_data.py fx_prices --pair "$pair" --raw "$FOREX/HistData" --staging /path/to/staging --old "$FOREX/old_bid/$pair-2019-05-05-2026-06-17-OHLC-1M.csv"
done
```

The step writes `timestamp,open,high,low,close,volume,ask_open,ask_high,ask_low,ask_close,ask_source` with one row for every row of the bid CSV whose volume is above zero. Bid prices and `volume` are copied unchanged, so `volume` means what it means in the bid CSV, not a tick count. Each minute's ask is the first of:

1. `histdata`: the HistData ask bar, when the HistData bid bar of the minute equals the bid CSV on all four prices.
2. `typical`: the bid plus the typical HistData spread.

`ask_source` records the choice; the engine uses it only to count Estimated Ask Trades (see Metrics). Strategies see only the bid columns, and the engine reads ask only with costs on and spread `"bid_ask"`. A row with a blank ask price, an invalid ask range or an ask price below its bid price fails to load.

HistData:

- A month missing between the first and last zip, an unreadable zip, a wrong file name inside, a wrong column count, an unreadable tick and a tick outside the month of its zip fail. Months are in file time.
- Ticks are sorted by time, those with equal times staying in file order, and exact duplicate rows are dropped. Both counts are reported per month.
- HistData documents its times as EST without daylight saving. The files instead follow European daylight saving: 5 hours behind UTC in winter and 4 in summer. The step therefore takes the hours from the bid CSV, whose zero-volume rows it ignores. Each file day gets the only whole number of hours at which more than half of its minutes inside the bid CSV's range match it on all four bid prices. A day with none or several is ambiguous and fails. The report gives the hours and the days they change.
- Ticks outside the bid CSV's range, its first to last row with zero-volume rows included, are dropped and counted. A day without certain hours is placed, only to judge it, at the hours of the nearest days before and after it: it is dropped when it lies outside the range. Inside the range, a day the bid CSV has no minutes for fails unless `--accept_dates` lists every UTC date it touches; its ticks are then dropped and counted.
- A month fails when fewer than 99.9% of the minutes it shares with the bid CSV match on all four bid prices. Minutes on one side only are counted and do not fail. Bid CSV minutes outside the months of the zips are counted apart.

Typical spread:

- A minute's spread is the mean of ask minus bid at the open, high, low and close, in points of 0.00001. The typical spread is the median over the `histdata` minutes of one New York calendar month and 15-minute New York slot. With fewer than 30 minutes there, it is the slot's median over all months; with fewer than 30 there too, it is the median of all minutes.
- It is added to all four bid prices, never narrower than one point, the smallest spread in the sampled HistData ticks, and rounded to 0.00001. It has no spikes, so an estimated ask is too low in fast markets.
- A held-out test hides one in ten of the UTC hours whose rows are all `histdata`, with a fixed seed, and leaves them out of every median. The report gives the median, 95%, 99% and mean error of the estimated ask in pips, for normal hours and for the daily break (16:45-18:15 New York).
- Exness yearly ticks were tried as a second source and dropped: scaled to HistData's level, their ask had a larger mean and 99% held-out error than the typical spread on both pairs.

The output:

- The report gives the minutes per ask source in all, per UTC year and per UTC month, and lists stretches of 30 or more rows without `histdata`, with no `histdata` row in between.
- A gap of more than 60 missing minutes inside the FX week (Sunday 17:00 to Friday 17:00 New York, so a weekend only joins the minutes around it) fails unless it lies within the daily break or `--accept_dates` lists every UTC date its missing minutes fall on. All such gaps are reported. Minutes missing before the first or after the last row are not gaps; check the reported range.
- Ask below bid at an open, high, low or close fails, and so do duplicate, unsorted or invalid rows.

## Command Examples

Multiple values are comma-separated, without spaces:

```bash
"$PY" -m tester_framework --strategies ema50 --asset MGC,MNQ --high_timeframe 1h,30m --risk_reward_ratio 1,2 --risk 1
"$PY" -m tester_framework --strategies orb_candle,orb_fvg,orb_combined --asset MNQ --high_timeframe 5m --sessions ny=09:30-12:00 --risk_reward_ratio 2 --with_costs --risk 1
```

`--strategies` accepts a comma-separated list of strategy modules. Each strategy runs independently with its own signal generation; the console table has a `Strategy` column for side-by-side comparison, and the results page names each variant in one Variant column that links to its variant page. The results table scrolls inside its own box, with its header and the Variant column fixed and the sideways scrollbar on top. Click a header to sort by it: highest first, except Max DD and the rank columns, and a second click reverses. The Columns switch above the table starts on All; Essential hides every column but Variant, Selected, IS Rank, Trades, Win Rate, Expectancy R, Return, Max DD, Return / DD, OOS Trades, OOS Return, OOS Return / DD and OOS Rank, and keeps the row order. Empty and `N/A` values sort last, as do the statistics of a variant without trades and the out-of-sample statistics of a variant without `OOS Trades`. Menus above the table filter the variants and work together with sorting: strategy, asset, high and low timeframe, session window, RR, exit mode, stop distance limits, sizing, Selected, and each strategy parameter that differs between variants. A menu appears only when it has at least two values. `None` matches the variants without stop distance limits, or whose strategy lacks the parameter. Each asset/timeframe/RR/exit/strategy variant runs in parallel up to the machine's logical CPU count. Use `--workers 1` for a sequential comparison or a smaller positive value to limit CPU usage. The command prints total elapsed time after writing the result report.

For quick diagnostic samples, `--max_trades N` stops each variant after its first N closed trades and records the cap in the result report. These truncated metrics are not a substitute for a full strategy study. `--trade_html N` keeps the full backtest but writes only the first N trade charts per variant; `--trade_html 0` keeps the result report and trade ledger without chart files.

```bash
"$PY" -m tester_framework --strategies orb_candle,orb_fvg,orb_combined --asset MNQ --high_timeframe 5m --sessions ny=09:30-12:00 --time_period 5d --max_trades 3 --trade_html 0 --workers 1 --risk 1
```

Use all configured assets by omitting `--asset`; use the default timeframe list by omitting `--high_timeframe`:

```bash
"$PY" -m tester_framework --strategies ema50 --risk_reward_ratio 1 --risk 1
"$PY" -m tester_framework --strategies ema50 --risk_reward_ratio 2 --exit_mode trailing --risk 1
"$PY" -m tester_framework --strategies ema50 --risk_reward_ratio 2,3 --exit_mode fixed,partial --risk 1
"$PY" -m tester_framework --strategies ema50 --risk_reward_ratio 1,2,3 --exit_mode all --risk 1
```

`--exit_mode all` runs fixed, trailing, and partial variants independently. Partial mode splits the position across whole-R targets and the configured final target; for example, 2.5R exits equal tranches at 1R and 2.5R. Partial mode is skipped below 2R, and trailing mode is skipped at or below 1R where it would duplicate fixed behavior.

Long-only or short-only runs hide the console table's long/short split columns because the operation already explains the side:

```bash
"$PY" -m tester_framework --strategies ema50 --asset MGC --operation long_only --risk 1
"$PY" -m tester_framework --strategies ema50 --asset MGC --operation short_only --risk 1
```

A run sizes its trades in one sizing mode, set by its flag. Each flag takes a global value, case-insensitive `ASSET=` tags, or both; an untagged asset takes the global value, or 1 in risk and leverage mode:

```bash
"$PY" -m tester_framework --strategies ema50 --asset MGC,MNQ --risk 1
"$PY" -m tester_framework --strategies ema50 --asset MGC,MNQ --risk MGC=1,MNQ=0.5
"$PY" -m tester_framework --strategies ema50 --asset MGC,EURUSD --leverage 2,EURUSD=10
"$PY" -m tester_framework --strategies ema50 --asset MNQ,EURUSD --quantity MNQ=1,EURUSD=10000
```

- `--risk P` sizes each trade so that its stop loses `P`% of net equity: `equity × P / 100 / (R × point_value)`.
- `--leverage L` sizes each trade so that its position is worth `L ×` net equity: `equity × L / (raw fill price × point_value)`. The loss at the stop is `L ×` the stop distance in percent. `L` may be below 1.
- `--quantity N` trades `N` in the asset's own unit (contracts, FX units, BTC) on every trade, whatever the equity. The loss at the stop is `R × N × point_value`. Every asset in the run needs a value, from a tag or the global one, and `N` must be at least the asset's `min_qty` and a multiple of its `qty_step` within a 1e-9 relative tolerance.

With no sizing flag a run uses leverage 1: a position worth the account. Passing two or more sizing flags fails before data loads, as does a zero, negative or non-finite value, a tag naming an asset that isn't in the run, or a quantity that breaks the rules above; a flag given as an empty string counts as given. Net equity is the realised net equity at the fill, so risk and leverage sizes compound with wins and losses. Their size is rounded down to `qty_step`; a size below `min_qty` discards the signal and counts it in `Discarded`, and a variant with such discards prints one console warning naming the variant, with its sizing, and the count. It suggests `--leverage` or `--capital`, and `--quantity` too for an asset whose `min_qty` is a whole unit; when the margin check shrank every such signal below `min_qty`, it suggests only `--capital`. Futures need care in leverage mode: one MNQ contract is worth about $42k, so at $10k and leverage 1 every MNQ signal is discarded, and `--quantity MNQ=1` is the usual fix. The variant label names the sizing (`Risk 1%`, `Leverage 2x`, `Quantity 1`), the results page shows it with each variant, or above the table when every variant has the same, with a Sizing filter, and the run notes list the flag's value. R is still measured from entry to stop in every mode; costs are recorded separately on each trade and can make the net loss exceed the risk percentage. Only one position can be open per asset/timeframe, so overlapping signals are discarded.

Every asset in `config/assets.json` must define `min_risk_ticks` (4 for MNQ, MES and MGC; 1 for EURUSD, GBPUSD and BTCUSDT); a missing value fails at config load. For every strategy, a signal whose entry-to-stop distance, after the stop is rounded to the tick, is below `min_risk_ticks` × tick size is discarded and counted in `Discarded`. A distance exactly at the minimum is traded. This stops one-tick stops from producing huge positions and absurd R.

An asset in `config/assets.json` may declare a margin, as a percent of position value, `"margin": {"percent": 3.33}` (more than 0, at most 100), or as cash per unit in the account currency, `"margin": {"per_unit": 1800}` (more than 0). Anything else, both keys, no key, an unknown key or a bad number, fails at config load naming the asset. No asset declares one yet, and an asset without a margin gets no check. At entry the margin a size needs is size × raw fill price × `point_value` × percent / 100, or size × `per_unit`. When the size, rounded down to `qty_step`, needs more margin than net equity at the fill, it shrinks to the largest multiple of `qty_step` whose margin fits, and the trade is Capped. A size that shrinks below `min_qty` is discarded and counted in `Discarded`, and is not Capped. Partial mode splits the final size. There are no margin calls: the check runs once, at entry ([ADR 0010](docs/adr/0010-margin-shrinks-at-entry-and-leverage-1-is-the-default.md); background in [`docs/research/leverage.md`](docs/research/leverage.md)). A `Capped` column after `Discarded` in the console, and after `Trades` on the results page (outside Essential), counts the Capped trades, in sample with a split, like `Trades`. Each trade records its leverage used, final size × raw fill price × `point_value` ÷ net equity at the fill, and the variant page's trade table shows it to two decimals beside a Capped mark.

`--stop_distance` sets stop distance limits for any strategy: the smallest and largest R a variant accepts. It takes a comma list of ranges with the unit written on each one, and each range runs as its own variant next to RR and exit mode:

```bash
"$PY" -m tester_framework --strategies orb_candle --asset MGC --sessions ny --stop_distance 0.1-0.5%,0.2-0.6% --risk 1
"$PY" -m tester_framework --strategies ema50 --asset EURUSD --stop_distance 5-20pips
"$PY" -m tester_framework --strategies ema50 --asset MGC --stop_distance 0.2%+,0-0.5% --risk 1
"$PY" -m tester_framework --strategies ema50 --asset MGC,EURUSD,MNQ --stop_distance MGC=0.1-0.5%,MGC=0.2-0.6%,EURUSD=5-20pips,0.1-0.4% --risk 1
```

Any value can carry a case-insensitive `ASSET=` tag, so each asset gets its own ranges and units. An asset runs the values tagged for it; with none tagged for it, the untagged values; with neither, one variant with no limits and a blank `Stop Distance`. In the last example MGC runs two ranges, EURUSD one, and MNQ `0.1-0.4%`. A tag naming an asset that isn't in the run fails before data loads, as with `--risk`.

A range is `<min>-<max><unit>`, or `<min><unit>+` for a minimum only; write a maximum only with a zero minimum, as in `0-0.5%`. The unit is `%`, a percentage of the fill price, or `pips`, which uses the asset's `pip_size` and falls back to `tick_size`. Bounds are non-negative numbers with the minimum no larger than the maximum; a malformed range, a missing unit, a negative bound or a minimum above the maximum fails before data loads, with a message naming `--stop_distance`. A range listed twice for an asset runs once. The engine measures R from the raw fill price, before spread and slippage, to the stop after it is rounded to the tick grid: the next bar's open for a next-open entry, the given close for a close entry, and the level, or the bar's open when it opens beyond the level, for a stop entry (with costs and spread `"bid_ask"`, the bid at that point). Both bounds are inclusive with a 1e-8 tolerance in the range's unit. A signal whose R is outside the limits is discarded and counted in `Discarded`; `min_risk_ticks` still applies on its own. The strategy's signals are generated once and shared across the ranges, and each range counts as a variant towards `--max_variants`, summed per asset with that asset's own number of ranges. The limits show in the variant label, the variant page title and trade chart names, the run notes, and a `Stop Distance` console column that is hidden when no variant sets limits; the results page shows them with each variant, or above the table when every variant has the same. Without the flag there are no limits. See `docs/adr/0006-engine-owned-stop-distance-limits.md`.

`--sessions` filters entries by session windows, which are named local time ranges, for any strategy. The values and their hours are:

- `sydney`: 07:00-16:00 Australia/Sydney, following Australian daylight saving.
- `asia`: 09:00-15:00 Asia/Tokyo.
- `london`: 08:00-16:30 Europe/London.
- `ny`: 09:30-16:00 America/New_York.
- `ny_bank`: 08:00-17:00 America/New_York, for a true New York bank close.
- `full`: the whole day, 18:15 to 18:15 the next day in America/New_York. It works for every strategy, so `--sessions ny,full` compares a regional window with the whole day. It does not skip the daily break.
- `no_break`: 18:15 to 16:45 the next day in America/New_York, 22.5 hours that skip the daily break (16:45-18:15 New York time).
- `regions`: runs `sydney`, `asia`, `london` and `ny` as separate variants. It replaces `all`, which now fails with a message naming `regions`. It takes no custom range, and it leaves out `ny_bank`, `full` and `no_break`, which overlap the regional windows and must be named.

Omit `--sessions`, or use `--sessions none` on its own, to keep the unfiltered framework behavior. ORB strategies require a real `--sessions` value.

`full` and `no_break` are anchored to New York time, so their edges stay at 16:45 and 18:15 New York through daylight saving changes, matching the daily break. Signals are filtered by their bar's start, so without `--session_exit` an entry from the last bar of a `no_break` window can fill at 16:45, inside the break; `--session_exit` discards such fills. With `--session_exit`, `no_break` trades close at the close of the last bar starting before 16:45 New York, and `full` trades at the close of the last bar starting before 18:15 New York.

A window may cross midnight. Its window day is the day its start falls on, so a bar after midnight belongs to the window that began the evening before. ORB opening ranges and `--session_exit` group bars by window day.

A subrange, `name=HH:MM-HH:MM`, is measured from the preset's start and must lie inside the preset. `no_break=22:00-03:00` is accepted because it lies inside `no_break`. `no_break=17:30-20:00` is rejected because it starts in the daily break, and the message names the preset's range, 18:15-16:45. A subrange can cross midnight only when its preset does, so `ny=22:00-03:00` is rejected, and a subrange whose start equals its end is rejected too.

`--session_exit` (off by default) closes a trade still open at the end of its variant's session window at the close of the last execution bar that starts inside the window, with exit reason `session`. It applies to every exit mode and closes whatever position remains after partial targets. The window end is exclusive, matching the session filter, and DST follows the window's timezone. If bars are missing at the window end, the exit happens on the last in-window bar present. Costs apply as for any exit. With the flag on, a signal whose fill would land outside the window, or a close entry on the window's last bar, is discarded; a trade still open when the data ends inside a window takes an end exit, as below. The flag requires `--sessions` with a session window and is rejected without it or with `--sessions none`. For example: `--sessions ny_bank=09:30-17:00 --session_exit`.

`--target_fill` sets the target fill. The default `tick_through` fills a target only when price trades at least one tick beyond it, and a bar that opens beyond the target fills at the target price, never better. `touch` fills a target when price reaches it and fills a gap at the open, as TradingView does. Both apply to every target, including partial targets (see `docs/adr/0001-tick-through-targets-by-default.md`).

`--intrabar` sets the intrabar rule. The default `path` follows the TradingView path described under Execution Model. `stop_first` exits at the stop on any bar that can reach both the stop and the next target, whatever its open; a bar that can reach only one of them still follows the path. A target gap at the open is filled before this rule applies, so it still fills the target. The result header (console and results page) shows either flag when it is not the default. `--target_fill touch --intrabar path` reproduces TradingView's fills.

`--days` and `--months` filter actual filled entries by the normalized data timestamp. Values are case-insensitive full names or three-letter abbreviations, for example `--days monday,wed --months january,sep`. Omit either flag to allow every weekday or month; when both are present, an entry must match both.

`--time_period` accepts rolling periods such as `60d`, `6mo`, and `1y`, plus `max`. A single calendar year such as `2021` selects that full year, and `2020-2021` selects both years inclusively.

## Execution Model

Historical OHLC bars do not reveal their intrabar price order. The runner uses the same deterministic heuristic documented by TradingView's broker emulator:

- If the open is closer to the high, the path is open → high → low → close.
- If the open is closer to the low, the path is open → low → high → close.
- Equal-distance bars take the stop-first path.
- Stops crossed by an overnight/session gap fill at the current bar's open. Targets do too with `--target_fill touch`; by default a target gap fills at the target price.
- With `--intrabar stop_first`, a bar that can reach both the stop and the next target exits at the stop instead of following the path.

A signal with a `stop_entry` price is a stop entry, like a resting stop order that lives for its own bar. Its `time` must be a bar's start. A long fills at `max(open, stop_entry)` once the bar's high reaches the level, a short at `min(open, stop_entry)` once the low does; spread and slippage apply as for any entry. A bar that never reaches the level discards the signal, and so does a stop on the wrong side of the level (a long needs `stop < stop_entry`, a short `stop > stop_entry`). The rest of the fill bar is then checked for the stop and targets. A bar that opens beyond the level fills at the open and follows its whole path. Otherwise the fill is the first point on the path that reaches the level, and the remainder is the rest of that leg from the fill price plus every later leg: on an open → high → low → close bar a long fills on the open → high leg and continues fill → high → low → close, a short fills on the high → low leg and continues fill → low → close. Prices before the fill never trigger an exit. `--intrabar stop_first` looks only at the remainder's extremes, and a trailing stop starts tracking from the fill price. The fill time used for duration, the session window and the roll checks is the bar's start, as for a next-open entry. The level must be knowable before the bar opens, i.e. computed only from earlier bars; the engine cannot check this. A signal that sets both `entry` and `stop_entry` is an error.

### Bid and ask

With `--with_costs` and spread `"bid_ask"`, a long enters on ask and exits on bid, and a short enters on bid and exits on ask. This holds for close, next-open and stop entries, stops, targets, trailing and partial exits, gaps, and session, roll and end exits; target fill and intrabar rules apply to the exit side's prices (see `docs/adr/0007-fx-trades-trigger-on-bid-and-ask.md`).

- Inside a bar both sides follow the bid bar's path order, each through its own open, high, low and close. When one side reaches a level partway along a leg, the other side is taken at the same fraction of its own leg.
- R, targets, size and stop distance limits use the bid at the fill: the open, the given price of a close entry, whose ask is that price plus its bar's closing spread, or for a stop entry the bid where its entry side fills.
- A stop entry triggers on ask for a long and on bid for a short. A long's raw entry is the bid at the point where ask reached the level, and the exit side continues from the same fraction of the leg. When the entry side opens beyond the level, both sides fill at their open.
- A trailing stop follows the exit side: a short's activates once ask is 1R below the raw entry and stays 0.5R above ask.
- A short whose stop is at or below ask at the fill is discarded and counted in `Discarded`.
- Gross uses the bid at the same point as each fill, so it excludes spread. A target gap filled at its target price takes the spread at that bar's open.
- MFE R and giveback R are measured on bid, including the bid at the exit.
- Net equity values an open trade at the exit side's close.

Without costs the engine uses bid only.

### Rounding and continuous series

Stops, targets, and trailing stops are rounded conservatively to the asset's tick size. Trailing mode activates after 1R of favorable movement and stays 0.5R behind the favorable extreme. Partial targets and trailing changes are applied in path order.

Local futures CSVs containing multiple expiries are converted to an unadjusted continuous series. Each trading session uses the highest-volume available contract according to the previous observed session's total-volume ranking. Local daily OHLCV is grouped by the configured market session rather than UTC midnight.

The series is not back-adjusted, so prices match TradingView's default continuous chart, and the price difference between contracts shows as a jump at each roll: the first bar of a market session whose contract differs from the previous bar's (see `docs/adr/0002-roll-exit-not-back-adjustment.md`). A trade still open on the last bar before a roll closes at that bar's close with exit reason `roll`; costs apply as for any exit. Three kinds of signal are discarded and counted in `Discarded`. The first is one that fills less than 60 minutes before the last bar before the roll starts, where a next-open entry and a stop entry fill at their fill bar's start and a close entry at its signal bar's close: the 60 minutes are measured from that last pre-roll bar, not from the roll bar, so the CME daily break between them does not count towards them. On a regular bar grid this is a fill in the last 60 minutes of trading, measured to that bar's close. The second is a signal produced before a roll whose fill would land on or after the roll bar, whatever the bar spacing, because its stop is in the old contract's prices. The third is a stop entry on the roll bar itself, because its level comes from old-contract bars. Indicators still see the jump, and the chosen contract reaches strategies as a numeric `contract` column. Roll handling needs a CSV with a `symbol` column.

## Metrics

- **Sharpe Ratio** is the Daily Sharpe, using a 0% risk-free rate: one point per market session in the loaded period, including market sessions without trades. Each point is the return of the equity (net for the Net value, gross for the Gross value) from one market session's close to the next, starting from the initial capital, with open trades marked at the close. It is annualized with the asset's `bars_per_year["1d"]` (252 for futures; the configured value for crypto and forex), so the same trades give the same Sharpe on any low timeframe. A period needs at least two market sessions for a Sharpe.
- **Return**, **Max DD**, and **Return / DD** use the bar-level equity curve.
- **Profit Factor** is the P&L of the winning trades over the absolute P&L of the losing trades, in account currency (net for the Net value, gross for the Gross value). It is per trade: each trade counts once, with the P&L of all its fills, so it doesn't compare with per-bar figures such as Return / DD or a profit factor computed from bar returns. Without losing trades it is `N/A`. It follows Return / DD in the console and on the results page, outside Essential.
- **MFE R** is the position-weighted peak trade value: banked partial fills plus the remaining position's favorable value.
- **Giveback R** is favorable peak profit not retained at exit; straight losses that were never profitable have zero giveback.
- **Break-even Cost Multiplier**, shown only with `--with_costs`, is how far the scaled costs could rise before average net R reaches zero: `1 + mean net R / mean scaled cost R`. A trade's cost R is the cost divided by its initial risk value (risk points x size x point value). Scaled cost is spread plus slippage, or slippage only with a `"bid_ask"` spread, because scaling a real spread could change which trades trigger; commission and financing stay fixed. At `1.50x`, scaled costs 50% higher would bring average net R to zero. Below `1x` the variant already loses on average, and a negative value means it would lose even with no scaled cost. With no trades or no scaled cost it is `N/A`, and empty on the results page. With a split it uses the in-sample trades, like the other trade statistics. Its limits: it describes the variant's own trades at an average net R of zero, not compounded return; each trade counts equally, whatever its size; it doesn't retest, so fills, exits and sizes stay those of 1x costs; and assets with a `"bid_ask"` spread are not comparable with the others, because less of their cost is scaled. It adds no variants and is never used for ranking or selection.
- **Estimated Ask Trades** (headed Estimated Ask on the results page), shown only with `--with_costs` when an asset with a `"bid_ask"` spread has an `ask_source` column, counts the trades whose entry or any exit fell on a low timeframe bar holding at least one minute whose `ask_source` is not `histdata`. It shows how much a result leans on estimated spreads. With a split it uses the in-sample trades. Other assets in the same run show `N/A`, or an empty cell on the results page.

A variant page is titled with its full variant, every strategy parameter included. Its header has one box per period, with the in-sample one as the main box in split mode, and one "Whole period" box otherwise. A box shows expectancy, trades, W / BE / L and the results page's return, max DD and return / DD. With `--with_costs` these are net, beside gross expectancy. In split mode the header also shows Selected, IS Rank and OOS Rank, and a note when there are spanning trades.

The statistics tables of a variant page show the in-sample and out-of-sample periods in split mode, and the whole period otherwise. A trade counts in the period of its entry bar. With `--with_costs` their R values, outcomes and win rates are net; Outcomes adds gross expectancy, and MFE and giveback stay gross and are labelled so. Strategy metrics cover the whole period.

The trade table of a variant page scrolls inside its own box, with its header and the Entry UTC column fixed and the sideways scrollbar on top, and holds 1,000 trades per page. With `--with_costs` a trade shows its net outcome and net and gross realized R, and its exit path, MFE and giveback are labelled gross.

Undefined Sharpe, Return/DD and Profit Factor values display as `N/A`. With `--with_costs`, the outcome and financial columns of the console table show Gross / Net pairs. The results page shows their Net values, and the Costs switch above its table changes them to Gross or to Both, as Gross / Net. Sorting and colours follow the value shown, and sorting uses Net under Both. A missing half of a pair is empty. Without costs there is no switch.

### Out-of-sample split

`--oos_start YYYY-MM-DD` or `--oos_fraction F` (one of them, `0 < F < 1`) cuts the loaded `--time_period` into an in-sample period and an out-of-sample period. The cutoff is the first bar of a market session, in the asset's session timezone: the first market session starting on or after the date, or the bar at `ceil((1 - F) x bars)` moved forward to the next market session start. It is computed per asset and low timeframe, and the result header lists both date ranges. Each variant is still backtested once over the whole period, with no capital reset at the cutoff; its equity curve is then split so the out-of-sample period starts from the equity at the close of the last in-sample bar. Trades belong to the period of their entry bar. The usual trade-count and financial columns describe the in-sample period, followed by `OOS Trades`, `OOS Return`, `OOS Max DD`, `OOS Sharpe` (the Daily Sharpe of the out-of-sample market sessions; the in-sample `Sharpe Ratio` uses only in-sample ones, and the cutoff keeps every market session in one period), `OOS Return / DD`, `OOS Profit Factor` (of the trades entered out of sample) and `Spanning` (trades entered in sample that exit at or after the cutoff; their P&L lands in the out-of-sample curve). `Discarded` is the exception: it stays a whole-period count, not an in-sample one. `--max_trades` cannot be combined with a split.

In split mode the variants of each strategy and asset are ranked on an in-sample metric, `--select_by return_dd|sharpe|return|profit_factor` (default `return_dd`), using Net values with `--with_costs` and Gross without. Ranking uses the unrounded values, so two variants that show the same value can rank apart; the table still shows them rounded. Higher is better, a missing (N/A) value ranks last, and equal values keep the table order: in-sample Return, highest first and unrounded, then the run configuration order, so the order in which workers finish never decides. Without a split, the variants of each strategy and asset are in that order: Return, highest first and unrounded, then the run configuration order. A variant needs at least `--min_trades N` (default 30) in-sample trades to rank with the others; out-of-sample trades never count. Variants below that trade floor rank after every one that reaches it, among themselves by the same metric, and are never `Selected`. The top `--select_top N` (default 5) of the variants that reach the floor are marked `Selected`, so fewer are Selected when fewer reach it, the table sorts by `IS Rank` within each strategy and asset, and `OOS Rank` ranks the same metric on the out-of-sample period, with no floor. Variants below the floor still count in Tried and the out-of-sample figures. The results header, console and page, names the metric, `--select_top` and the floor. `WFE` is the out-of-sample annualized return divided by the in-sample annualized return, as a percentage, where annualized return is `(1 + Return) ^ (bars_per_year / bars in the period) - 1` for the low timeframe; it is blank when the in-sample annualized return is zero or negative. `--select_by` and `--select_top` require `--oos_start` or `--oos_fraction`; `--min_trades` requires one of them or `--bias`.

The result header (console and results page) also shows, for each strategy and asset, how the whole population of variants did out of sample, so the selected variants can be judged against it. `Tried` is the number of variants. `OOS profitable` is the share of variants with an OOS Return above 0. `Equal-weight OOS` is the out-of-sample return of the average of every variant's out-of-sample equity curve, each first rescaled to start at 1, which equals the mean OOS Return. Both use Net with `--with_costs` and Gross without, from the OOS Return as shown (rounded to 2 decimals). A variant with no `OOS Trades` counts as not profitable and contributes a flat curve, even when a spanning trade gives it a non-zero OOS Return.

The variant page of IS Rank 1 of each strategy and asset, and no other, has an "Out-of-sample quarters" table: one row per calendar quarter of the out-of-sample period, by market session in the asset's session timezone. Return is compounded from the equity curve within the quarter, which marks open trades at each bar's close, so the quarters compound to OOS Return and a trade open across a quarter end splits its P&L between the two quarters. Trades and expectancy count the trades entered in the quarter, so a trade that exits in the next quarter counts in the one it entered, and a spanning trade counts in none; a quarter without trades shows a blank expectancy. With `--with_costs` all three are net. A quarter is marked partial when the in-sample period ends inside it, or, for the last quarter, when the data ends before a later day of the quarter that falls on a weekday some market session of the asset starts on; a holiday at the end of a quarter can mark a complete one partial. IS Rank 1 can be below the trade floor, so it gets the table even when it is not `Selected`.

```bash
"$PY" -m tester_framework --strategies ema50 --asset MGC --high_timeframe 1h --time_period 2021 --oos_start 2021-07-01 --with_costs --risk 1
```

A trade still open on the last bar of the loaded data closes at that bar's close with exit reason `end`, after any partial fills it already banked; costs apply as for any exit, and it counts like any other trade. Signals skipped due to invalid stops, bad entries, a close entry on the last bar, a stop entry whose bar never reaches its level, minimum risk, overlap, a setup time before the first high-timeframe bar after the previous exit, a fill in the 60 minutes before a roll or across one, R outside the stop distance limits, or minimum-quantity filters are reported in `Discarded`. Once a closed trade leaves net equity at or below zero, the account is wiped out: every later signal of that variant is discarded and counted in `Discarded`, and the run notes name the variant and that trade's exit time.

### Bias comparison

`--bias METHOD,...` also backtests each variant on the signals in each relation to a bias, to show whether taking only the signals that agree with the bias helps it. It takes a comma list of the methods below, or `all`; duplicates are dropped, the order is kept, and an unknown method fails before data loads. It is off by default. It adds no variants: the normal results, ranking, Selected, Tried and `--max_variants` stay the same, and strategies never see the bias. No reference script in `pine_scripts_examples/` has a bias, so there is nothing to compare it with. See `docs/adr/0008-engine-owned-bias-compared-by-simulation.md`.

```bash
"$PY" -m tester_framework --strategies ema50 --asset MGC --high_timeframe 1h --time_period 2021-2024 --oos_start 2023-01-01 --bias all --with_costs --risk 1
"$PY" -m tester_framework --strategies orb_candle --asset MNQ --high_timeframe 15m --sessions ny --bias close_ema50,vote --risk 1
```

The bias timeframes follow the variant's high timeframe:

| High timeframe | Near | Far |
|---|---|---|
| 1m | 5m | 15m |
| 2m, 5m | 15m | 1h |
| 10m, 15m | 1h | 4h |
| 30m, 1h | 4h | 1d |
| 1d | 1w | 1mo |

4h, 1w and 1mo exist only for the bias and are not accepted as high or low timeframes. Each method gives long, short or flat for every closed bias bar, with fixed lengths:

| Method | Long | Short | Flat |
|---|---|---|---|
| `close_ema50` | close above EMA 50 | below | equal |
| `ema_stack` | EMA 9 > 21 > 50 | EMA 9 < 21 < 50 | otherwise |
| `rsi50` | RSI 14 (Wilder) above 50 | below | equal |
| `macd_hist` | MACD 12/26/9 histogram above 0 | below | equal |
| `previous_range` | close above the previous range's high | below its low | otherwise |
| `vote` | more long than short votes | more short than long | tie |

`vote` counts three votes, whichever methods are listed: the majority of `close_ema50`, `ema_stack` and `rsi50`, then `macd_hist` and `previous_range`. The previous range is the high and low of the traded market session before the one containing the bias bar, or for a 1d high timeframe of the week before (near) or the month before (far). With an intraday high timeframe `previous_range` has rows on near only; `vote` uses it on both.

**Bias bars.** The bias reads the prices strategies see, from the asset's full local history up to the end of the loaded period: bid for FX, with or without costs, never ask. Futures keep their roll jumps and indicators don't restart at a roll. Bars of 4h and 1d start at the market session start and follow its local clock; whether the session-aligned 4h bars match TradingView's is unverified. Weeks start on Monday and months on the 1st, and a market session belongs to the date of its last moment, so the one opening on Sunday evening is in Monday's week. A signal reads the last bias bar whose scheduled end is at or before the start of its own low-timeframe bar, for next-open, close and stop entries alike; nothing after entry reads the bias.

**Availability.** On each bias timeframe every method becomes available once 50 bars have closed and a whole previous range exists. Until then the bias is unavailable, which is not flat. The first market session, week or month of the asset's local history is whole only if the data starts at or before its scheduled start. The EURUSD and GBPUSD files start an hour after their first scheduled opening (18:00 instead of 17:00 New York), so their first market session isn't used as a previous range. On today's files 1w is unavailable for about the first year and 1mo for about the first four, more than half of the history, so 1mo rows are thin.

**Rows.** `bias.html`, linked from the results page, has for each variant, method and bias timeframe:

- **With**: signals on the bias's side.
- **With + flat**: those and the signals with a flat bias.
- **Against**: signals on the opposite side.
- **Flat**: signals with a flat bias.

Each bias row is its own backtest, so a signal that an open trade blocks in the main run can fill in a row. The **Baseline** has every signal with an available bias and is shared by the methods of one bias timeframe. Signals whose bias is unavailable are in no row and are counted in `Unavailable`. Rows start from the signals left by the session filter and `--operation`, and keep the variant's settings, including the calendar filters; `--max_trades` applies to each row. With `--with_costs` they pay the same costs and financing as the main run, with the same bid and ask fills, and all their statistics are net. They run no strategy metrics and write no trade charts.

`Signals` and `Unavailable` leave out signals whose entry bar the calendar filters exclude, and count the rest before the other discards. `Vs Baseline R` is the expectancy minus that of the baseline, and `Std Error` is the sample standard deviation of trade R divided by the square root of the trades, blank under 2 trades. The page also states how many method and bias timeframe pairs were compared per variant. Its menus filter the rows as on the results page, with method, bias timeframe and row instead of Selected.

The rows share one boxed table like the results table, with Method, Bias TF and Row fixed. Each variant has a heading row that stays under the table header while its rows are read; values the variants share are listed above the table. Clicking a column header sorts the rows inside each variant, highest first, and keeps the variants in the results page's order; blank values and the statistics of rows with no trades come last. A heading is hidden when the filters hide all its rows. `Essential` shows Method, Bias TF, Row, Selection, Trades, Win Rate, Expectancy R, Vs Baseline R, Std Error, Return, Return / DD, OOS Trades, OOS Expectancy R and OOS Return. With `--with_costs` the statistics are labelled Net; there is no Net / Gross switch.

**Selected bias.** In split mode the counts and statistics are in-sample. `Signals` and `Unavailable` are assigned by the engine's entry bar, as trades are: the next bar for a next-open entry, the signal's own bar for a close or stop entry. Each variant's selected bias is the With or With + flat row with the largest gain in in-sample expectancy over its own baseline, among those with a positive gain and at least `--min_trades N` (default 30) in-sample trades, the same floor as the ranking. A tie goes to the first listed method, then near before far, then With before With + flat. A variant without one shows the reason: `too few trades` when no With or With + flat row reaches the floor, otherwise `no gain over baseline`. Any row under the floor is marked `too few trades`. Out-of-sample values are written for the selected row and its baseline only. Each variant's heading shows its selected bias, or the reason it has none, and whether it beat its baseline out-of-sample. The top of the page counts the variants whose selected row has a higher out-of-sample expectancy than its baseline; one where either has no out-of-sample trades doesn't count as beating it. Opening that line shows a sortable table with every variant's selected bias. Without a split, rows show full-period results, nothing is selected, and the page says the results are exploratory; `--min_trades N` there only marks the rows under N full-period trades `too few trades`.

**Limits.** Choosing the best of 11 or 12 method and bias timeframe pairs can pick a lucky one, and nothing tests that yet: a selected bias is a candidate, not proof.

**Run time.** Each method and bias timeframe adds up to four simulations per variant, and each bias timeframe one more for its baseline when some signals are unavailable. Rows with the same signals share one simulation, and rows with every signal reuse the normal result. `--bias all` therefore adds at most 44 simulations per variant for an intraday high timeframe and 48 for 1d, plus up to two baselines. Signals are generated once. One full-history MNQ simulation took about 52 s for `choch_sr`, 2.5 s for `orb_candle` and 1.4 s for `ema50`, so `--bias all` needs up to roughly 38 minutes per `choch_sr` variant on one worker.

### In-sample permutation test

The best of many variants scores well even when nothing works. `--permutations N` runs an in-sample permutation test of the search: each of N permutations of the in-sample period repeats the whole sweep, and its best score per strategy and asset is compared with the real best score. It is off by default and changes no normal result. See `docs/adr/0009-permutation-tests-repeat-the-search.md`.

```bash
"$PY" -m tester_framework --strategies orb_candle --asset MNQ --high_timeframe 15m --sessions ny --time_period 2020-2023 --oos_start 2023-01-01 --permutations 1000 --with_costs --risk 1
```

- `--permutations N` sets the number of permutations; fewer than 100 print a warning, since the p-value is then coarse.
- `--permutation_scheme time_of_day|free` (default `time_of_day`) sets which bars a permutation may swap: only bars at the same local time of the market session, or any bars. The gap into a market session's first bar swaps only with gaps after a break of similar length in market sessions.
- `--permutation_seed S` (default 0) makes the test repeatable. A permutation depends only on the seed, the asset and its number, so any `--workers` gives the same p-values. Both flags need `--permutations`, `--oos_permutations` or `--walk_forward_permutations`.
- With a split only the bars before the cutoff are shuffled and scored; without one the whole loaded period is the in-sample period. `--select_by` and `--min_trades` choose the score with or without a split; without a split `--select_by` leaves the results table as it is.
- `--max_variants` caps the sweep, not the permutations. `--bias` is allowed, but permutations score every variant without a bias.

The score is the `--select_by` metric (Net with `--with_costs`, Gross without), unrounded, over the variants with at least `--min_trades` in-sample trades. The real best score comes from the same search on the real in-sample bars, so it can differ slightly from the results table when a spanning trade exists. The permutation p-value is `(k + 1) / (N + 1)`, where k counts the permutations whose best score reaches the real one, so it is never 0. A permutation without an eligible variant stays in N and is not in k; one whose best eligible variant made money with an undefined score is in k. When no variant reaches the floor, or the real best score is undefined, there is no p-value and the scorecard says why.

A permutation works on log prices: each bar keeps its own high, low and close relative to its open, the gaps between bars are swapped separately, and the bars are joined again from the real first price, so the overall drift stays. Volume and the ask spread move with their bar, futures contracts and roll gaps stay at their real bars, and prices are rounded to the tick without breaking the high and low. Permuted runs keep only scores and write no files.

`in_sample_permutation.html`, linked from the results page, has a scorecard row per strategy and asset (variants tried, real best score, p-value, N, scheme, seed, in-sample period and permuted timeframe), the variants covered, what is not covered, and a histogram of the permuted best scores with a line at the real one. It gives no verdict and marks no winner.

**Limits.** P-values can be too good:

- Both schemes lose volatility clustering, and `time_of_day` mixes bars of different days.
- A p-value covers only the variants of its own run. Earlier searches are not included, so narrowing a sweep after seeing results makes its p-value too good.
- A sweep with a smaller low timeframe shuffles smaller bars, so p-values of sweeps with different low timeframes are not comparable.
- The selected bias is not covered.

**Cost.** The run prints the backtests the test adds before it starts: the sweep's variants times N. Measured on 2020-2023 with one variant and ideal scaling over 6 workers, 1,000 permutations take about 2 minutes for `ema50` at 1h, 7 for `orb_candle` and 2.3 hours for `choch_sr`. A sweep multiplies that by its variants.

### Out-of-sample permutation test

A good out-of-sample result can also be luck. `--oos_permutations N` runs an out-of-sample permutation test of the IS Rank 1 variant of each strategy and asset: each of N permutations of the out-of-sample period keeps the in-sample period real, so the choice never changes, and the variant's out-of-sample score is compared with the real one. It needs `--oos_start` or `--oos_fraction`, is off by default, changes no normal result and can be combined with `--permutations`.

```bash
"$PY" -m tester_framework --strategies orb_candle --asset MNQ --high_timeframe 15m --sessions ny --time_period 2020-2023 --oos_start 2023-01-01 --oos_permutations 1000 --with_costs --risk 1
```

- The variant is IS Rank 1 of the in-sample ranking, only when it reaches `--min_trades` in-sample trades; it stays the in-sample choice even when another variant does better out of sample.
- `--permutation_scheme` and `--permutation_seed` work as in the in-sample test. The permutation covers the bars from the cutoff to the last bar and is joined to the last real in-sample close, with one cutoff per asset.
- The score is the variant's out-of-sample `--select_by` metric (Net with `--with_costs`, Gross without), unrounded, from one backtest over the whole loaded period cut at the cutoff; spanning trades count as in-sample as usual. The real score comes from the same call on the real bars.
- The p-value is `(k + 1) / (N + 1)`. A permutation without out-of-sample trades stays in N and is not in k; one whose undefined score comes with an out-of-sample profit is in k. There is no p-value, and the scorecard says why, when no variant reaches the floor, the variant has no out-of-sample trades, or its real score is undefined.
- The run prints the backtests the test adds, one per permutation, strategy and asset plus the real run, and warns below 100 permutations.

`out_of_sample_permutation.html`, linked from the results page, has a scorecard row per strategy and asset: the variant tested, its out-of-sample trade count with no floor, the real score, the p-value or the reason there is none, N, scheme, seed and the out-of-sample period. It gives no verdict and marks no winner.

**Reuse.** The out-of-sample period is worn out by every change made after seeing it: a strategy, sweep or setting changed because of its result is no longer tested out of sample, and its p-value is too good. Finish in-sample work first, then look at the out-of-sample period. The normal split tables still show out-of-sample results, so the same applies to them.

### Walk-forward

A split chooses a variant once. `--walk_forward TRAIN,STEP` repeats the choice through the out-of-sample period, as a user who re-optimises on a schedule would: choose a variant on a training window of TRAIN months, trade it in the next walk-forward window of STEP months, move forward and repeat. It needs `--oos_start` or `--oos_fraction`, has no defaults, is off by default and changes no normal result. See `docs/adr/0009-permutation-tests-repeat-the-search.md`.

```bash
"$PY" -m tester_framework --strategies orb_candle --asset MNQ --high_timeframe 15m --sessions ny --time_period 2020-2023 --oos_start 2022-01-01 --walk_forward 12,3 --with_costs --risk 1
```

- Both lengths are positive whole months; a malformed value fails before data loads.
- **Windows.** The first walk-forward window starts at the cutoff. Each later one starts at the first market session starting on or after the cutoff's date plus a whole number of STEP months, and the last one ends with the data; when the data ends before its full length it is kept and marked partial, the same way as the last out-of-sample quarter. Each training window starts at the first market session on or after its walk-forward window's start minus TRAIN months and ends just before it, so a later one can include out-of-sample bars already traded. A training length longer than the in-sample period is rejected. One cutoff and one set of windows are taken per asset, on the timeframe a permutation test would shuffle, and every low timeframe uses them.
- **Choice.** Each variant is still backtested once over the whole period, and its equity curve is cut at the windows. The training score is the `--select_by` metric (Net with `--with_costs`, Gross without, unrounded) of the training window's slice of the curve, which marks open trades at its last close. Profit factor counts only the training window's trades that also closed in it, so a choice never reads a later bar. `--min_trades` counts the trades entered in the training window. Each walk-forward window trades the variant with the highest training score among all variants of its strategy and asset, every low timeframe included, that reach the floor; a missing score ranks last and equal scores go to the variant ranked first in the results table. A window where no variant reaches the floor has no choice and no trades.
- `--bias` is allowed and never changes the choices: they use the variants' normal results only.

- **Walk-forward curve.** Each walk-forward window takes the chosen variant's bar returns inside it, each at the variant's own low timeframe, and the windows are compounded into one walk-forward curve; a window without a choice is flat. A trade open at a window boundary is cut there, and a chosen variant that already has an open trade is joined midway. No handoff cost is charged, and position sizes are those of the variant's whole-period backtest. Return, Max DD and Return / DD use the joined bar curve and Daily Sharpe its market sessions, from a per-market-session summary of each slice (start, end, high, low and drawdown inside the market session) that gives the same figures as the full curve. Profit factor counts each trade in the window it enters, with its full result, so a trade cut at a boundary keeps it and a joined one counts in no window. All are Net with `--with_costs` and Gross without. The score is the `--select_by` metric of the curve; WFE is not computed for it. Open at a boundary counts the trades open when a window starts or ends, the cutoff included: a cut trade and a joined one at the same boundary count twice, and a trade of a variant chosen on both sides once.

`walk_forward.html`, linked from the results page, has a score row per strategy and asset (the score, the curve's figures, its trades and the count of trades open at a boundary), the curve drawn at each market session close, and a row per strategy, asset and walk-forward window: its market session dates, the training window's dates, the chosen variant or why there is none, and the chosen variant's return and Max DD in the window, from its curve slice, and the trades it entered there.

**Overfitting.** The training and walk-forward window lengths are a choice too: trying several and keeping the best walk-forward overfits them, as a sweep overfits its variants. Set them before seeing results and keep them.

### Walk-forward permutation test

A good walk-forward curve can be luck too. `--walk_forward_permutations N` runs a walk-forward permutation test: each of N permutations of the out-of-sample period keeps the in-sample period real, backtests every variant again and repeats every choice of the walk-forward, and the score of its walk-forward curve is compared with the real one. It needs `--walk_forward`, fails before data loads when malformed, is off by default, changes no normal result and can be combined with the other permutation tests.

```bash
"$PY" -m tester_framework --strategies orb_candle --asset MNQ --high_timeframe 15m --sessions ny --time_period 2020-2023 --oos_start 2022-01-01 --walk_forward 12,3 --walk_forward_permutations 200 --with_costs --risk 1
```

- `--permutation_scheme` and `--permutation_seed` work as in the other tests. The permutation covers the bars from the cutoff to the last bar and is joined to the last real in-sample close, with one cutoff per asset, so later training windows choose on permuted bars already traded.
- The score is the `--select_by` metric of the walk-forward curve, as on `walk_forward.html`, with the same windows, trade floor and ties to the variant ranked first in the real results table. The real score comes from the same calls on the real bars.
- The p-value is `(k + 1) / (N + 1)`. A permuted walk-forward without trades stays in N and is not in k; one whose undefined score comes with a profit is in k. There is no p-value, and the scorecard says why, when the real walk-forward has no trades or its score is undefined.
- The run prints the backtests the test adds, the sweep's variants times N plus the real run, and warns below 100 permutations. Each permutation costs a full sweep, so N is usually smaller than in the in-sample test.

`walk_forward_permutation.html`, linked from the results page, has a scorecard row per strategy and asset (the walk-forward's trades, the real score, the p-value or the reason there is none, N, scheme, seed, the training and walk-forward window lengths and the out-of-sample period) and a histogram of the permuted scores with a line at the real one. It gives no verdict and marks no winner.

## Strategy API

Put local strategies in `strategy/<name>.py`:

```python
def generate_signals(df, asset, timeframe, params):
    return signals  # columns: time, side, stop
```

`side` must be `long` or `short`. The strategy owns entries and stops; the framework owns fixed, trailing, and partial exits. The engine owns stop distance limits (`--stop_distance`), so a strategy needs no filter of its own for them.

`params["tick_size"]` contains the configured price tick for the current asset. `params["pip_size"]` contains its pip, the unit of `pips` settings: the optional `pip_size` asset field (0.0001 for EURUSD and GBPUSD), defaulting to `tick_size`. `params["session"]` is either `None` or the parsed session mapping selected by `--sessions`. Positions in the window are minutes from its start, not midnight, and a bar is inside while its position is below `length_minute`. The window day is the day the window starts on, so a bar after midnight in a window that crosses midnight belongs to the window that began the evening before. `add_session_columns` in `tester_framework/sessions.py` computes both.

The input `df` is shared across timeframes; strategies **must not mutate** it. Copy inside the strategy if needed. The loader runs a strategy module outside `sys.modules`, so a strategy can't define `@dataclass` classes.

`timeframe` is the high timeframe. A strategy can read a smaller low timeframe by setting a module-level constant; `df` then holds low-timeframe bars, which the engine also fills on:

```python
LOW_TIMEFRAME = "5m"  # data loaded at 5m, signals generated per --high_timeframe
```

`LOW_TIMEFRAME` is the default; `--low_timeframe 1m,5m` runs a declaring strategy on each listed low timeframe as its own variants. Each listed value, and the `LOW_TIMEFRAME` default, must be a configured timeframe with `bars_per_year` for every asset, no larger than each high timeframe, and divide it evenly. A low timeframe equal to the high timeframe is a single-timeframe run. A strategy without `LOW_TIMEFRAME` rejects the flag. The console table shows `High TF` and `Low TF`, and variant labels, page titles and trade chart file names name both.

Strategies can add indicators to trade charts with an optional hook:

```python
def plot_indicators(fig, data, view, asset, timeframe, params):
    ...
```

The framework calls this hook for each trade HTML. Keep indicator plotting in the strategy because only the strategy knows which lines matter.

A signal may carry a `setup_time`: the start of the latest bar its setup depends on, a UTC-naive timestamp no later than `time`. After a trade's final exit, a signal whose `setup_time` is before the open of the first high-timeframe (`--high_timeframe`) bar starting after the exit bar's start is discarded and counted in `Discarded`. Intraday high-timeframe bars are clock-aligned and daily ones open at the asset's market session start, and each RR and exit mode uses its own exits. A signal without `setup_time`, or with NA, is not checked.

Any extra signal column beyond `time`, `side`, `stop`, `entry`, `stop_entry`, and `setup_time` (for example `vwap`) is copied onto the trade passed as `params["trade"]` when its value is not NA. Engine-owned trade keys such as `target` or `qty` win over same-named signal columns. `plot_start_time` is parsed as a datetime and moves the chart start back to it.

Strategies can also add scalar metrics to each expanded result variant:

```python
def calculate_metrics(data, signals, trades, asset, timeframe, params):
    return {"Strategy metric": value}
```

`params` contains the strategy parameters, the session window, the effective RR, exit mode, operation, sizing, capital, costs flag, time period, and the asset's tick size and pip size. The hook is called even when a variant has no completed trades.

### Strategy parameters

A strategy declares tunable settings as module-level `PARAMS`, a dict of name to default. A `None` default can name its type in `PARAM_TYPES`:

```python
PARAMS = {"swing_length": 20, "entry_mode": "close", "retest": True, "max_touch_minutes": None}
PARAM_TYPES = {"max_touch_minutes": int}

def validate_params(params):  # optional
    if params["swing_length"] < 1:
        raise ValueError("swing_length must be at least 1")
```

Defaults must be int, float, bool, str or `None`, and `PARAM_TYPES` types one of int, float, bool or str. The names the engine puts in `params` are reserved: `tick_size`, `pip_size`, `session`, `trade` and the `calculate_metrics` keys `risk_reward_ratio`, `exit_mode`, `operation`, `sizing_mode`, `sizing_value`, `risk_pct`, `capital`, `with_costs` and `time_period`. Declaring one fails when the strategy loads. `sizing_mode` is the run's sizing mode (`"risk"`, `"leverage"` or `"quantity"`), `sizing_value` its number for the asset, and `risk_pct` the risk percent in risk mode, `None` otherwise.

`--strategy_params` sets parameter values as `;`-separated `name=value` items. A `,`-separated list runs every value:

```bash
"$PY" -m tester_framework --strategies my_strategy --strategy_params "swing_length=10;entry_mode=break;max_touch_minutes=none" --risk 1
"$PY" -m tester_framework --strategies my_strategy --strategy_params "swing_length=10,20;max_touch_minutes=15,30" --risk 1
```

Each combination of the listed values, the cartesian product in the order the names were given, is a separate set of variants; the second command runs four. A value listed twice runs once. Signals are generated once per combination and shared across its RR and exit-mode variants.

Values are parsed to the default's type: whole numbers for int, finite numbers for float, `true`/`false` for bool, and text for str. `none` is accepted only for a `None` default. With a `PARAM_TYPES` entry, any other value must parse to that type; without one, it stays text. String values must not contain `,` or `;`. An undeclared name, a value that does not parse, a name given twice, or a name some strategy in `--strategies` does not declare fails before data loads. `validate_params` then receives every declared parameter of each combination, defaults filled in, also when the flag is omitted; a `ValueError` it raises is reported with the strategy name before data loads.

The run prints its variant count, RR and exit modes included, to stderr before data loads, and refuses more than 2,000 variants unless `--max_variants N` raises the cap. The cap is checked on the product of the value counts, before any combination is built or passed to `validate_params`.

`params` in `generate_signals`, `plot_indicators` and `calculate_metrics` holds every declared parameter with defaults filled in. Each variant page lists every parameter value. The console table's Params column and the progress display's variant labels show the values that differ from their defaults; the column is hidden when no variant has one. On the results page, a parameter with more than one value among the variants whose strategy declares it shows on each of those variants, defaults included; a parameter with one value is listed above the table only when it is not its default. High and low timeframe, session window, RR, exit mode and stop distance limits work the same way: one value over the whole run moves above the table. In split mode, parameter combinations are ranked with the other variants of their strategy and asset. A strategy without `PARAMS` behaves as before.

## ORB Strategies

Three Opening Range Breakout strategies share common logic in `strategy/utils/`:

- **`orb_candle`** — SL from the breakout candle's extreme (low - tick for long, high + tick for short). Always trades on breakout.
- **`orb_fvg`** — SL from a Fair Value Gap boundary (FVG bottom - tick for long, FVG top + tick for short). Only trades when a directional FVG exists at breakout time.
- **`orb_combined`** — SL from the FVG extension line (ext price - tick for long, ext price + tick for short). Only trades when a directional FVG with an extension line exists.

All three use a 1-minute low timeframe (`LOW_TIMEFRAME = "1m"`). For these strategies, `--high_timeframe` is the opening-range duration rather than the bar size they trade on; every configured intraday duration from 1 minute through 1 hour is supported. `--low_timeframe 1m,5m` compares 1-minute and 5-minute triggers and fills. They require `--sessions` and measure every bar's position from the window's start, not midnight: the ORB covers the first `--high_timeframe` minutes of the window, and breakouts count until the window ends, grouped by window day. On `no_break` the ORB starts at 18:15 New York, and a breakout at 02:00 belongs to the window that began the evening before. A window no longer than the opening range is rejected. FVG detection and mitigation tracking use the same session window. The SL offset uses the asset's configured tick size.

```bash
"$PY" -m tester_framework --strategies orb_candle,orb_fvg,orb_combined --asset MNQ --high_timeframe 5m --sessions ny=09:30-12:00 --risk_reward_ratio 2 --with_costs --risk 1
```

### Differences From Pine

The Pine references in `pine_scripts_examples/` differ from these strategies on purpose. Each difference is pinned by a test in `tests/test_pine_differences.py`.

- **Day boundary.** Pine calls `strategy.close_all` on the first bar of a new New York calendar date and fills at that bar's close, so on 24-hour futures data an open trade is held through the evening session until the 00:00 New York bar. By default we hold a trade until its stop, its target, or the end of the data; only with `--session_exit` do we never hold past the session window. The closest equivalent is `--sessions ny_bank=09:30-17:00 --session_exit`, which exits at the close of the last bar starting before 17:00 New York, not at the date change.
- **Target fills.** TradingView fills a target on a touch and fills a gap beyond it at the better open. By default we need a trade one tick beyond the target and fill a gap at the target price (`--target_fill tick_through`); `--target_fill touch` restores TradingView's rule, and the other tests in `tests/test_pine_differences.py` pin it.
- **Sizing.** The Pine scripts size by risk, each in its own way. The ORB scripts set `margin_long` and `margin_short` to 5, size from a fixed `Account Size` input (10,000) rather than equity, trade at least one contract, `max(1, floor(risk / R))`, and clip by hand to what `strategy.equity` can margin at 5% of notional, again keeping at least one contract. `choch_sr_mtf_strategy.pine` also sets margin 5 but sizes from `strategy.equity`, drops a size below `syminfo.mincontract` and has no clip, leaving any margin limit to TradingView. `asian_range_limit_strategy.pine` sets margin 0, so TradingView applies no size limit, and sizes from a fixed account size, dropping a size below `syminfo.mincontract`. We size from net equity in the chosen sizing mode, discard a size below the asset's `min_qty`, and check margin only for an asset that declares one, which none does yet; with `"margin": {"percent": 5}` a too-large trade is shrunk to fit, like the ORB clip but with no one-contract floor. TradingView also simulates margin calls on an open position; we model none.
- **FVG bars.** Pine checks `high[2] < low` on every bar in its FVG window, so on the window's first two bars an FVG can use bars from before the window. We only use bars inside the session window, so the first two window bars cannot complete an FVG.
- **FVG cap.** Pine keeps at most `Max Tracked FVGs` (default 100) and drops the oldest. We keep every active FVG.
- **CHoCH double wick break.** `choch_sr` with `entry_mode=break` has no Pine equivalent: breaks are confirmed by the wick and the trade enters with a stop entry one tick beyond the broken swing. The Pine's wick confirmation gives no trade on a bar that breaks both active swings (`ambiguousWickBreak`), and processes the high break before the low. Skipping the bar would need its full range, which a resting order cannot know. We rest at most one order per bar: at the swing whose break is a CHoCH as the structure stood when the bar opened, i.e. after the previous bar's break direction. It fills whenever the bar reaches its level, whatever else the bar breaks. A break that becomes a CHoCH only because of an earlier break inside the same bar never fills. Both breaks still enter the structure history in intrabar path order, so the later one sets the break direction: an open at or beyond a swing's stop entry level breaks that swing first; otherwise an open strictly nearer the low breaks the low first, and any other open the high.
- **CHoCH stop swing.** `choch_sr` with `stop_source=last_swing` has no Pine equivalent: the Pine always places the stop one tick beyond the last marked LL (long) or HH (short), which is our default `last_ll_hh`. `last_swing` places it beyond the most recent confirmed swing of any label instead.
- **CHoCH stop distance.** The Pine discards setups whose entry-to-stop distance is outside 0.1%–0.5% of the entry by default (`f_stop_distance_ok`; 2–10 pips in its pips unit). `choch_sr` has no filter of its own; run it with `--stop_distance 0.1-0.5%` to match the Pine's default. The engine measures from the fill price, which equals the Pine's entry for close entries, and counts the dropped setups in `Discarded`.
- **CHoCH retest after a trade.** The Pine stops collecting touches while in a position, clears them at entry and accepts a touch from any 15m bar later than the entry's. `choch_sr` never clears touches; the engine's setup-time rule needs the retest in a high-timeframe bar that opens after the previous trade's exit. That is stricter for trades longer than one high-timeframe bar.
- **CHoCH touch choice.** When a CHoCH has several pending touches of its role, the Pine takes the first one, which after its clear-at-entry is always fresh. We never clear touches, so we take the one with the latest retest.
- **Futures roll.** A contract change clears `choch_sr`'s pivots, channels, pending touches and swings. TradingView's continuous chart keeps them, so its channels hold old-contract prices for up to 290 high-timeframe bars after a roll (about three sessions at 15m), and trades in that span can differ.
- **High-timeframe bars.** The Pine reads 15m channels through `request.security` with `lookahead_on` and a one-bar shift. We resample the 1m bars on the clock and use the channels computed at the previous 15m close. Both give the same channels.
- **Pip size.** The Pine derives a pip from `syminfo.type` (0.0001 on forex, 0.01 on JPY pairs, one tick otherwise). We read `pip_size` from `config/assets.json`, which defaults to `tick_size`.
- **Channel script.** The reference is the repo's `pine_scripts_examples/indicators/support_and_resistance.pine`, with 0.1% / 0.4% minimum and maximum channel widths and a pips unit. LonesomeTheBlue's published original caps the width at 5% of the 300-bar high-low range and has no minimum (per a mirror of its source).
- **FVG window.** Pine detects FVGs in a separate `FVG Session` input that defaults to 09:30-12:00 New York, and its trade window is hardcoded to 09:30-11:59. Both of ours follow the `--sessions` window, so a wider window detects and trades FVGs outside 09:30-12:00.

## CHoCH + SR Strategy

`choch_sr` ports `pine_scripts_examples/choch_sr_mtf_strategy.pine`: a touch on a high-timeframe support or resistance channel, then the first CHoCH the opposite way on 1-minute bars.

Each signal's `setup_time` is the latest bar before the CHoCH bar on which price touched the channel while the channel still had the touch's role, support for a long and resistance for a short. Contact while the channel is in-price is not a retest, as in the Pine, which only registers a touch on a support or resistance channel.

Every trade carries `touch_to_choch_minutes`, the minutes from the close of the bar where the touch's current uninterrupted contact started to the close of the CHoCH bar. A high-timeframe bar that opens clear of the channel interrupts the contact, and the next contact starts the count again.

- **`max_touch_minutes`** (default `none`, which matches the Pine) keeps a touch from giving a signal once its contact started more than that many minutes before the bar's close. While price stays in the channel the touch stays too old; it can give a signal again only after the contact is interrupted and restarts. So no trade's `touch_to_choch_minutes` exceeds the limit.
- **`entry_mode`** (default `close`, which matches the Pine) is recorded on every trade. `close` enters at the CHoCH bar's close. `break` confirms every swing break by the wick, a high or low that reaches the stop entry level, and enters with a stop entry one tick beyond the broken swing on the CHoCH bar. The level, the touch and the stop swing all come from earlier bars, so the order could rest before the CHoCH bar opens: the stop swing is the one known on the bar before the CHoCH, not a swing the CHoCH bar itself confirms. The stop entry level is the first tick-grid price at least one tick beyond the swing, so on data off the tick grid a wick less than that beyond the swing is not a break. For stop distance limits, see `--stop_distance`.
- **`stop_source`** (default `last_ll_hh`, which matches the Pine) picks the swing the stop sits one tick beyond and is recorded on every trade. `last_ll_hh` uses the last marked LL for a long and the last marked HH for a short. `last_swing` uses the most recent confirmed swing low for a long and swing high for a short, whatever its label and even after it has been broken. `--stop_distance` limits apply to either.
- **`touch_buckets`** (default `0-5|5-15|15-30|30-60|60+`) sets the time bands for the strategy metrics: `Trades <band>`, `Win rate <band>` (the percentage of trades with R > 0) and `Avg R <band>`, with net R under `--with_costs` and gross R otherwise. Bands are `[low, high)` minutes, start at 0, leave no gaps or overlaps, and only the last may be open-ended. A band with no trades shows 0 trades and blank win rate and Avg R. Band names add `m`, as in `Win rate 5-15m` and `Avg R 60+m`. Bands are separated by `|`, since `--strategy_params` splits values on `,`: `--strategy_params "touch_buckets=0-10|10+"` sets two bands, and `touch_buckets=0-10|10+,0-30|30+` sweeps two band sets.

**Known overstatement.** When contact continues across a trade's exit, the engine only accepts a retest from the first high-timeframe bar after the exit, but the strategy does not know that bar. `touch_to_choch_minutes` and the `max_touch_minutes` age still count from the earlier start of the contact, so they overstate the time for those trades.
