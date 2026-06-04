Yes. Your plan is good, but it still contains ambiguity: “where feasible,” “research trials,” “preferably,” “if it passes,” and unclear handling of missing Binance data. Replace it with the following **one-way locked implementation plan**.

## CETUS-8 Python Implementation Plan — locked, non-ambiguous

### 0. Rule of the project

Build **one strategy only**: `CETUS-8_LOCKED`.

No parameter search. No Freqtrade. No alternative configs. No fallback logic. No optimization after seeing results.

The implementation is a deterministic translation of the turnkey PDF: cointegrated crypto relative-value pairs, weekly formation, Kalman hedge ratio, z-score spread trading, VaR sizing, fixed costs, real funding, and Lopez de Prado-style robustness diagnostics. The conceptual basis is Cartea/Jaimungal/Penalva Chapter 11 for cointegration spread trading and OU-style entry/exit logic, Jansen Chapters 9–10 for practical Engle-Granger/Johansen pair formation and rolling hedge-ratio estimation, and Lopez de Prado Chapters 7, 11–14 for purging, embargoing, CPCV, synthetic testing, and backtest statistics.      

---

## 1. Repository scaffold

Use this exact structure:

```text
cetus8/
  __init__.py
  cli.py
  config.py
  constants.py
  schemas.py

  data/
    __init__.py
    download.py
    raw_manifest.py
    normalize.py
    validate.py
    calendars.py

  strategy/
    __init__.py
    formation.py
    cointegration.py
    kalman.py
    signals.py
    sizing.py
    risk.py

  backtest/
    __init__.py
    engine.py
    portfolio.py
    execution.py
    funding.py
    accounting.py
    trade_lifecycle.py

  diagnostics/
    __init__.py
    cpcv.py
    synthetic_ou.py
    psr_dsr.py
    drawdowns.py
    attribution.py

  reporting/
    __init__.py
    metrics.py
    report_md.py
    plots.py

configs/
  cetus8_locked.yaml

data/
  raw/
  clean/

runs/
reports/
tests/
```

Use Python `3.11`.

Pin these exact dependencies:

```text
numpy==1.26.4
pandas==2.2.2
scipy==1.13.1
statsmodels==0.14.2
pyarrow==16.1.0
requests==2.32.3
pydantic==2.7.4
PyYAML==6.0.1
typer==0.12.3
matplotlib==3.9.0
pytest==8.2.2
tqdm==4.66.4
```

No `ccxt`, no Freqtrade, no live-trading framework, no machine-learning framework.

---

## 2. Locked config

Create exactly one config file:

```yaml
strategy_id: CETUS-8_LOCKED
locked: true

calendar:
  timezone: UTC
  data_start: "2020-01-01 00:00:00"
  trading_start: "2021-01-04 00:00:00"
  trading_end: "2025-12-31 23:00:00"
  terminal_liquidation_time: "2026-01-01 00:00:00"
  no_new_entries_after: "2025-12-21 23:00:00"
  bar_frequency: "1h"
  formation_weekday: "MONDAY"
  formation_time: "00:00:00"

venue:
  exchange: "BINANCE"
  instrument_type: "USDT_M_PERPETUAL_FUTURES"
  account_currency: "USDT"

symbols:
  - BTCUSDT
  - ETHUSDT
  - LTCUSDT
  - BCHUSDT
  - XRPUSDT
  - XLMUSDT
  - ETCUSDT
  - BNBUSDT
  - ADAUSDT
  - DOTUSDT
  - SOLUSDT
  - AVAXUSDT
  - OPUSDT
  - ARBUSDT

pairs:
  P1: {A: ETHUSDT, A_name: ETH, B: BTCUSDT, B_name: BTC}
  P2: {A: LTCUSDT, A_name: LTC, B: BCHUSDT, B_name: BCH}
  P3: {A: XRPUSDT, A_name: XRP, B: XLMUSDT, B_name: XLM}
  P4: {A: ETCUSDT, A_name: ETC, B: ETHUSDT, B_name: ETH}
  P5: {A: BNBUSDT, A_name: BNB, B: ETHUSDT, B_name: ETH}
  P6: {A: ADAUSDT, A_name: ADA, B: DOTUSDT, B_name: DOT}
  P7: {A: SOLUSDT, A_name: SOL, B: AVAXUSDT, B_name: AVAX}
  P8: {A: OPUSDT, A_name: OP, B: ARBUSDT, B_name: ARB}

formation:
  min_history_days: 365
  window_days: 180
  volume_lookback_days: 30
  median_hourly_quote_volume_min: 250000.0
  p05_hourly_quote_volume_min: 50000.0
  median_spread_bps_max: 8.0
  bookticker_hourly_coverage_min: 0.95
  max_consecutive_price_gap_hours: 3
  beta_min: 0.25
  beta_max: 4.00
  adf_lags: 24
  adf_regression: "c"
  adf_autolag: null
  holm_alpha: 0.05
  johansen_det_order: 0
  johansen_k_ar_diff: 24
  johansen_trace_column: "95%"
  half_life_min_hours: 12
  half_life_max_hours: 120
  beta_stability_ratio_min: 0.75
  beta_stability_ratio_max: 1.25
  spread_vol_to_cost_min: 3.0

kalman:
  delta: 0.001
  p0_diagonal: 1.0
  z_window_hours: 720
  z_cap_abs: 6.0

trading:
  max_active_pairs: 4
  one_pair_per_symbol: true
  entry_z_abs: 2.25
  exit_z_abs: 0.25
  stop_z_abs: 3.75
  pair_loss_stop_equity_fraction: 0.0075
  min_time_stop_hours: 48
  max_time_stop_hours: 240
  time_stop_half_life_multiplier: 4.0
  cooldown_hours: 24
  execute_next_hour_open: true
  allow_rehedging: false
  allow_partial_entries: false

sizing:
  lookback_days: 60
  var_confidence_z: 2.33
  pair_var_budget_equity_fraction: 0.0060
  pair_gross_cap_equity_fraction: 0.25
  portfolio_gross_cap_equity_fraction: 1.00
  per_asset_abs_exposure_cap_equity_fraction: 0.35

costs:
  fee_and_slippage_bps_per_leg_per_execution: 10.0

diagnostics:
  cpcv_blocks: 12
  cpcv_test_blocks: 2
  cpcv_purge_days: 10
  cpcv_embargo_days: 2
  synthetic_ou_paths_per_pair_week: 10000

deployment_hurdles:
  annualized_sharpe_min: 1.00
  psr_0_min: 0.975
  dsr_min: 0.95
  max_drawdown_abs_max: 0.15
  return_on_cost_min: 2.0
  abs_corr_btc_max: 0.25
  abs_corr_eth_max: 0.25
  median_cpcv_sharpe_min: 0.75
  p25_cpcv_sharpe_min: 0.0
```

On every run, compute the SHA-256 hash of `configs/cetus8_locked.yaml`. Store it in every output file. The program must stop if the config contains any key not listed above.

---

## 3. Data pipeline

Download exactly these four data types for each of the 14 symbols:

1. `1h` trade-price klines.
2. `1h` mark-price klines.
3. Funding-rate history.
4. Historical futures `bookTicker` snapshots.

Use Binance official public historical data where available and Binance USD-M futures REST endpoints for API backfill. Binance documents `/fapi/v1/klines` for USD-M futures klines, `/fapi/v1/markPriceKlines` for mark-price klines, `/fapi/v1/fundingRate` for funding-rate history, and `/fapi/v1/exchangeInfo` for symbol information. Binance’s public data repository states that public market data is distributed through daily or monthly archive files, and the archive exposes a USD-M futures daily `bookTicker` directory. ([developers.binance.com][1]) ([developers.binance.com][2]) ([developers.binance.com][3]) ([developers.binance.com][4]) ([GitHub][5]) ([data.binance.vision][6])

No “where feasible” rule. Historical `bookTicker` is mandatory for the spread filter. If required `bookTicker` coverage is below 95% in the 30-day formation window, that symbol fails the spread filter for that formation date. There is no fallback.

Funding is applied only at actual funding timestamps. Positive funding means longs pay shorts; negative funding means shorts pay longs. Binance states that funding payments are periodic transfers between long and short perpetual-contract holders and that longs pay when the funding rate is positive. ([Binance][7])

Raw files are stored exactly as downloaded. Each raw file receives:

```text
source
symbol
data_type
start_ts
end_ts
downloaded_at
file_size_bytes
sha256
row_count
```

Write this manifest to:

```text
data/raw/raw_manifest.parquet
data/raw/raw_manifest.json
```

---

## 4. Clean data schema

Create one Parquet file per symbol:

```text
data/clean/{SYMBOL}_1h.parquet
```

Each file must contain one row per UTC hour from `2020-01-01 00:00:00` through `2026-01-01 00:00:00`.

Columns:

```text
timestamp
symbol

trade_open
trade_high
trade_low
trade_close
trade_volume_base
trade_volume_quote
trade_num_trades

mark_open
mark_high
mark_low
mark_close

book_bid_median
book_ask_median
book_spread_bps_median
bookticker_obs_count

funding_rate
is_funding_timestamp

raw_trade_valid
raw_mark_valid
raw_bookticker_valid
raw_funding_valid
symbol_tradeable
valid_for_signal
valid_for_execution
valid_for_formation_price
valid_for_formation_spread
```

Rules:

```text
valid_for_signal = raw_mark_valid and symbol_tradeable
valid_for_execution = raw_trade_valid and symbol_tradeable
valid_for_formation_price = raw_mark_valid or isolated_interpolated_mark_gap
valid_for_formation_spread = raw_bookticker_valid
```

No forward fill is allowed.

Mark-price gaps of 1, 2, or 3 consecutive hours may be linearly interpolated only for formation statistics. Those interpolated hours are not valid for signal generation, execution, or trading.

Any formation window with a mark-price gap longer than 3 consecutive hours fails.

BookTicker spreads are never interpolated.

---

## 5. Weekly pair formation

Run formation every Monday at `00:00 UTC`.

The first tradeable formation is:

```text
2021-01-04 00:00:00 UTC
```

Formation uses only information with timestamp `<= Sunday 23:00 UTC`.

For each pair `P1` to `P8`, run the following exact sequence. A pair that fails one step is rejected immediately.

### 5.1 Eligibility

Both legs must satisfy:

```text
365 calendar days of prior hourly history
180 calendar days of usable formation prices
30-day median hourly quote volume >= 250,000 USDT
30-day 5th percentile hourly quote volume >= 50,000 USDT
30-day median hourly spread <= 8 bps
30-day bookTicker hourly coverage >= 95%
no mark-price gap longer than 3 consecutive hours in the 180-day window
```

Late-listed assets are inactive until they naturally satisfy these rules. No manual exception is allowed.

### 5.2 OLS cointegration fit

Let:

```text
y_t = log(mark_close_A_t)
x_t = log(mark_close_B_t)
```

Fit:

```text
y_t = alpha + beta * x_t + epsilon_t
```

Reject unless:

```text
0.25 <= beta <= 4.00
```

### 5.3 Engle-Granger residual test

Use:

```python
statsmodels.tsa.stattools.adfuller(
    residuals,
    maxlag=24,
    regression="c",
    autolag=None
)
```

Collect p-values across all eligible pairs and apply Holm-Bonferroni at `alpha = 0.05`.

Reject unless the Holm-adjusted p-value is `<= 0.05`.

### 5.4 Johansen confirmation

Use:

```python
statsmodels.tsa.vector_ar.vecm.coint_johansen(
    endog=[y_t, x_t],
    det_order=0,
    k_ar_diff=24
)
```

Accept only rank one:

```text
trace_stat_rank_0 > trace_crit_95_rank_0
trace_stat_rank_1 <= trace_crit_95_rank_1
```

Reject otherwise.

### 5.5 Half-life

Fit:

```text
epsilon_t = c + rho * epsilon_{t-1} + u_t
```

Reject unless:

```text
0 < rho < 1
```

Compute:

```text
half_life = -log(2) / log(rho)
```

Reject unless:

```text
12 <= half_life <= 120
```

### 5.6 Beta stability

Fit the same OLS regression over the latest 90 days.

Reject unless:

```text
0.75 <= beta_90 / beta_180 <= 1.25
```

### 5.7 After-cost spread movement

Compute the standard deviation of UTC daily residual changes over the 180-day formation window.

Use fixed round-trip log-cost proxy:

```text
C = 0.0040
```

Reject unless:

```text
daily_residual_change_std / C >= 3.0
```

### 5.8 Ranking

Sort passing pairs in this exact order:

```text
1. lower Holm-adjusted Engle-Granger p-value
2. smaller abs(log(half_life / 48))
3. higher daily_residual_change_std / C
4. higher minimum 30-day median hourly quote volume across the two legs
5. lower pair ID: P1 before P2 before ... before P8
```

Select from the top until four pairs are selected.

Skip a pair if either symbol already appears in a previously selected pair.

No other conflict rule exists.

---

## 6. Kalman spread engine

For each selected pair:

```text
state theta_t = [beta_t, alpha_t]^T
observation y_t = [x_t, 1] theta_t + e_t
state theta_t = theta_{t-1} + eta_t
```

Use:

```text
delta = 0.001
Q = delta / (1 - delta) * I_2
R = variance of 180-day OLS residuals
theta_0 = [beta_180, alpha_180]
P_0 = I_2
```

Update once per completed hourly mark close.

Live spread:

```text
spread_t = y_t - alpha_t - beta_t * x_t
```

Z-score:

```text
z_t = (spread_t - rolling_mean_720h) / rolling_std_720h
```

No entry is allowed until 720 valid residuals exist.

Store both:

```text
z_uncapped
z_signal = clip(z_uncapped, -6, +6)
```

Signal logic uses `z_signal`.

Diagnostics use `z_uncapped`.

---

## 7. Trading rules

One open spread per pair.

No intra-trade rehedging.

No partial entries.

No new entries after:

```text
2025-12-21 23:00 UTC
```

Entry signal at completed mark close. Execution at next hour trade open.

### Long spread

Condition:

```text
z_signal <= -2.25
```

Position:

```text
long A
short B
```

### Short spread

Condition:

```text
z_signal >= +2.25
```

Position:

```text
short A
long B
```

Position notionals at entry:

```text
N_A = G / (1 + abs(beta_entry))
N_B = abs(beta_entry) * G / (1 + abs(beta_entry))
```

Quantities:

```text
qty_A = N_A / trade_open_A
qty_B = N_B / trade_open_B
```

Exit at the next hour trade open when the first condition occurs:

```text
1. abs(z_signal) <= 0.25
2. long spread and z_signal <= -3.75
3. short spread and z_signal >= +3.75
4. trade P&L including fees and funding <= -0.75% of entry equity
5. trade age >= min(240, max(48, ceil(4 * half_life))) hours
6. Monday formation deselects or rejects the pair
7. either leg is invalid for execution
8. terminal liquidation time is reached
```

After exit:

```text
cooldown = 24 full hours
```

---

## 8. Sizing and portfolio caps

At entry, compute 60-day daily volatility of the unit-gross spread:

```text
w_A = 1 / (1 + abs(beta_entry))
w_B = abs(beta_entry) / (1 + abs(beta_entry))

unit_hourly_return = w_A * log_return_A - w_B * log_return_B
```

Aggregate to non-overlapping UTC daily returns over the last 60 days.

Let:

```text
sigma_day = sample standard deviation of unit daily returns
equity = current account equity at signal close
```

Gross notional:

```text
G = min(
    0.25 * equity,
    (0.0060 * equity) / (2.33 * sigma_day)
)
```

Reject the entry if `sigma_day` is missing, zero, or non-finite.

Before execution, enforce:

```text
portfolio gross exposure after entry <= 100% of equity
absolute exposure per symbol after entry <= 35% of equity
open pair count after entry <= 4
```

When simultaneous entries occur, sort by:

```text
abs(z_signal) - 2.25
```

descending. Enter sequentially. If caps block a pair, do not resize it. It waits for the next hour.

---

## 9. Costs, funding, and event ordering

Every executed leg pays:

```text
10 bps * executed notional
```

Entry of a two-leg spread costs:

```text
20 bps of gross pair notional
```

Full round trip costs:

```text
40 bps of gross pair notional
```

Hourly event order:

```text
1. Apply funding to positions open immediately before the hour timestamp.
2. Execute scheduled opens and closes at trade_open.
3. Update mark-to-market equity using mark_close.
4. Generate signals from the completed mark_close.
5. Schedule new orders for next hour.
```

Funding cashflow per leg:

```text
side = +1 for long, -1 for short
funding_cashflow = -side * funding_rate * abs(quantity) * mark_price_at_funding
```

So positive funding charges longs and pays shorts.

---

## 10. Backtest engine

Implement an event-driven hourly loop.

The backtester state must contain:

```text
timestamp
cash
equity
open_positions
pending_orders
cooldowns
current_selected_pairs
formation_log
trade_log
funding_log
fee_log
exposure_by_symbol
hourly_equity_curve
hourly_returns
```

No vectorized shortcut is allowed for trade lifecycle logic.

The main loop:

```text
for each hourly timestamp:
    apply_funding()
    execute_pending_orders()
    mark_to_market()
    run_monday_formation_if_needed()
    close_invalid_or_deselected_pairs()
    check_exit_rules()
    check_entry_rules()
    write_hourly_state()
```

At `2026-01-01 00:00 UTC`, close any remaining open positions. This terminal liquidation is included in final P&L.

---

## 11. Output files

Each run writes exactly this directory:

```text
runs/CETUS-8_LOCKED_20200104_20251231/
  config_used.yaml
  config_sha256.txt
  raw_manifest_snapshot.parquet
  clean_data_manifest.parquet

  equity_curve.csv
  hourly_positions.csv
  trades.csv
  orders.csv
  funding.csv
  fees.csv
  formation_log.csv
  pair_week_log.csv
  exposure_by_symbol.csv
  exceptions.csv

  metrics.json
  cpcv_metrics.csv
  synthetic_ou_metrics.csv
  pair_attribution.csv
  regime_attribution.csv

  report.md
```

No output file may be overwritten. A repeated run with the same config creates a new timestamped run directory.

---

## 12. Metrics

Compute exactly these metrics:

```text
total_return
annualized_return
annualized_volatility
annualized_sharpe
sortino
psr_0
dsr_trial_count_1
max_drawdown
time_under_water
return_on_cost
gross_turnover
net_turnover
hit_rate
average_win
average_loss
win_loss_ratio
average_holding_period_hours
median_holding_period_hours
fee_pnl
funding_pnl
gross_trading_pnl
net_pnl
btc_correlation
eth_correlation
pair_pnl
pair_sharpe
pair_drawdown
pair_hit_rate
regime_pnl
```

For the locked baseline:

```text
trial_count = 1
```

PBO is not a tuning metric because there is no strategy selection among variants. Record:

```json
"pbo_applicable": false,
"pbo_reason": "single locked strategy; no in-sample strategy selection"
```

Do not invent a PBO value.

---

## 13. CPCV diagnostic

CPCV is diagnostic only.

Use the post-warm-up hourly return series from:

```text
2021-01-04 00:00 UTC
```

through:

```text
2025-12-31 23:00 UTC
```

Partition it into exactly 12 contiguous blocks with equal numbers of hours, assigning remainder hours to the earliest blocks.

For each of the `C(12, 2) = 66` test-block combinations:

```text
1. Select the two test blocks.
2. Remove trade returns from any trade whose [entry_time, exit_time] overlaps the 10-day purge window around either test block.
3. Remove trade returns from any trade whose [entry_time, exit_time] overlaps the 2-day post-test embargo window.
4. Concatenate the remaining test-block returns in chronological order.
5. Compute Sharpe, Sortino, max drawdown, return-on-cost, hit rate, average holding period, skewness, kurtosis, and turnover.
```

Do not use CPCV to change parameters.

Deployment diagnostic passes only when:

```text
median CPCV Sharpe > 0.75
25th percentile CPCV Sharpe > 0.00
```

---

## 14. Synthetic OU stress diagnostic

For every selected pair-week in the primary backtest:

```text
1. Use the exact Kalman spread series from that pair-week.
2. Fit discrete OU/AR(1) parameters.
3. Convert AR(1) to OU half-life and volatility.
4. Simulate 10,000 synthetic spread paths with the same number of hours as the realized pair-week.
5. Apply the same z-entry, z-exit, z-stop, time-stop, and cost rules.
6. Store Sharpe, drawdown, hit rate, and return-on-cost.
```

No synthetic result changes the strategy.

---

## 15. Unit and integration tests

Create mandatory tests before running the full backtest.

Test files:

```text
tests/test_config_lock.py
tests/test_data_schema.py
tests/test_gap_rules.py
tests/test_cointegration.py
tests/test_holm_bonferroni.py
tests/test_johansen_rank.py
tests/test_half_life.py
tests/test_kalman.py
tests/test_signals.py
tests/test_sizing.py
tests/test_portfolio_caps.py
tests/test_funding_signs.py
tests/test_execution_ordering.py
tests/test_trade_lifecycle.py
tests/test_cpcv.py
tests/test_report_outputs.py
```

Acceptance requirements:

```text
pytest must pass 100%.
No test may use downloaded live data.
Synthetic fixtures must be deterministic with fixed random seeds.
The same backtest run must produce identical metrics.json on repeat execution.
```

---

## 16. Command sequence

Use exactly this CLI sequence:

```bash
python -m cetus8.cli validate-config configs/cetus8_locked.yaml

python -m cetus8.cli download-data \
  --config configs/cetus8_locked.yaml

python -m cetus8.cli normalize-data \
  --config configs/cetus8_locked.yaml

python -m cetus8.cli validate-data \
  --config configs/cetus8_locked.yaml

python -m cetus8.cli run-backtest \
  --config configs/cetus8_locked.yaml

python -m cetus8.cli run-diagnostics \
  --config configs/cetus8_locked.yaml \
  --run latest

python -m cetus8.cli build-report \
  --config configs/cetus8_locked.yaml \
  --run latest
```

No other command is part of the locked implementation.

---

## 17. Deployment decision

The final report has exactly one status:

```text
DEPLOYABLE
```

or:

```text
NOT_DEPLOYABLE
```

The strategy is `DEPLOYABLE` only if all conditions are true:

```text
annualized_sharpe > 1.00
PSR[0] > 0.975
DSR > 0.95
max_drawdown_abs < 0.15
return_on_cost > 2.0
abs(correlation_to_BTCUSDT) < 0.25
abs(correlation_to_ETHUSDT) < 0.25
median_CPCV_sharpe > 0.75
p25_CPCV_sharpe > 0.00
all mandatory output files exist
no unresolved execution exceptions exist
```

Otherwise the status is `NOT_DEPLOYABLE`.

No automatic research trials are launched. No parameter is changed. The locked result stands.

---

## The main improvements over your attempt

The ambiguous pieces are removed:

```text
“research-trial parameter files” -> removed from locked implementation
“where feasible” bookTicker -> replaced by mandatory bookTicker coverage rule
“if it passes / if it fails” -> replaced by DEPLOYABLE / NOT_DEPLOYABLE report
“preferably above 1.0 / ideally under 15%” -> replaced by hard thresholds
“historical status/delist uncertainty” -> replaced by deterministic data-validity rules
“PBO” for one strategy -> replaced by pbo_applicable=false, trial_count=1
“possible variants” -> removed
```

This is now a true **clé en main** implementation plan: one config, one strategy, one data contract, one formation pipeline, one backtest engine, one diagnostic protocol, one deployment decision.

[1]: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Kline-Candlestick-Data "Kline Candlestick Data | Binance Open Platform"
[2]: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Mark-Price-Kline-Candlestick-Data "Mark Price Kline Candlestick Data | Binance Open Platform"
[3]: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History "Get Funding Rate History | Binance Open Platform"
[4]: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Exchange-Information "Exchange Information | Binance Open Platform"
[5]: https://github.com/binance/binance-public-data "GitHub - binance/binance-public-data: Details on how to get Binance public data · GitHub"
[6]: https://data.binance.vision/?prefix=data%2Ffutures%2Fum%2Fdaily%2FbookTicker%2F&utm_source=chatgpt.com "Binance Data Collection"
[7]: https://www.binance.com/sv/support/faq/detail/360033525031 "Introduction to Binance Futures Funding Rates | Binance Futures,What is funding rate,Binance Futures Funding Rates"
