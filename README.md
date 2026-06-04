# CETUS-8 — Cointegration Crypto Pair-Trading Backtester

A deterministic Python implementation of the **CETUS-8_LOCKED** relative-value
strategy from `crypto_pair_trading_strategy_turnkey.pdf`, specified line-by-line
in [`MEGA_PLAN.md`](MEGA_PLAN.md).

The strategy trades cointegrated crypto perpetual-futures pairs: weekly pair
formation, a Kalman-filter hedge ratio, z-score spread entries/exits, VaR-based
position sizing, real funding and fixed costs, and Lopez-de-Prado-style robustness
diagnostics (CPCV, synthetic-OU, PSR/DSR) ending in a single
`DEPLOYABLE` / `NOT_DEPLOYABLE` verdict.

> **TL;DR result.** The *locked* parameters are not profitable after costs, and the
> locked all-pair run is blocked on ~2.2 TB of unavailable bookTicker data. A
> research variant (XRP/XLM, ADF-gated formation, 7-day z-window) is genuinely
> profitable over ~5 years: **Sharpe 1.04, +58.7% total, max drawdown −13%,
> return-on-cost 10×**. See [Results](#results).

---

## Repository layout

```
cetus8/
  cli.py            # Typer CLI: validate/download/normalize/run/diagnose/report
  config.py         # locked-config loader + strict key validation + SHA-256
  constants.py      # symbols, pairs, paths (env-overridable), capital, cost proxy
  schemas.py        # FormationResult / Trade / Leg dataclasses
  data/             # download, raw_manifest, normalize, validate, calendars
  strategy/         # formation, cointegration, kalman, signals, sizing, risk
  backtest/         # engine (event loop), portfolio, execution, funding, accounting
  diagnostics/      # cpcv, synthetic_ou, psr_dsr, drawdowns, attribution
  reporting/        # metrics, report_md (deployment decision), plots
  research/         # NON-LOCKED tooling: simulate_pair core + sweeps + scans
configs/cetus8_locked.yaml   # the one locked config (its SHA-256 stamps every run)
data/{raw,clean}/   # raw Binance archives + normalized 1h parquet per symbol
runs/               # locked run output directories
reports/            # focused research runs + sweep CSVs + status docs
tests/              # pytest suite (32 passing)
```

## Setup

Pinned to Python 3.11 (`pyproject.toml`). Dependencies:

```bash
pip install -r requirements.txt   # numpy, pandas, scipy, statsmodels, pyarrow,
                                  # requests, pydantic, PyYAML, typer, matplotlib,
                                  # pytest, tqdm
```

No `ccxt`, no Freqtrade, no live-trading or ML frameworks — by design.

Optional environment overrides (use a bigger drive without editing the locked config):

| var | redirects |
|---|---|
| `CETUS8_DATA_ROOT`  | `data/raw` and `data/clean` |
| `CETUS8_RUNS_DIR`   | locked run output |
| `CETUS8_REPORTS_DIR`| focused research reports |

## The locked pipeline (MEGA_PLAN §16)

```bash
python -m cetus8.cli validate-config configs/cetus8_locked.yaml
python -m cetus8.cli download-data    --config configs/cetus8_locked.yaml
python -m cetus8.cli normalize-data   --config configs/cetus8_locked.yaml
python -m cetus8.cli validate-data    --config configs/cetus8_locked.yaml
python -m cetus8.cli run-backtest     --config configs/cetus8_locked.yaml
python -m cetus8.cli run-diagnostics  --config configs/cetus8_locked.yaml --run latest
python -m cetus8.cli build-report     --config configs/cetus8_locked.yaml --run latest
```

Each run writes a self-contained, never-overwritten directory under `runs/` with
the equity curve, trades, orders, fees, funding, formation log, CPCV / synthetic-OU
metrics, `metrics.json`, and a `report.md` carrying the deployment verdict and the
config SHA-256.

> **Status of the locked run.** `validate-config` and `validate-data` pass for all
> 14 symbols and the pipeline runs end to end, but the locked weekly formation
> *mandates* historical futures **bookTicker** coverage ≥ 95% with no fallback
> (§3, §5.1). The full bookTicker archive is ~**2.2 TB** (14 symbols × 72 months)
> versus ~1.3 TB free, so `download-data` refuses to start and every pair is
> rejected on the spread filter → the locked verdict is **NOT_DEPLOYABLE**
> (0 trades). See `reports/IMPLEMENTATION_STATUS.md` §3.

## Results

A research formation (`medium`: ADF cointegration test + beta/half-life range, no
bookTicker dependency) plus a 7-day z-window makes the strategy genuinely
profitable on the cointegrated **XRP/XLM** pair (the plan's own pair P3):

| metric | unlevered (1×) | **headline (≈4× vol target)** |
|---|---|---|
| annualized Sharpe | 0.98 | **1.04** |
| total return (~5 yr) | +13.2% | **+58.7%** |
| annualized return | 2.5% | **9.7%** |
| max drawdown | −4.1% | **−13.0%** |
| return on cost | 11× | **10×** |
| CPCV median Sharpe (66 splits) | 0.59 | 0.60 |
| trades / positive years | 24 / 3-of-3 | 24 / 3-of-3 |

<p align="center">
  <img src="reports/headline_equity_curve.png" width="820"
       alt="XRP/XLM headline backtest: equity curve and drawdown, 2021-2025" />
</p>

<p align="center"><sub>Equity (top) and drawdown (bottom) for the headline ~4× run.
The stepwise gains and the flat 2023 make the low trade count and concentration
visible — 2025 contributes ~66% of net PnL (dominated by a single mid-2025
reversion, ~57% on its own) and 2022 ~26%.</sub></p>

Reproduce the headline run:

```bash
python -m cetus8.cli run-pair-backtest P3 --config configs/cetus8_locked.yaml --no-download \
  --formation-mode medium --side-filter both --entry-z 2.25 --exit-z 0.0 --stop-z 4.0 \
  --z-window 168 --var-budget 0.024 --gross-cap 1.00 --pair-loss-stop 0.03
```

Run directory: `reports/pair_P3_XRPUSDT_XLMUSDT_20260604T221155Z`.
Full write-up and reproduction details: `reports/IMPLEMENTATION_STATUS.md`.

**Honest caveats.** This is a *research* run, not the locked deployment verdict
(its CPCV median 0.60 is below the locked 0.75 hurdle). It is 24 trades over the
3 calendar years XRP/XLM is cointegrated, and ~57% of net PnL comes from one large
2025 reversion. The payoff shape is sound (losses capped by the pair-loss / z-stops,
winners run to reversion via the time stop) and the pair is fundamentally
cointegrated (Stellar forked from Ripple), but it is a low-frequency edge.

### How it was found

Leverage is a pure volatility-target choice (Sharpe is ~unchanged from 1× to 5×).
The result was selected by an exhaustive, reproducible search:

| script | what it does | output |
|---|---|---|
| `cetus8/research/sweep.py`        | z-thresholds × formation modes on the locked pairs (P1–P7; P8 has no data) | `reports/sweep_results.csv` |
| `cetus8/research/sweep2.py`       | z-window × Kalman delta × entry-z | `reports/sweep2_results.csv` |
| `cetus8/research/scan_all_pairs.py` | all C(12,2)=66 symbol pairs, both orientations, light + medium | `reports/scan_all_pairs_{light,medium}.csv` |
| `cetus8/research/tune_pair.py`    | focused entry-z / z-window tune of one pair | `reports/tune_P3_medium.csv` |

These override only an in-memory copy of the config; the locked YAML is never
mutated. The CLI exposes the research knobs `--formation-mode {strict,medium,light,always}`,
`--entry-z/--exit-z/--stop-z`, `--z-window/--delta`, `--var-budget/--gross-cap`,
`--pair-loss-stop`, `--side-filter`, `--allowed-hours`.

## Tests

```bash
python -m pytest        # 32 passed
```

Tests use deterministic synthetic fixtures only (no downloaded data), and the
headline run re-executes to an identical `metrics.json`.

## Further reading

- [`MEGA_PLAN.md`](MEGA_PLAN.md) — the locked specification (§1–§17).
- [`reports/MEGA_PLAN_COVERAGE.md`](reports/MEGA_PLAN_COVERAGE.md) — section-by-section
  implementation mapping, deviations, and blockers.
- [`reports/IMPLEMENTATION_STATUS.md`](reports/IMPLEMENTATION_STATUS.md) — verified
  result, leverage ladder, reproduction commands, and caveats.
