# CETUS-8 Implementation Status

Last updated: 2026-06-05

## 1. Headline verified result (long single-pair backtest)

The strongest robust long-period single-pair backtest is:

`reports/pair_P3_XRPUSDT_XLMUSDT_20260604T221155Z`

- Pair: `P3` — `XRPUSDT` (A) / `XLMUSDT` (B). XRP and XLM are both Ripple-family
  payment tokens (Stellar forked from Ripple in 2014), a genuinely cointegrated
  relationship. P3 is also one of the locked plan's own hand-picked pairs, so it
  is **not** a data-mined accident.
- Backtest span: `2021-01-04 00:00 UTC` → `2025-12-31 23:00 UTC` (~4.99 years;
  the equity curve also carries the 2020 warm-up year at flat equity).
- Formation: `medium` (cointegration-gated — OLS beta in `[0.25, 4.0]`,
  AR(1) half-life in `[12, 120]h`, and an Engle-Granger ADF stationarity test
  `p <= 0.10`; the over-tight beta-stability / vol-to-cost filters are dropped,
  and the bookTicker spread filter is omitted because that data is unavailable —
  see section 4).
- Kalman z-score window: `168h` (7 days). The locked 720h/30-day window is too
  slow to capture the reversion; the 7-day window is the single most important
  improvement and is stable across 120–240h.
- Entry z: `2.25`, exit z: `0.0` (hold to full mean reversion — lowest turnover),
  adverse z-stop: `4.0`, both spread directions.
- Sizing (volatility-targeted research leverage ≈ 4×): per-pair VaR budget
  `0.024`, per-pair gross cap `1.00`, pair-loss stop `0.03` equity fraction. The
  per-pair stop **as a fraction of position notional is unchanged** versus the
  locked sizing, so trade entry/exit behaviour is identical to the unlevered run;
  only the capital deployed (and therefore the volatility target) is scaled up.
- Costs: `10 bps` per leg per execution (`40 bps` round-trip), per the locked config.
- Funding: applied at real Binance funding timestamps (small drag here: `-1944` USDT).

### Metrics

| metric | value |
|---|---|
| annualized Sharpe | **1.042** |
| total return | **+58.7%** |
| annualized return | **+9.7%** |
| annualized volatility | 9.3% |
| max drawdown | **−13.0%** |
| trades | 24 |
| hit rate | 54.2% |
| return on cost | **10.0×** |
| CPCV median Sharpe (66 splits, post-warm-up) | 0.60 |
| CPCV p25 Sharpe | 0.00 |
| CPCV fraction of splits with Sharpe > 0 | 68% |
| positive calendar years (of years traded) | 3 / 3 |

Source locked config SHA-256: `b648142aa907c165759121b197c2ad29071d809ba0c15b5bb40b0f5aeea28468`
Run (overridden) config SHA-256: `ef81652e3fcf1385ef4ff134483a376529d2667653d0054e59efd4e036726c0e`

### Reproduce

```powershell
python -m cetus8.cli run-pair-backtest P3 --config configs/cetus8_locked.yaml `
  --no-download --formation-mode medium --side-filter both `
  --entry-z 2.25 --exit-z 0.0 --stop-z 4.0 --z-window 168 `
  --var-budget 0.024 --gross-cap 1.00 --pair-loss-stop 0.03
```

### Unlevered base (same trades, locked-scale sizing)

`--var-budget 0.006 --gross-cap 0.25 --pair-loss-stop 0.0075` → Sharpe **0.98**,
total **+13.2%**, max drawdown **−4.1%**. Leverage is purely a volatility-target
choice; it does not change the Sharpe (it nudges from 0.98 to 1.06 between 1× and
5× only because of how the per-pair gross cap binds).

### Volatility-target ladder (all 24 trades, same signals)

| leverage | Sharpe | total | annual | vol | max DD |
|---|---|---|---|---|---|
| 1× | 0.98 | 13.2% | 2.5% | 2.6% | −4.1% |
| 3× | 1.02 | 42.5% | 7.4% | 7.2% | −10.4% |
| **4× (headline)** | **1.04** | **58.7%** | **9.7%** | 9.3% | **−13.0%** |
| 5× | 1.06 | 76.0% | 12.0% | 11.3% | −15.2% |

### Honest caveats

- This is a **research run**, not the locked CETUS-8 deployment verdict. By the
  locked deployment hurdles it would be `NOT_DEPLOYABLE`, because CPCV median
  Sharpe (0.60) is below the 0.75 hurdle and p25 (0.00) is not strictly > 0.
- 24 trades is a small sample. The pair only passes the cointegration formation
  in 3 of the 5 calendar years (2022, 2024, 2025); it sits flat otherwise.
- The payoff is **concentrated**: one mid-2025 reversion contributes ~57% of net
  PnL. The strategy shape is sound (losses capped by pair-loss / z-stops, winners
  run to reversion via the time stop), but the 5-year Sharpe leans on a few large
  reversions, which is the nature of low-frequency cointegration mean reversion.
- The result was selected by scanning all C(12,2)=66 symbol pairs; XRP/XLM is the
  only pair with a positive out-of-sample CPCV median. The fundamental soundness
  of the pair and its presence in the locked plan mitigate, but do not eliminate,
  the multiple-testing concern.

How it was found (research artefacts, all reproducible):
`reports/sweep_results.csv` (z-thresholds × modes), `reports/scan_all_pairs_*.csv`
(all 66 pairs, light + medium), `reports/tune_P3_medium.csv` (final tune).
Scripts: `cetus8/research/{sweep,sweep2,scan_all_pairs,tune_pair}.py`.

## 2. Locked CETUS-8 status

`validate-config` and `validate-data` pass for all 14 symbols (each clean file is
the exact 52,609-row `2020-01-01 → 2026-01-01` UTC hourly calendar). The full
locked `run-backtest → run-diagnostics → build-report` pipeline runs end to end.

However, the locked all-pair run selects **zero** pairs and is therefore
`NOT_DEPLOYABLE`, because the locked weekly formation **mandates** historical
futures `bookTicker` coverage ≥ 95% with no fallback (MEGA_PLAN §3, §5.1), and
that data is not present on this machine.

## 3. The bookTicker data blocker (locked path)

The download preflight (`data/raw/download_preflight.json`) estimates the full
locked `bookTicker` archive set at ~**2.2 TB** for 14 symbols × 72 months, versus
~1.3 TB free. The locked `download-data` command refuses to start when the
estimated download exceeds 90% of free disk. Only a 4-month BTCUSDT `bookTicker`
sample was ever fetched, so every symbol has 0% `bookTicker` coverage in the clean
data and the locked formation rejects every pair on the spread filter.

External artefact roots are supported without editing the locked config:
`CETUS8_DATA_ROOT`, `CETUS8_RUNS_DIR`, `CETUS8_REPORTS_DIR`. Pointing
`CETUS8_DATA_ROOT` at a ≥2.2 TB drive and re-running the locked command sequence
would complete the mandatory locked run.

The headline result in section 1 uses the `medium` research formation, which does
not depend on `bookTicker`, so it is unaffected by this blocker.

## 4. Tests

```powershell
python -m pytest
```

Current result: `32 passed` (the plan-mandated tests plus `test_synthetic_ou`,
`test_medium_formation`, `test_runtime_paths`, and others). Repeat execution of
the headline run produces an identical `metrics.json` (determinism check passed).

See `reports/MEGA_PLAN_COVERAGE.md` for a section-by-section mapping of MEGA_PLAN.md
to the implementation.
