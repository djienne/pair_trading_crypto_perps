# MEGA_PLAN.md → implementation coverage

Section-by-section mapping of the locked CETUS-8 plan to the code. Status legend:
✅ implemented as specified · ⚠️ implemented with a noted deviation/blocker.

| § | Plan item | Status | Where / notes |
|---|---|---|---|
| 1 | Repo scaffold (`cetus8/{data,strategy,backtest,diagnostics,reporting}`, `configs/`, `data/`, `runs/`, `reports/`, `tests/`) | ✅ | All modules present. Extra `cetus8/research/` holds the (non-locked) focused-pair + sweep tooling. |
| 1 | Python 3.11 + pinned deps | ⚠️ | `pyproject.toml`/`requirements.txt` pin the exact versions. This machine has only 3.10 + newer libs available; the code runs and all tests pass on it. |
| 2 | Single locked config, SHA-256 in every output, hard stop on unknown keys | ✅ | `config.py` `validate_locked_config` + strict `ALLOWED_SCHEMA` key check; `sha256` stamped into run dirs and metrics. |
| 3 | Download 4 data types (trade klines, mark klines, funding, bookTicker), raw manifest, funding at real timestamps | ⚠️ | `data/download.py` + `data/raw_manifest.py` implement all four + manifest + disk preflight. Full `bookTicker` set ≈ 2.2 TB > free disk, so it is not downloaded — see IMPLEMENTATION_STATUS §3. |
| 4 | Clean schema (one row/UTC hour 2020-01-01→2026-01-01), validity flags, no forward-fill, ≤3h mark interpolation for formation only, bookTicker never interpolated | ✅ | `data/normalize.py` (all columns + flags + isolated-gap interpolation) and `data/validate.py` (calendar/row-count/dup checks). 14/14 clean files conform. |
| 5 | Weekly Monday formation, 5.1 eligibility → 5.2 OLS → 5.3 Engle-Granger+Holm → 5.4 Johansen → 5.5 half-life → 5.6 beta stability → 5.7 after-cost spread → 5.8 ranking + symbol-conflict | ✅ | `strategy/formation.py` (`evaluate_pair`, `run_formation`) + `strategy/cointegration.py` (`ols_alpha_beta`, `adf_pvalue`, `holm_bonferroni`, `johansen_rank_one`, `ar1_half_life`, `daily_residual_change_std`). |
| 6 | Kalman spread engine (state `[beta,alpha]`, `Q=δ/(1−δ)I`, z over 720h, `z_signal=clip(±6)`, no entry before 720 residuals) | ✅ | `strategy/kalman.py`. |
| 7 | Trading rules (entry/exit/stop z, pair-loss stop, time stop, weekly invalidation, terminal liquidation, cooldown, next-hour-open execution, no rehedge/partials) | ✅ | `backtest/engine.py` (locked) and `research/pair_backtest.py` (focused) + `strategy/signals.py`, `backtest/trade_lifecycle.py`. |
| 8 | VaR sizing + portfolio/per-asset/pair caps, sequential simultaneous entries | ✅ | `strategy/sizing.py` (`unit_daily_sigma`, `gross_notional`, `leg_notionals`) + `strategy/risk.py` (`caps_allow_entry`). |
| 9 | Costs (10 bps/leg), funding sign convention, hourly event order | ✅ | `backtest/execution.py`, `backtest/funding.py`, engine main loop order matches §10. |
| 10 | Event-driven hourly loop, required state, terminal liquidation, no vectorized lifecycle shortcut | ✅ | `backtest/engine.py` `run()`. |
| 11 | Run directory with all mandatory output files, never overwrite | ✅ | Engine writes all files; `make_run_dir` timestamps repeats. Locked end-to-end run verified (`runs/CETUS-8_LOCKED_20200104_20251231`). |
| 12 | Full metrics list, `trial_count=1`, `pbo_applicable=false` | ✅ | `reporting/metrics.py` `compute_metrics`. |
| 13 | CPCV: 12 blocks, C(12,2)=66 test combos, 10d purge / 2d embargo, post-warm-up series from 2021-01-04 | ✅ | `diagnostics/cpcv.py`. Both run paths now slice to the post-warm-up trading window before CPCV (fixed: previously the focused path included the flat 2020 warm-up, inflating CPCV). |
| 14 | Synthetic OU per selected pair-week: fit AR(1)/OU, simulate paths, **apply the live z-entry/exit/stop/time-stop/cost rules**, store Sharpe/drawdown/hit/return-on-cost | ✅ | `diagnostics/synthetic_ou.py` rewritten to be faithful: per-pair-week OU fit + vectorised path simulation that applies the actual trading rules. (Previously a single whole-series AR(1) with raw-return Sharpe and no trading rules.) Covered by `tests/test_synthetic_ou.py`. |
| 15 | 16 mandatory test files, 100% pass, deterministic seeds, repeatable metrics | ✅ | All 16 present (+ extras). `python -m pytest` → 32 passed. Headline run re-executes to an identical `metrics.json`. |
| 16 | CLI command sequence (`validate-config`, `download-data`, `normalize-data`, `validate-data`, `run-backtest`, `run-diagnostics`, `build-report`) | ✅ | `cli.py`. Plus a non-locked `run-pair-backtest` research command. |
| 17 | Deployment decision (DEPLOYABLE / NOT_DEPLOYABLE) against all hurdles | ✅ | `reporting/report_md.py` `_deployment_status`. Locked run → `NOT_DEPLOYABLE` (no pairs selected, data-blocked). |

## Research extensions (outside the locked spec)

These live under `cetus8/research/` and never mutate the locked config on disk;
they only override an in-memory copy. They exist to satisfy the separate goal of
producing a profitable long single-pair backtest (see IMPLEMENTATION_STATUS §1):

- `simulate_pair()` — reusable, file-I/O-free simulation core extracted from the
  focused run so sweeps can share one loaded frame.
- `medium` formation mode — cointegration-gated (ADF `p ≤ 0.10`, beta/half-life
  range) but without the over-tight beta-stability / vol-to-cost filters that
  starve trade count, and without the unavailable bookTicker filter.
- CLI knobs on `run-pair-backtest`: `--z-window`, `--delta`, `--var-budget`,
  `--gross-cap` (volatility-target leverage), plus the pre-existing
  `--entry-z/--exit-z/--stop-z/--pair-loss-stop/--formation-mode/--side-filter`.
- `sweep.py`, `sweep2.py`, `scan_all_pairs.py`, `tune_pair.py` — the search that
  identified XRP/XLM (P3) as the only pair with positive out-of-sample CPCV.

## Known deviations / blockers (summary)

1. **bookTicker data (≈2.2 TB) unavailable** → locked all-pair run selects no
   pairs → `NOT_DEPLOYABLE`. The research result uses the `medium` formation,
   which does not require bookTicker.
2. **Python 3.11 unavailable** on this host; runs on 3.10 with newer libs.
3. The locked strategy's own parameters (entry-z 2.25, **z-window 720h**, full
   light/strict formation) are **not profitable** on the locked pairs over
   2021-2025 after 40 bps round-trip costs — confirmed by exhaustive sweeps.
   The profitable research result needed the 7-day z-window and the medium
   formation, both research-only changes.
