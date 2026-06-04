from __future__ import annotations

import math

import numpy as np
import pandas as pd

from cetus8.constants import ROUND_TRIP_LOG_COST


def fit_ar1(spread: pd.Series) -> dict[str, float]:
    s = spread.dropna().to_numpy(dtype=float)
    if len(s) < 3:
        return {"rho": math.nan, "mu": math.nan, "sigma": math.nan, "half_life": math.nan, "stationary_std": math.nan}
    prev = s[:-1]
    curr = s[1:]
    xmat = np.column_stack([np.ones(len(prev)), prev])
    c, rho = np.linalg.lstsq(xmat, curr, rcond=None)[0]
    mu = c / (1.0 - rho) if rho != 1.0 else math.nan
    resid = curr - c - rho * prev
    sigma = float(resid.std(ddof=1))
    half_life = -math.log(2.0) / math.log(rho) if 0.0 < rho < 1.0 else math.nan
    stationary_std = sigma / math.sqrt(1.0 - rho * rho) if -1.0 < rho < 1.0 else math.nan
    return {"rho": float(rho), "mu": float(mu), "sigma": sigma, "half_life": float(half_life), "stationary_std": float(stationary_std)}


def simulate_ar1(params: dict[str, float], n_steps: int, n_paths: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rho = params["rho"]
    mu = params["mu"]
    sigma = params["sigma"]
    paths = np.zeros((n_paths, n_steps), dtype=float)
    paths[:, 0] = mu
    noise = rng.normal(0.0, sigma, size=(n_paths, n_steps))
    for i in range(1, n_steps):
        paths[:, i] = mu + rho * (paths[:, i - 1] - mu) + noise[:, i]
    return paths


def _time_stop_hours(half_life: float, min_hours: int, max_hours: int, multiplier: float) -> int:
    if not math.isfinite(half_life):
        return max_hours
    return int(min(max_hours, max(min_hours, math.ceil(multiplier * half_life))))


def _simulate_pair_week(
    spread_series: pd.Series,
    paths_per_week: int,
    seed: int,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    min_time_stop: int,
    max_time_stop: int,
    time_stop_mult: float,
    round_trip_cost: float,
) -> dict | None:
    """Simulate one pair-week of synthetic OU spread paths and apply the live
    z-entry / z-exit / z-stop / time-stop / cost rules to each path (vectorised).

    Returns aggregate Sharpe, drawdown, hit-rate and return-on-cost across paths.
    """
    params = fit_ar1(spread_series)
    rho, mu, sigma = params["rho"], params["mu"], params["sigma"]
    stat_std = params["stationary_std"]
    n_steps = int(len(spread_series))
    if (
        n_steps < 8
        or not np.isfinite(rho)
        or not (0.0 < rho < 1.0)
        or not np.isfinite(stat_std)
        or stat_std <= 0
    ):
        return None
    n_paths = int(paths_per_week)
    paths = simulate_ar1(params, n_steps=n_steps, n_paths=n_paths, seed=seed)  # (N, T)
    z = (paths - mu) / stat_std
    absz = np.abs(z)
    time_stop = _time_stop_hours(params["half_life"], min_time_stop, max_time_stop, time_stop_mult)

    cols = np.arange(n_steps)
    entered_mask = absz >= entry_z
    has_entry = entered_mask.any(axis=1)
    entry_idx = entered_mask.argmax(axis=1)  # first entry; meaningful only where has_entry
    rows = np.arange(n_paths)
    z_at_entry = z[rows, entry_idx]
    # long spread (side=+1) when z<=-entry (spread low, expect rise); short (side=-1) when z>=+entry
    side = np.where(z_at_entry <= 0, 1.0, -1.0)

    mean_exit = absz <= exit_z
    stop_long = z <= -stop_z
    stop_short = z >= stop_z
    stop_exit = np.where(side[:, None] == 1.0, stop_long, stop_short)
    age = cols[None, :] - entry_idx[:, None]
    time_exit = age >= time_stop
    exit_cond = mean_exit | stop_exit | time_exit
    # only allow exits strictly after the entry bar
    exit_cond = exit_cond & (cols[None, :] > entry_idx[:, None])
    has_exit = exit_cond.any(axis=1)
    exit_idx = np.where(has_exit, exit_cond.argmax(axis=1), n_steps - 1)

    s_entry = paths[rows, entry_idx]
    s_exit = paths[rows, exit_idx]
    gross = side * (s_exit - s_entry)
    net = gross - round_trip_cost
    net = np.where(has_entry, net, 0.0)
    gross = np.where(has_entry, gross, 0.0)

    entered = net[has_entry]
    if entered.size == 0:
        return {
            "hours": n_steps,
            "rho": rho,
            "half_life": params["half_life"],
            "sigma": sigma,
            "paths": n_paths,
            "entry_fraction": 0.0,
            "sharpe": 0.0,
            "drawdown_p05": 0.0,
            "hit_rate": 0.0,
            "return_on_cost": 0.0,
        }
    std = float(entered.std(ddof=1)) if entered.size > 1 else 0.0
    sharpe = float(entered.mean() / std) if std > 0 else 0.0
    gross_entered = gross[has_entry]
    return {
        "hours": n_steps,
        "rho": float(rho),
        "half_life": params["half_life"],
        "sigma": float(sigma),
        "paths": n_paths,
        "entry_fraction": float(has_entry.mean()),
        "sharpe": sharpe,
        "drawdown_p05": float(np.quantile(entered, 0.05)),
        "hit_rate": float((entered > 0).mean()),
        "return_on_cost": float(gross_entered.mean() / round_trip_cost) if round_trip_cost > 0 else float("nan"),
    }


def synthetic_ou_kwargs_from_config(config) -> dict:
    """Build the synthetic-OU trading-rule kwargs from a LockedConfig so the
    diagnostic uses exactly the live z-entry/exit/stop and time-stop rules."""
    t = config.data["trading"]
    return {
        "paths_per_week": int(config.data["diagnostics"]["synthetic_ou_paths_per_pair_week"]),
        "entry_z": float(t["entry_z_abs"]),
        "exit_z": float(t["exit_z_abs"]),
        "stop_z": float(t["stop_z_abs"]),
        "min_time_stop": int(t["min_time_stop_hours"]),
        "max_time_stop": int(t["max_time_stop_hours"]),
        "time_stop_mult": float(t["time_stop_half_life_multiplier"]),
    }


def synthetic_ou_from_spreads(
    spreads: pd.DataFrame,
    paths_per_week: int = 10_000,
    seed: int = 42,
    entry_z: float = 2.25,
    exit_z: float = 0.25,
    stop_z: float = 3.75,
    min_time_stop: int = 48,
    max_time_stop: int = 240,
    time_stop_mult: float = 4.0,
    round_trip_cost: float = ROUND_TRIP_LOG_COST,
) -> pd.DataFrame:
    """MEGA_PLAN section 14: for every selected pair-week, fit a discrete OU/AR(1)
    to the realised Kalman spread, simulate synthetic spread paths over the same
    number of hours, apply the live trading rules, and store Sharpe / drawdown /
    hit-rate / return-on-cost. Diagnostic only; never feeds back into the strategy.
    """
    columns = [
        "pair_id",
        "week_start",
        "hours",
        "paths",
        "rho",
        "half_life",
        "sigma",
        "entry_fraction",
        "sharpe",
        "drawdown_p05",
        "hit_rate",
        "return_on_cost",
    ]
    if spreads is None or spreads.empty or "spread" not in spreads:
        return pd.DataFrame(columns=columns)
    df = spreads.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.dropna(subset=["spread"]).sort_values("timestamp")
    if df.empty:
        return pd.DataFrame(columns=columns)
    if "pair_id" not in df.columns:
        df["pair_id"] = "PAIR"
    # pair-week = Monday-anchored formation week
    df["week_start"] = (df["timestamp"] - pd.to_timedelta(df["timestamp"].dt.weekday, unit="D")).dt.floor("D")
    rows: list[dict] = []
    week_index = 0
    for (pair_id, week_start), grp in df.groupby(["pair_id", "week_start"], sort=True):
        week_index += 1
        result = _simulate_pair_week(
            grp["spread"],
            paths_per_week=paths_per_week,
            seed=seed + week_index,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            min_time_stop=min_time_stop,
            max_time_stop=max_time_stop,
            time_stop_mult=time_stop_mult,
            round_trip_cost=round_trip_cost,
        )
        if result is None:
            continue
        rows.append({"pair_id": pair_id, "week_start": str(week_start), **result})
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows)[columns]
