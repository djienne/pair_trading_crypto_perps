from __future__ import annotations

from pathlib import Path

import pandas as pd


def plot_equity(equity_curve: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pd.to_datetime(equity_curve["timestamp"]), equity_curve["equity"])
    ax.set_title("CETUS-8_LOCKED Equity")
    ax.set_ylabel("USDT")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_equity_and_drawdown(
    equity_curve: pd.DataFrame,
    out: Path,
    title: str,
    stats: dict | None = None,
    start: pd.Timestamp | None = None,
) -> Path:
    """Two-panel equity + drawdown chart with a key-metrics box, for the README /
    run report. ``stats`` keys are rendered verbatim into a top-left text box."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    df = equity_curve.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if start is not None:
        df = df[df["timestamp"] >= start]
    df = df.reset_index(drop=True)
    ts = df["timestamp"]
    eq = df["equity"].astype(float)
    dd = (eq / eq.cummax() - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(ts, eq / 1e6, color="#1b6ca8", lw=1.6)
    ax1.fill_between(ts, eq / 1e6, eq.iloc[0] / 1e6, color="#1b6ca8", alpha=0.08)
    ax1.set_ylabel("Equity (M USDT)")
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.25)

    if stats:
        text = "\n".join(f"{k}: {v}" for k, v in stats.items())
        ax1.text(
            0.012, 0.97, text, transform=ax1.transAxes, va="top", ha="left",
            fontsize=9, family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#bbbbbb", alpha=0.9),
        )

    ax2.fill_between(ts, dd, 0.0, color="#c0392b", alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.25)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
