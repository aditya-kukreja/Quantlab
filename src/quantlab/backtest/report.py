"""Tearsheet plots and saved run folders."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import drawdown, format_metrics  # noqa: E402

INK, ACCENT, BENCH, GRID = "#1f2328", "#2f6fdf", "#9aa0a6", "#e6e8eb"


def tearsheet(result, benchmark: pd.Series | None = None, title: str = "Backtest",
              path: str | Path | None = None, n_trials: int = 1):
    r = result.returns
    eq = (1 + r).cumprod()
    fig = plt.figure(figsize=(12, 13), constrained_layout=True)
    gs = fig.add_gridspec(5, 2, height_ratios=[3, 1.3, 1.3, 2, 2])

    ax = fig.add_subplot(gs[0, :])
    ax.plot(eq.index, eq.values, color=ACCENT, lw=1.6, label="Strategy")
    if benchmark is not None:
        beq = (1 + benchmark.reindex(r.index).fillna(0)).cumprod()
        ax.plot(beq.index, beq.values, color=BENCH, lw=1.2, label="Benchmark")
    ax.set_yscale("log")
    ax.set_title(title, loc="left", fontsize=14, color=INK, fontweight="bold")
    ax.legend(frameon=False)
    ax.set_ylabel("Growth of 1 (log)")

    ax = fig.add_subplot(gs[1, :])
    dd = drawdown(eq)
    ax.fill_between(dd.index, dd.values * 100, 0, color="#d1453b", alpha=0.35, lw=0)
    ax.set_ylabel("Drawdown %")

    ax = fig.add_subplot(gs[2, :])
    roll = r.rolling(252).mean() / r.rolling(252).std() * np.sqrt(252)
    ax.plot(roll.index, roll.values, color=INK, lw=1)
    ax.axhline(0, color=BENCH, lw=0.8)
    ax.set_ylabel("Rolling 1y Sharpe")

    ax = fig.add_subplot(gs[3, 0])
    monthly = (1 + r).resample("ME").prod() - 1
    table = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    lim = max(abs(np.nanmin(table.values)), abs(np.nanmax(table.values)), 1e-6)
    im = ax.imshow(table.values * 100, cmap="RdYlGn", vmin=-lim * 100, vmax=lim * 100, aspect="auto")
    ax.set_yticks(range(len(table.index)), table.index, fontsize=7)
    ax.set_xticks(range(12), list("JFMAMJJASOND"))
    ax.set_title("Monthly returns %", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax = fig.add_subplot(gs[3, 1])
    yearly = (1 + r).resample("YE").prod() - 1
    ax.bar(yearly.index.year, yearly.values * 100, color=[ACCENT if v >= 0 else "#d1453b" for v in yearly])
    ax.set_title("Calendar-year return %", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[4, 0])
    w = result.weights.loc[:, result.weights.abs().max() > 0.01]
    if not w.empty:
        ax.stackplot(w.index, w.T.values, labels=w.columns, alpha=0.85)
        ax.set_ylim(0, max(1.0, w.sum(axis=1).max()))
        if w.shape[1] <= 14:
            ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper left")
    ax.set_title("Portfolio weights", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[4, 1])
    ax.axis("off")
    m = format_metrics(result.metrics(benchmark, n_trials))
    keys = ["cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "psr",
            "deflated_sharpe", "annual_turnover", "annual_cost_drag", "avg_holding_days",
            "avg_positions", "n_trades", "bench_cagr", "beta", "information_ratio"]
    rows = [(k, m[k]) for k in keys if k in m]
    ax.table(cellText=rows, colWidths=[0.55, 0.35], loc="upper left", edges="horizontal").scale(1, 1.25)
    ax.set_title("Key statistics", loc="left", fontsize=10)

    for a in fig.axes:
        a.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig


def save_run(result, strategy_name: str, params: dict, runs_dir: str | Path, universe: str = "",
             benchmark: pd.Series | None = None, note: str = "") -> Path:
    """Save everything about a run and append it to runs/index.csv.

    The index is the honest record of how many variants were tried, which feeds
    the deflated Sharpe ratio.
    """
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    index_path = runs_dir / "index.csv"
    prior = pd.read_csv(index_path) if index_path.exists() else pd.DataFrame()
    n_trials = int((prior["strategy"] == strategy_name).sum()) + 1 if not prior.empty else 1

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = runs_dir / f"{stamp}_{strategy_name}"
    folder.mkdir()
    metrics = result.metrics(benchmark, n_trials)
    (folder / "params.json").write_text(json.dumps(
        {"strategy": strategy_name, "universe": universe, "params": params, "note": note,
         "meta": result.meta}, indent=2, default=str))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    result.equity.to_csv(folder / "equity.csv")
    result.trades.to_csv(folder / "trades.csv", index=False)
    result.weights.to_csv(folder / "weights.csv")
    tearsheet(result, benchmark, title=f"{strategy_name} | {universe}", path=folder / "tearsheet.png",
              n_trials=n_trials)

    row = {"run": folder.name, "strategy": strategy_name, "universe": universe,
           "params": json.dumps(params, default=str), "note": note,
           **{k: metrics.get(k) for k in ["start", "end", "cagr", "sharpe", "max_drawdown",
                                          "annual_turnover", "deflated_sharpe"]}}
    pd.concat([prior, pd.DataFrame([row])], ignore_index=True).to_csv(index_path, index=False)
    return folder
