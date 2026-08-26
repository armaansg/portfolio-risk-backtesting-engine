"""Report generation: charts (PNG) + metrics tables (CSV/markdown) to reports/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: we only write files
import matplotlib.pyplot as plt
import pandas as pd

from quantfolio import risk
from quantfolio.options.backtest import BacktestResult

_PCT_ROWS = {"Annualized return", "Annualized volatility", "Max drawdown"}


def _md_table(s: pd.Series, header: str = "value") -> str:
    """Two-column markdown table from a Series (avoids the tabulate dep)."""
    w = max(len(str(k)) for k in s.index)
    lines = [f"| {'metric'.ljust(w)} | {header} |", f"|{'-' * (w + 2)}|{'-' * (len(header) + 2)}|"]
    lines += [f"| {str(k).ljust(w)} | {v} |" for k, v in s.items()]
    return "\n".join(lines) + "\n"


def _fmt(metrics: pd.Series) -> pd.Series:
    return pd.Series({
        k: (f"{v:.2%}" if k in _PCT_ROWS else f"{v:.2f}")
        for k, v in metrics.items()
    })


def portfolio_report(history: pd.DataFrame, bench_rets: pd.Series,
                     out_dir: str | Path = "reports", rf_annual: float = 0.0,
                     name: str = "portfolio") -> Path:
    """Equity curve + drawdown chart and metrics table for a portfolio history
    (as produced by quantfolio.portfolio.portfolio_history)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rets = history["ret"].dropna()

    metrics = risk.summary(rets, bench_rets, rf_annual)
    metrics_fmt = _fmt(metrics)
    metrics_fmt.to_csv(out / f"{name}_metrics.csv", header=["value"])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    (1 + rets).cumprod().plot(ax=ax1, label="Portfolio")
    (1 + bench_rets.reindex(rets.index).dropna()).cumprod().plot(
        ax=ax1, label="Benchmark", alpha=0.7)
    ax1.set_title(f"{name} — growth of $1 (flow-adjusted)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    dd = risk.drawdown_series(rets)
    ax2.fill_between(dd.index, dd, 0, alpha=0.4)
    ax2.set_title("Drawdown")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    chart = out / f"{name}_report.png"
    fig.savefig(chart, dpi=150)
    plt.close(fig)

    md = out / f"{name}_metrics.md"
    md.write_text(_md_table(metrics_fmt))
    return chart


def backtest_report(result: BacktestResult, out_dir: str | Path = "reports",
                    name: str | None = None) -> Path:
    """Strategy-vs-buy-and-hold chart and trade stats for a BacktestResult."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = name or result.params.get("strategy", "backtest")

    fig, ax = plt.subplots(figsize=(10, 5))
    result.equity.plot(ax=ax, label=name)
    result.benchmark.plot(ax=ax, label="Buy & hold underlying", alpha=0.7)
    ax.set_title(f"{name} — cumulative P&L per share (synthetic BS pricing)")
    ax.set_ylabel("P&L ($/share)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    chart = out / f"{name}_backtest.png"
    fig.savefig(chart, dpi=150)
    plt.close(fig)

    t = result.trades
    if not t.empty:
        stats = pd.Series({
            "trades": len(t),
            "win rate": f"{(t['pnl'] > 0).mean():.1%}",
            "avg P&L/share": f"{t['pnl'].mean():.2f}",
            "total P&L/share": f"{t['pnl'].sum():.2f}",
            "final equity/share": f"{result.equity.iloc[-1]:.2f}",
            "buy&hold P&L/share": f"{result.benchmark.iloc[-1]:.2f}",
        })
        t.to_csv(out / f"{name}_trades.csv", index=False)
        (out / f"{name}_stats.md").write_text(_md_table(stats))
    return chart
