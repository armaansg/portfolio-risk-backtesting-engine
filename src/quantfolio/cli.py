"""quantfolio CLI.

Examples
--------
quantfolio risk --csv data/fixtures/sample_schwab_transactions.csv
quantfolio backtest --ticker AAPL --strategy covered-call --start 2022-01-01
quantfolio backtest --ticker SPY --strategy put-credit-spread --start 2022-01-01
"""

from __future__ import annotations

import argparse
import sys


def _cmd_risk(args: argparse.Namespace) -> None:
    from quantfolio.data.prices import get_prices
    from quantfolio.data.schwab import current_positions, parse_transactions
    from quantfolio.portfolio import portfolio_history
    from quantfolio.report import portfolio_report

    tx = parse_transactions(args.csv)
    hist = portfolio_history(tx, start=args.start, end=args.end)
    bench = get_prices(args.benchmark, start=str(hist.index[0].date()),
                       end=str(hist.index[-1].date()))[args.benchmark].pct_change()
    chart = portfolio_report(hist, bench, out_dir=args.out, rf_annual=args.rf)

    pos = current_positions(tx)
    print(f"Positions: {', '.join(f'{r.symbol}×{r.shares:g}' for r in pos.itertuples())}")
    print(f"Report written: {chart} (+ metrics CSV/MD alongside)")


def _cmd_backtest(args: argparse.Namespace) -> None:
    from quantfolio.data.prices import get_prices
    from quantfolio.options.backtest import covered_call, vertical_spread
    from quantfolio.report import backtest_report

    prices = get_prices(args.ticker, start=args.start, end=args.end)[args.ticker.upper()]
    common = dict(dte=args.dte, r=args.rf, vol_premium=args.vol_premium)
    if args.strategy == "covered-call":
        res = covered_call(prices, target_delta=args.delta, **common)
    elif args.strategy == "put-credit-spread":
        res = vertical_spread(prices, kind="put", side="sell",
                              short_delta=args.delta, width_pct=args.width, **common)
    elif args.strategy == "call-debit-spread":
        res = vertical_spread(prices, kind="call", side="buy",
                              short_delta=args.delta, width_pct=args.width, **common)
    else:  # pragma: no cover — argparse choices guard this
        raise ValueError(args.strategy)

    name = f"{args.ticker.upper()}_{args.strategy.replace('-', '_')}"
    chart = backtest_report(res, out_dir=args.out, name=name)
    t = res.trades
    print(f"{len(t)} trades | win rate {(t['pnl'] > 0).mean():.1%} | "
          f"strategy P&L {res.equity.iloc[-1]:.2f}/share vs "
          f"buy&hold {res.benchmark.iloc[-1]:.2f}/share")
    print("NOTE: options priced synthetically (Black-Scholes on realized vol) — "
          "see README for limitations.")
    print(f"Report written: {chart}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="quantfolio",
                                description="Portfolio risk analytics & options backtesting (local, zero-cost)")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("risk", help="risk report from a Schwab transaction CSV")
    pr.add_argument("--csv", required=True, help="Schwab transaction export CSV")
    pr.add_argument("--benchmark", default="SPY")
    pr.add_argument("--start", default=None)
    pr.add_argument("--end", default=None)
    pr.add_argument("--rf", type=float, default=0.04, help="annual risk-free rate")
    pr.add_argument("--out", default="reports")
    pr.set_defaults(func=_cmd_risk)

    pb = sub.add_parser("backtest", help="backtest an options strategy (synthetic pricing)")
    pb.add_argument("--ticker", required=True)
    pb.add_argument("--strategy", required=True,
                    choices=["covered-call", "put-credit-spread", "call-debit-spread"])
    pb.add_argument("--start", required=True)
    pb.add_argument("--end", default=None)
    pb.add_argument("--delta", type=float, default=0.30, help="target |delta| of (short) leg")
    pb.add_argument("--width", type=float, default=0.05, help="spread width as fraction of spot")
    pb.add_argument("--dte", type=int, default=30, help="days between rolls")
    pb.add_argument("--rf", type=float, default=0.04)
    pb.add_argument("--vol-premium", type=float, default=1.1,
                    help="multiplier on realized vol to approximate IV")
    pb.add_argument("--out", default="reports")
    pb.set_defaults(func=_cmd_backtest)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
