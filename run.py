"""Run the whole study and write the results to results/.

    python run.py                 # real data (downloads once from Yahoo Finance)
    python run.py --no-chronos    # skip the pre-trained model (no torch needed)
    python run.py --simulate      # fake GARCH market, runs offline in a minute
"""

import argparse
from pathlib import Path

import pandas as pd

from voltoweights import data
from voltoweights.backtest import run_backtest
from voltoweights.forecasts import EWMA, GARCH
from voltoweights.report import forecast_table, plots, portfolio_table, weight_gap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--no-chronos", action="store_true")
    p.add_argument("--cap", type=float, default=0.25)
    p.add_argument("--turnover", type=float, default=0.30)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    if args.simulate:
        returns = data.simulate_returns()
        print(f"Simulated market: {returns.shape[1]} assets, {len(returns)} days")
    else:
        returns = data.log_returns(data.load_prices())
        print(f"Data: {returns.shape[1]} assets, "
              f"{returns.index[0].date()} to {returns.index[-1].date()}")

    models = [EWMA(), GARCH()]
    if not args.no_chronos:
        from voltoweights.forecasts import Chronos
        models.append(Chronos())

    res = run_backtest(returns, models, cap=args.cap,
                       max_turnover=args.turnover, verbose=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.forecasts.to_csv(out / "forecasts.csv", index=False)
    res.weights.to_csv(out / "weights.csv", index=False)
    res.constraints.to_csv(out / "constraints.csv", index=False)
    res.returns.to_csv(out / "portfolio_returns.csv")
    plots(res, out)

    ft = forecast_table(res)
    pt = portfolio_table(res)
    gap = pd.Series(weight_gap(res), name="avg |w - w_GARCH|")

    pd.set_option("display.width", 120)
    pd.set_option("display.precision", 3)
    print("\nForecast accuracy (lower is better)\n", ft)
    print("\nPortfolios\n", pt)
    print("\nHow far the weights move away from the GARCH portfolio\n", gap)

    with open(out / "summary.md", "w") as f:
        f.write(f"# Results ({'simulated market' if args.simulate else 'real data'})\n\n")
        f.write(f"Cap {args.cap:.0%} per asset, turnover limit {args.turnover:.0%} per month.\n\n")
        f.write("## Forecast accuracy\n\n" + ft.round(3).to_markdown() + "\n\n")
        f.write("## Portfolios\n\n" + pt.round(3).to_markdown() + "\n\n")
        f.write("## Weight gap vs GARCH\n\n" + gap.round(3).to_markdown() + "\n")
    print(f"\nTables and plots written to {out}/")


if __name__ == "__main__":
    main()
