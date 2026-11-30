"""Monthly walk-forward loop.

At each rebalancing date t:
  1. each model sees returns up to t-1 only and forecasts the next 21 days;
  2. the covariance matrix is D R D, where R is the same 1-year rolling
     correlation for every model, so only the volatility forecast differs;
  3. a minimum-variance portfolio is solved under constraints, starting
     from that model's own previous weights (turnover is path dependent);
  4. the portfolio is held for 21 days and its realized returns are stored.
Rebalancing dates are 21 days apart, so forecast periods never overlap.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import HORIZON
from .portfolio import covariance, min_variance


@dataclass
class BacktestResult:
    forecasts: pd.DataFrame     # date, model, asset, forecast, realized
    weights: pd.DataFrame       # date, model, asset, weight
    constraints: pd.DataFrame   # date, model, n_capped, turnover_dual, costs...
    returns: pd.DataFrame       # daily portfolio returns, one column per model


def run_backtest(returns, models, warmup=1000, corr_window=252,
                 cap=0.25, max_turnover=0.30, horizon=HORIZON, relax=True,
                 verbose=False):
    n_assets = returns.shape[1]
    assets = list(returns.columns)
    w_prev = {m.name: np.full(n_assets, 1 / n_assets) for m in models}

    fc_rows, w_rows, c_rows = [], [], []
    port = {m.name: [] for m in models}
    dates = []

    starts = range(warmup, len(returns) - horizon + 1, horizon)
    for i, t in enumerate(starts):
        hist = returns.iloc[:t]                  # known at the decision
        future = returns.iloc[t:t + horizon]     # what actually happens next
        date = returns.index[t]
        realized = (future ** 2).sum()
        corr = hist.iloc[-corr_window:].corr().to_numpy()

        for m in models:
            f = m(hist)[assets]
            for a in assets:
                fc_rows.append((date, m.name, a, f[a], realized[a]))

            sol = min_variance(covariance(f.to_numpy(), corr), w_prev[m.name],
                               cap=cap, max_turnover=max_turnover, relax=relax)
            turnover = np.abs(sol.weights - w_prev[m.name]).sum()
            w_prev[m.name] = sol.weights

            for a, w in zip(assets, sol.weights):
                w_rows.append((date, m.name, a, w))
            c_rows.append({
                "date": date, "model": m.name,
                "predicted_var": sol.variance,
                "n_capped": int(np.sum(sol.weights > cap - 1e-4)),
                "turnover": turnover,
                "turnover_binds": bool(turnover > max_turnover - 1e-4),
                "cap_dual_sum": float(np.sum(sol.cap_dual)),
                "turnover_dual": sol.turnover_dual,
                "cap_cost": sol.relax_cost.get("cap", np.nan),
                "turnover_cost": sol.relax_cost.get("turnover", np.nan),
            })
            # Daily portfolio return: weights times log returns. Weights drift
            # a little inside the month; I ignore that (and trading costs).
            port[m.name].append(future.to_numpy() @ sol.weights)

        dates.append(future.index)
        if verbose and i % 12 == 0:
            print(f"  {date.date()}  ({i + 1}/{len(starts)})")

    idx = dates[0].append(dates[1:]) if len(dates) > 1 else dates[0]
    port_df = pd.DataFrame({k: np.concatenate(v) for k, v in port.items()}, index=idx)

    return BacktestResult(
        forecasts=pd.DataFrame(fc_rows, columns=["date", "model", "asset",
                                                  "forecast", "realized"]),
        weights=pd.DataFrame(w_rows, columns=["date", "model", "asset", "weight"]),
        constraints=pd.DataFrame(c_rows),
        returns=port_df,
    )
