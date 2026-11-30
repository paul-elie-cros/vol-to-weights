"""Summary tables and two plots from a BacktestResult."""

import numpy as np
import pandas as pd

from .evaluate import diebold_mariano, mse, qlike


def forecast_table(res, benchmark="GARCH"):
    fc = res.forecasts.copy()
    fc["qlike"] = qlike(fc["realized"], fc["forecast"])
    fc["mse"] = mse(fc["realized"], fc["forecast"])
    table = fc.groupby("model")[["qlike", "mse"]].mean()

    # DM test on the cross-sectional average loss of each month
    monthly = fc.groupby(["date", "model"])["qlike"].mean().unstack()
    if benchmark in monthly:
        for m in monthly.columns:
            if m == benchmark:
                continue
            stat, p = diebold_mariano(monthly[m], monthly[benchmark])
            table.loc[m, f"DM vs {benchmark}"] = stat
            table.loc[m, "p-value"] = p
    return table


def _vol_points(var, cost, horizon):
    """Annualized vol (in % points) given up because of a constraint."""
    k = 252 / horizon
    return np.sqrt(k * var) - np.sqrt(k * (var - cost).clip(lower=0))


def portfolio_table(res, horizon=21):
    r = res.returns
    c = res.constraints.copy()
    c["cap_pts"] = _vol_points(c["predicted_var"], c["cap_cost"], horizon)
    c["turnover_pts"] = _vol_points(c["predicted_var"], c["turnover_cost"], horizon)
    g = c.groupby("model")
    table = pd.DataFrame({
        "realized vol (ann. %)": r.std() * np.sqrt(252),
        "predicted vol (ann. %)": g["predicted_var"].mean().pow(0.5) * np.sqrt(252 / horizon),
        "avg turnover": g["turnover"].mean(),
        "turnover binds (% months)": 100 * g["turnover_binds"].mean(),
        "assets at cap (avg)": g["n_capped"].mean(),
        "vol cost of cap (pts)": g["cap_pts"].mean(),
        "vol cost of turnover limit (pts)": g["turnover_pts"].mean(),
    })
    return table


def weight_gap(res, benchmark="GARCH"):
    """Average L1 distance between each model's weights and the benchmark's."""
    w = res.weights.pivot_table(index=["date", "asset"], columns="model", values="weight")
    return {m: float(w[m].sub(w[benchmark]).abs().groupby("date").sum().mean())
            for m in w.columns if m != benchmark}


def plots(res, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = res.constraints

    fig, ax = plt.subplots(figsize=(9, 3.5))
    for m, d in c.groupby("model"):
        ax.plot(d["date"], d["turnover_dual"], label=m, lw=1)
    ax.set_title("Shadow price of the turnover limit")
    ax.set_ylabel("dual value")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{outdir}/turnover_dual.png", dpi=130)

    models = list(res.weights["model"].unique())
    shown = "GARCH" if "GARCH" in models else models[0]
    w = res.weights[res.weights["model"] == shown]
    wide = w.pivot(index="date", columns="asset", values="weight")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.stackplot(wide.index, wide.T.to_numpy(), labels=wide.columns)
    ax.set_title(f"Weights over time ({shown} forecasts)")
    ax.set_ylim(0, 1)
    ax.legend(ncol=6, fontsize=7, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(f"{outdir}/weights.png", dpi=130)
    plt.close("all")
