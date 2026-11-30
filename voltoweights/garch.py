"""GARCH(1,1) with Gaussian quasi-likelihood, written by hand.

sigma2_t = omega + alpha * e_{t-1}^2 + beta * sigma2_{t-1}

The variance recursion is a first-order linear filter, so I run it with
scipy.signal.lfilter instead of a Python loop. That makes one fit fast
enough to re-estimate every asset every month.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    mu: float
    next_var: float  # sigma2 for the day after the sample
    converged: bool

    @property
    def persistence(self):
        return self.alpha + self.beta

    @property
    def long_run_var(self):
        return self.omega / (1 - self.persistence)


def variance_path(e, omega, alpha, beta, sigma2_0):
    """sigma2_1..sigma2_{T+1} given residuals e_1..e_T (the last one is the forecast)."""
    x = omega + alpha * e ** 2
    out, _ = lfilter([1.0], [1.0, -beta], x, zi=[beta * sigma2_0])
    return np.concatenate(([sigma2_0], out))


def _neg_loglik(params, e, sigma2_0):
    omega, alpha, beta = params
    s2 = variance_path(e, omega, alpha, beta, sigma2_0)[:-1]
    if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
        return 1e10
    return 0.5 * np.sum(np.log(s2) + e ** 2 / s2)


def fit_garch(r, start=None):
    """Fit on a 1-D array of returns. `start` = (omega, alpha, beta) for a warm start."""
    r = np.asarray(r, dtype=float)
    mu = r.mean()
    e = r - mu
    var = e.var()

    if start is None:
        start = (0.05 * var, 0.08, 0.90)

    res = minimize(
        _neg_loglik,
        x0=np.asarray(start),
        args=(e, var),
        method="SLSQP",
        bounds=[(1e-8, 10 * var), (1e-6, 0.5), (0.0, 0.999)],
        constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}],
    )
    omega, alpha, beta = res.x
    next_var = variance_path(e, omega, alpha, beta, var)[-1]
    return GarchFit(omega, alpha, beta, mu, next_var, bool(res.success))


def forecast_sum_variance(fit, horizon):
    """Expected sum of the next `horizon` daily variances.

    E[sigma2_{t+k}] = lr + (alpha + beta)^(k-1) * (sigma2_{t+1} - lr)
    """
    p = fit.persistence
    lr = fit.long_run_var
    k = np.arange(horizon)
    return float(np.sum(lr + p ** k * (fit.next_var - lr)))
