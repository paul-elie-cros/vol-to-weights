"""Minimum-variance portfolio with constraints, and what each constraint costs.

    min  w' S w
    s.t. sum(w) = 1          (budget)
         w >= 0              (long only)
         w <= cap            (no asset above `cap`)
         |w - w_prev|_1 <= T (turnover limit)

Two ways to read the cost of a constraint:
  * its dual variable (shadow price): how much the minimum variance would
    fall if the limit were loosened by one unit;
  * the "relaxation cost": solve again without the constraint and compare
    the variances. Less elegant, but it measures the whole effect, not
    only the marginal one.
"""

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np


def covariance(horizon_var, corr):
    """S = D R D, with D the forecast vols and R a correlation matrix."""
    d = np.sqrt(np.asarray(horizon_var))
    return d[:, None] * np.asarray(corr) * d[None, :]


@dataclass
class Solution:
    weights: np.ndarray
    variance: float
    cap_dual: np.ndarray            # one per asset, > 0 when the cap binds
    turnover_dual: float            # > 0 when the turnover limit binds
    relax_cost: dict = field(default_factory=dict)


def _solve(cov, w_prev, cap, max_turnover):
    n = cov.shape[0]
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0]
    cap_con = w <= cap if cap is not None else None
    to_con = (cp.norm1(w - w_prev) <= max_turnover
              if (max_turnover is not None and w_prev is not None) else None)
    cons += [c for c in (cap_con, to_con) if c is not None]

    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), cons)
    prob.solve(solver=cp.CLARABEL)
    if w.value is None:
        raise RuntimeError(f"solver failed: {prob.status}")
    return w.value, prob.value, cap_con, to_con


def min_variance(cov, w_prev=None, cap=0.25, max_turnover=0.30, relax=True):
    cov = 0.5 * (cov + cov.T)
    w, var, cap_con, to_con = _solve(cov, w_prev, cap, max_turnover)

    n = cov.shape[0]
    cap_dual = np.asarray(cap_con.dual_value) if cap_con is not None else np.zeros(n)
    to_dual = float(to_con.dual_value) if to_con is not None else 0.0

    sol = Solution(np.clip(w, 0, None), float(var), cap_dual, to_dual)
    if relax:
        _, var_nocap, _, _ = _solve(cov, w_prev, None, max_turnover)
        _, var_noto, _, _ = _solve(cov, w_prev, cap, None)
        sol.relax_cost = {"cap": var - var_nocap, "turnover": var - var_noto}
    return sol
