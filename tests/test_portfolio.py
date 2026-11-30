import numpy as np

from voltoweights.portfolio import covariance, min_variance


def make_cov(n=6, seed=0):
    rng = np.random.default_rng(seed)
    vols = rng.uniform(0.5, 3.0, n)
    corr = np.full((n, n), 0.3)
    np.fill_diagonal(corr, 1)
    return covariance(vols ** 2, corr)


def test_constraints_hold():
    cov = make_cov()
    w_prev = np.full(6, 1 / 6)
    sol = min_variance(cov, w_prev, cap=0.3, max_turnover=0.2)
    w = sol.weights
    assert np.isclose(w.sum(), 1, atol=1e-6)
    assert w.min() >= -1e-8
    assert w.max() <= 0.3 + 1e-6
    assert np.abs(w - w_prev).sum() <= 0.2 + 1e-6


def test_relaxing_a_constraint_never_raises_variance():
    sol = min_variance(make_cov(), np.full(6, 1 / 6), cap=0.3, max_turnover=0.2)
    assert sol.relax_cost["cap"] >= -1e-9
    assert sol.relax_cost["turnover"] >= -1e-9


def test_dual_is_zero_when_constraint_is_slack():
    # A very loose turnover limit should not bind
    sol = min_variance(make_cov(), np.full(6, 1 / 6), cap=1.0, max_turnover=2.0)
    assert abs(sol.turnover_dual) < 1e-6
    assert np.allclose(sol.cap_dual, 0, atol=1e-6)


def test_dual_matches_finite_difference():
    # Shadow price ~ variance saved by loosening the turnover limit a little
    cov, w0 = make_cov(), np.full(6, 1 / 6)
    a = min_variance(cov, w0, cap=1.0, max_turnover=0.10, relax=False)
    b = min_variance(cov, w0, cap=1.0, max_turnover=0.11, relax=False)
    slope = (a.variance - b.variance) / 0.01
    assert a.turnover_dual > 0
    assert abs(slope - a.turnover_dual) / a.turnover_dual < 0.15
