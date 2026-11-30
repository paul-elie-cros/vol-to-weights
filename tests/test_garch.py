import numpy as np

from voltoweights.garch import fit_garch, forecast_sum_variance


def simulate_garch(omega, alpha, beta, n, seed=1):
    rng = np.random.default_rng(seed)
    s2 = omega / (1 - alpha - beta)
    r = np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    return r


def test_recovers_parameters():
    r = simulate_garch(0.05, 0.08, 0.90, n=8000)
    fit = fit_garch(r)
    assert fit.converged
    assert abs(fit.alpha - 0.08) < 0.03
    assert abs(fit.beta - 0.90) < 0.04


def test_long_horizon_forecast_goes_to_long_run_variance():
    r = simulate_garch(0.05, 0.08, 0.90, n=3000)
    fit = fit_garch(r)
    h = 2000
    assert abs(forecast_sum_variance(fit, h) / h - fit.long_run_var) < 0.05 * fit.long_run_var


def test_one_step_forecast_is_next_variance():
    r = simulate_garch(0.05, 0.08, 0.90, n=2000)
    fit = fit_garch(r)
    assert np.isclose(forecast_sum_variance(fit, 1), fit.next_var)
