"""If I scramble everything after a rebalancing date, the decisions taken
on that date must not change. That is the simplest check that no model
peeks at future data."""

import numpy as np

from voltoweights.backtest import run_backtest
from voltoweights.data import simulate_returns
from voltoweights.forecasts import EWMA, GARCH


def test_future_data_does_not_change_first_decision():
    r = simulate_returns(n_assets=4, n_days=700, seed=3)
    first = 600

    scrambled = r.copy()
    rng = np.random.default_rng(0)
    scrambled.iloc[first:] = rng.normal(0, 5, size=scrambled.iloc[first:].shape)

    kw = dict(warmup=first, corr_window=200, cap=0.5, relax=False)
    a = run_backtest(r, [EWMA(), GARCH(window=500)], **kw)
    b = run_backtest(scrambled, [EWMA(), GARCH(window=500)], **kw)

    d0 = a.forecasts["date"].iloc[0]
    fa = a.forecasts[a.forecasts["date"] == d0]["forecast"].to_numpy()
    fb = b.forecasts[b.forecasts["date"] == d0]["forecast"].to_numpy()
    assert np.allclose(fa, fb)

    wa = a.weights[a.weights["date"] == d0]["weight"].to_numpy()
    wb = b.weights[b.weights["date"] == d0]["weight"].to_numpy()
    assert np.allclose(wa, wb, atol=1e-6)

    # ...while the realized variance, which is in the future, does change
    ra = a.forecasts[a.forecasts["date"] == d0]["realized"].to_numpy()
    rb = b.forecasts[b.forecasts["date"] == d0]["realized"].to_numpy()
    assert not np.allclose(ra, rb)
