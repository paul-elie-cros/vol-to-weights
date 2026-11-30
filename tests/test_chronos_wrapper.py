"""Checks the Chronos wrapper with a fake model, so it runs without the
real weights. Skipped if torch is not installed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from voltoweights.data import simulate_returns
from voltoweights.forecasts import Chronos


class FakePipeline:
    """Predicts that each series stays at its last value, for every quantile."""

    def predict_quantiles(self, x, prediction_length, quantile_levels):
        last = x[:, -1:].repeat(1, prediction_length)
        quantiles = last.unsqueeze(-1).repeat(1, 1, len(quantile_levels))
        return quantiles, last


def test_forecast_is_last_monthly_variance():
    r = simulate_returns(n_assets=3, n_days=600)
    model = Chronos(context=512, horizon=21, pipeline=FakePipeline())
    out = model(r)
    window = r.iloc[-(512 + 21 - 1):]
    sq = (window - window.mean()) ** 2
    expected = 21 * sq.iloc[-21:].mean()  # sum of squared returns over the last month
    assert list(out.index) == list(r.columns)
    assert np.allclose(out.to_numpy(), expected.to_numpy(), rtol=1e-4)
