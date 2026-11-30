"""Volatility forecasters.

Every forecaster is a callable that takes the returns known so far
(a DataFrame, one column per asset, last row = last day we observe)
and returns a Series: the expected sum of squared returns over the
next `horizon` days, in %^2. Nothing else from the future is passed in.
"""

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import HORIZON
from .garch import fit_garch, forecast_sum_variance


class EWMA:
    """RiskMetrics exponential smoothing. Flat forecast: horizon * next variance."""

    name = "EWMA"

    def __init__(self, lam=0.94, window=500, horizon=HORIZON):
        self.lam, self.window, self.horizon = lam, window, horizon

    def __call__(self, hist):
        r = hist.iloc[-self.window:].to_numpy()
        s0 = r[:50].var(axis=0)
        # sigma2_{t+1} = lam * sigma2_t + (1 - lam) * r_t^2
        out = np.empty(r.shape[1])
        for j in range(r.shape[1]):
            path, _ = lfilter([1 - self.lam], [1, -self.lam], r[:, j] ** 2,
                              zi=[self.lam * s0[j]])
            out[j] = path[-1]
        return pd.Series(self.horizon * out, index=hist.columns)


class GARCH:
    """GARCH(1,1) re-estimated on a rolling window at every call."""

    name = "GARCH"

    def __init__(self, window=1000, horizon=HORIZON):
        self.window, self.horizon = window, horizon
        self._last_params = {}  # warm start from last month's estimates
        self.fits = []          # kept so the parameters can be inspected later

    def __call__(self, hist):
        out = {}
        for col in hist.columns:
            r = hist[col].iloc[-self.window:].to_numpy()
            fit = fit_garch(r, start=self._last_params.get(col))
            if not fit.converged:  # retry from default starting values
                fit = fit_garch(r)
            self._last_params[col] = (fit.omega, fit.alpha, fit.beta)
            self.fits.append({"date": hist.index[-1], "asset": col,
                              "alpha": fit.alpha, "beta": fit.beta,
                              "converged": fit.converged})
            out[col] = forecast_sum_variance(fit, self.horizon)
        return pd.Series(out)


class Chronos:
    """Zero-shot forecast from a pre-trained time-series model (Chronos-Bolt).

    The model is not trained or fine-tuned on my data. I give it the log of
    the rolling `horizon`-day average of squared (demeaned) returns, one value
    per day over the last `context` days. Its forecast `horizon` steps ahead is
    the log of the average daily variance over exactly the next month, so
    horizon * exp(forecast) is the same object GARCH forecasts (expected sum of
    squared returns over the month).

    Why not feed raw squared returns? Chronos-Bolt only predicts quantiles, and
    the "mean" returned by `predict_quantiles` is in fact the median. Squared
    returns are so skewed that their median is a fraction of their mean, so
    summing those medians under-forecasts variance by about two thirds. The
    monthly average is far less skewed, and the log keeps the forecast positive.
    I average the predicted quantiles (0.1 to 0.9) of the log level.
    """

    name = "Chronos"
    QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self, model="amazon/chronos-bolt-small", context=512,
                 horizon=HORIZON, pipeline=None):
        import torch

        self.torch = torch
        self.context, self.horizon = context, horizon
        if pipeline is None:  # downloaded from Hugging Face on first use (~200 MB)
            from chronos import BaseChronosPipeline
            pipeline = BaseChronosPipeline.from_pretrained(
                model, device_map="cpu", dtype=torch.float32)
        self.pipeline = pipeline

    def __call__(self, hist):
        window = hist.iloc[-(self.context + self.horizon - 1):]
        sq = (window - window.mean()) ** 2
        monthly = sq.rolling(self.horizon).mean().dropna()  # `context` rows
        x = self.torch.tensor(np.log(monthly.to_numpy().T + 1e-12),
                              dtype=self.torch.float32)
        quantiles, _ = self.pipeline.predict_quantiles(
            x, prediction_length=self.horizon, quantile_levels=self.QUANTILES)
        # Last step = average over the next `horizon` days; shape (assets, n_quantiles)
        log_level = quantiles[:, -1, :].mean(dim=-1).numpy()
        return pd.Series(self.horizon * np.exp(log_level), index=hist.columns)
