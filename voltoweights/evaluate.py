"""Forecast losses and the Diebold-Mariano test."""

import numpy as np
from scipy import stats


def qlike(realized, forecast):
    """QLIKE loss. Robust to noise in the realized variance proxy (Patton, 2011).

    Equal to 0 when forecast == realized, and it punishes under-prediction
    more than over-prediction, which is what you want for risk.
    """
    ratio = np.asarray(realized) / np.asarray(forecast)
    return ratio - np.log(ratio) - 1


def mse(realized, forecast):
    return (np.asarray(realized) - np.asarray(forecast)) ** 2


def diebold_mariano(loss_a, loss_b, lags=1):
    """Test of equal predictive accuracy. Negative statistic = model A does better.

    Uses a Newey-West variance for the mean loss difference. Forecast
    periods do not overlap (one per month), so a short lag is enough.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    n = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        lrv += 2 * w * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(lrv / n)
    pvalue = 2 * (1 - stats.norm.cdf(abs(stat)))
    return float(stat), float(pvalue)
