"""Loading prices (Yahoo Finance) or simulating a market for offline tests."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

# Nine US sector ETFs plus long and medium Treasuries and gold.
# All of them exist since late 2004, so the sample starts in 2006.
TICKERS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
           "TLT", "IEF", "GLD"]


def load_prices(tickers=TICKERS, start="2006-01-01", cache="data/prices.csv"):
    """Adjusted close prices, downloaded once and then read from a CSV cache."""
    tickers = list(tickers)
    cache = Path(cache)
    if cache.exists():
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
        if not prices.empty and set(tickers) <= set(prices.columns):
            return prices[tickers]
        cache.unlink()  # empty or incomplete file left by a failed download

    import yfinance as yf  # only needed the first time

    # yfinance keeps a small SQLite cache. With its default threaded download
    # it sometimes fails on Windows with "database is locked", so I put the
    # cache in the project folder and download one ticker at a time.
    cache.parent.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache.parent / "yf-cache"))

    series = {}
    for t in tickers:
        for _ in range(3):
            raw = yf.download(t, start=start, auto_adjust=True,
                              progress=False, threads=False)
            if not raw.empty:
                close = raw["Close"]
                series[t] = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Could not download {t} from Yahoo Finance. "
                               "Wait a few minutes and run again.")

    prices = pd.DataFrame(series)[tickers].dropna()
    prices.to_csv(cache)
    return prices


def log_returns(prices):
    """Daily log returns in percent (GARCH estimation behaves better in %)."""
    return 100 * np.log(prices).diff().dropna()


def simulate_returns(n_assets=6, n_days=2500, seed=0):
    """A fake market where each asset follows its own GARCH(1,1).

    Shocks are Student-t (5 df) with a constant correlation of 0.3.
    Used by the tests and by `run.py --simulate`, so the whole pipeline
    can run without an internet connection.
    """
    rng = np.random.default_rng(seed)
    corr = np.full((n_assets, n_assets), 0.3)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)

    df = 5
    z = rng.standard_t(df, size=(n_days, n_assets)) @ chol.T
    z /= np.sqrt(df / (df - 2))  # unit variance

    # Different persistence and long-run vol for each asset
    alpha = rng.uniform(0.04, 0.12, n_assets)
    beta = rng.uniform(0.82, 0.93, n_assets)
    beta = np.minimum(beta, 0.985 - alpha)
    long_run_var = rng.uniform(0.3, 4.0, n_assets)  # daily variance in %^2
    omega = long_run_var * (1 - alpha - beta)

    sigma2 = long_run_var.copy()
    r = np.empty((n_days, n_assets))
    for t in range(n_days):
        r[t] = np.sqrt(sigma2) * z[t]
        sigma2 = omega + alpha * r[t] ** 2 + beta * sigma2

    index = pd.bdate_range("2010-01-04", periods=n_days)
    columns = [f"A{i + 1}" for i in range(n_assets)]
    return pd.DataFrame(r, index=index, columns=columns)