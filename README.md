# vol-to-weights

[![tests](https://github.com/paul-elie-cros/vol-to-weights/actions/workflows/tests.yml/badge.svg)](https://github.com/paul-elie-cros/vol-to-weights/actions/workflows/tests.yml)

Does a better volatility forecast give you a better portfolio, or do the constraints decide most of it?

I started this project at the end of my first semester of the Master's in Economics of Global Risks at TSE. Several courses were asking the same questions from different sides, and I wanted to put them in one piece of code:

- In *Time Series* (M1) and *Finance and Quantitative Risk Analysis* (M2), volatility is the input of almost everything: VaR, Expected Shortfall, position sizing. We spent a lot of time on how to forecast it and very little on what happens downstream.
- In *Market Finance* the portfolio problem is solved with a nice closed form. Real portfolios have caps and turnover limits, and once you add them the solution is a corner most of the time.
- In every economics course a Lagrange multiplier is read as the price of a constraint. I wanted to see that number move over time on a real problem.
- The *Machine Learning* course ended with neural networks. Pre-trained "foundation" models for time series are now available off the shelf, so the obvious question was whether one of them, used as is, can compete with a GARCH.

## What it does

Every month (21 trading days), for 12 ETFs (nine US sectors, two Treasury funds and gold, daily data from 2006):

1. Forecast the variance of each asset over the next month with three models:
   - EWMA (RiskMetrics, lambda = 0.94), the simple benchmark;
   - GARCH(1,1), coded by hand and re-estimated each month on the last 1,000 days;
   - Chronos-Bolt (small), a pre-trained transformer used zero-shot: it gets 512 days of log monthly variance (the rolling 21-day average of squared returns) and forecasts the next month's value. Nothing is trained or fine-tuned on my data.
2. Build a covariance matrix as D R D, where D holds the forecast vols and R is a one-year rolling correlation. R is the same for all three models, so the only thing that differs is the volatility forecast.
3. Solve a minimum-variance portfolio with cvxpy: fully invested, long only, at most 25% per asset, and at most 30% turnover per month (sum of absolute weight changes).
4. Hold it for a month, then compare what each model predicted with what happened.

Then two questions:

- Which model forecasts realized variance best? I use the QLIKE loss, which is robust to the noise in realized variance (Patton, 2011), and a Diebold-Mariano test against GARCH.
- What does each constraint cost? I read it in two ways: the dual variable from the solver, and the variance you would save by solving again without that constraint. Both are reported per month, in points of annualized volatility.

## Results

202 monthly rebalancings, from December 2009 to October 2026 (the first four years of data are only used to estimate the models).

GARCH gives the best variance forecasts. EWMA and Chronos are both significantly worse on QLIKE (Diebold-Mariano p = 0.03 and p < 0.001). Used zero-shot, the pre-trained model gets close to EWMA but does not beat a GARCH(1,1) estimated on the asset itself. Yet the portfolios end up almost the same: realized volatility is 7.00% with GARCH, 7.01% with EWMA and 7.10% with Chronos, even though the weights differ by about 0.25 (sum of absolute differences) each month. Most of what the portfolio looks like is decided by the constraints. The 25% cap costs about 0.4 to 0.5 points of annualized volatility. The turnover limit binds often (31% of months with GARCH, 79% with Chronos, whose noisier forecasts ask for more trading) but costs ten times less, 0.03 to 0.10 points.

| model   | QLIKE | DM vs GARCH (p) | realized vol | predicted vol | turnover binds | cost of cap | cost of turnover limit |
|:--------|------:|----------------:|-------------:|--------------:|---------------:|------------:|-----------------------:|
| GARCH   | 0.255 |               – |        7.00% |         6.38% |            31% |    0.53 pts |               0.03 pts |
| EWMA    | 0.293 |    2.22 (0.027) |        7.01% |         6.24% |            55% |    0.48 pts |               0.04 pts |
| Chronos | 0.333 |   3.65 (<0.001) |        7.10% |         6.16% |            79% |    0.38 pts |               0.10 pts |

All three underestimate the realized volatility of their own portfolio, by 0.6 to 0.9 points. Part of this is the usual optimism of a minimum-variance portfolio, which loads on the assets whose risk is underestimated. The correlation matrix is the same for every model, so it cannot be the reason one model does better than another.

The full tables are in [`results/summary.md`](results/summary.md), and the two plots are `results/weights.png` and `results/turnover_dual.png`.

## Running it

```bash
pip install -r requirements.txt
python run.py --no-chronos    # EWMA and GARCH only, about a minute
```

For the Chronos forecasts you also need PyTorch (the CPU version is enough) and the `chronos-forecasting` package. The model weights (about 200 MB) are downloaded from Hugging Face the first time.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install chronos-forecasting
python run.py
```

`python run.py --simulate --no-chronos --out results_sim` runs everything on a fake market where every asset follows a known GARCH(1,1). It needs no internet, finishes in a few seconds and writes to `results_sim/`, so the real-data results stay untouched. It is a useful sanity check: on that market GARCH should beat EWMA, and it does.

Prices are downloaded once from Yahoo Finance with `yfinance` and cached in `data/prices.csv`.

## Tests

```bash
pytest
```

- the GARCH estimator recovers known parameters on simulated data, and its long-horizon forecast converges to the long-run variance;
- the optimizer respects every constraint, and the dual of the turnover limit matches a finite-difference estimate (loosen the limit a little and see how much variance you save);
- no look-ahead: if I scramble all the data after a rebalancing date, the forecasts and weights chosen on that date do not change;
- the Chronos wrapper is tested with a fake model (skipped if torch is not installed).

## Choices I made, and their limits

- Squared daily returns are a noisy proxy for variance. Summing them over 21 days helps, and QLIKE is designed for this case, but intraday data would give a cleaner realized variance.
- Chronos-Bolt only predicts quantiles, and the "mean" it returns is actually the median. My first version fed it raw squared returns and summed those medians. Squared returns are so skewed that this under-forecast variance by about two thirds (QLIKE 1.71). Feeding the log of the monthly average instead fixes the bias (the forecasts are now about 7% low on average). It is still one choice among several, and others (log absolute returns, a longer context, a bigger model) could change the result.
- Portfolio returns use fixed weights over the month and ignore trading costs. The turnover limit is a crude stand-in for those costs.
- One correlation matrix for every model keeps the comparison clean, but it means correlation risk is not forecast at all. A DCC model would be the natural next step. I will see multivariate volatility models in *Financial Econometrics* next term and would like to come back to this then.

## Layout

```
voltoweights/
  data.py        prices from Yahoo Finance, or a simulated GARCH market
  garch.py       GARCH(1,1) by quasi maximum likelihood
  forecasts.py   EWMA, GARCH and Chronos forecasters (same interface)
  portfolio.py   minimum-variance problem, duals and relaxation costs
  backtest.py    the monthly walk-forward loop
  evaluate.py    QLIKE, MSE, Diebold-Mariano
  report.py      tables and plots
run.py           runs everything and writes results/
tests/
```

Paul Cros, Toulouse School of Economics
