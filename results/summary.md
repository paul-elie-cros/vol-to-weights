# Results (real data)

Cap 25% per asset, turnover limit 30% per month.

## Forecast accuracy

| model   |   qlike |     mse |   DM vs GARCH |   p-value |
|:--------|--------:|--------:|--------------:|----------:|
| Chronos |   0.333 | 7638.49 |         3.646 |     0     |
| EWMA    |   0.293 | 4760.64 |         2.217 |     0.027 |
| GARCH   |   0.255 | 3943.73 |       nan     |   nan     |

## Portfolios

|         |   realized vol (ann. %) |   predicted vol (ann. %) |   avg turnover |   turnover binds (% months) |   assets at cap (avg) |   vol cost of cap (pts) |   vol cost of turnover limit (pts) |
|:--------|------------------------:|-------------------------:|---------------:|----------------------------:|----------------------:|------------------------:|-----------------------------------:|
| Chronos |                   7.099 |                    6.155 |          0.285 |                      78.713 |                 1.698 |                   0.383 |                              0.099 |
| EWMA    |                   7.006 |                    6.243 |          0.248 |                      54.95  |                 1.752 |                   0.478 |                              0.038 |
| GARCH   |                   7     |                    6.377 |          0.22  |                      31.188 |                 1.708 |                   0.525 |                              0.028 |

## Weight gap vs GARCH

|         |   avg |w - w_GARCH| |
|:--------|--------------------:|
| Chronos |               0.258 |
| EWMA    |               0.24  |
