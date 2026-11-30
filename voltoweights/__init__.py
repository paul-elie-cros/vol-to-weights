"""From volatility forecasts to portfolio weights.

Small research project: forecast each asset's volatility with a few models,
turn the forecasts into a minimum-variance portfolio under constraints, and
look at which constraints end up doing the work.
"""

HORIZON = 21  # trading days between two rebalancings (about one month)
