"""Volatility and correlation estimation (Eqs. (12)-(13), Section 4.1).

Custom implementation of the paper's EMA-based volatility and correlation
estimators; no existing library applies the specific recursive EMA defined by
the paper to residual returns rescaled by their own EMA volatility, so this
is coded directly from the equations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema_volatility(returns: pd.DataFrame, eta: float) -> pd.DataFrame:
    """Exponential moving average of squared daily returns (Eq. (12)).

        [v_t^j]^2 = (1 - eta) [v_{t-1}^j]^2 + eta [r_t^j]^2

    Parameters
    ----------
    returns:
        T x n DataFrame of daily (simple or log) returns, one column per asset.
    eta:
        EMA parameter (paper's eta = 1/100 for volatility, Eq. (12)).

    Returns
    -------
    T x n DataFrame of estimated volatilities v_t^j, same index/columns as
    ``returns``. The recursion is initialised with the first squared return,
    so the burn-in bias decays as (1-eta)^t.
    """
    assert 0.0 < eta < 1.0, "eta must be in (0, 1)"
    sq = returns.pow(2)
    var = sq.ewm(alpha=eta, adjust=False).mean()
    return np.sqrt(var)


def rescale_returns(returns: pd.DataFrame, volatility: pd.DataFrame) -> pd.DataFrame:
    """Rescale returns by their own lagged EMA volatility: r_hat_t^j = r_t^j / v_{t-1}^j.

    The volatility used to rescale the return at time t is the one estimated
    up to t-1, to avoid using the same day's return in both its own
    normalisation and the correlation update at that date (no look-ahead).
    """
    lagged_vol = volatility.shift(1)
    rescaled = returns / lagged_vol
    return rescaled.iloc[1:]  # first row has no lagged volatility


def ema_correlation_path(rescaled_returns: pd.DataFrame, eta_prime: float) -> dict[pd.Timestamp, np.ndarray]:
    """Recursive EMA correlation estimator (Eq. (13)), evaluated at every date.

        Chat_t^{ij} = (1 - eta') Chat_{t-1}^{ij} + eta' rhat_t^i rhat_t^j
        C_t^{ij} = Chat_t^{ij} / sqrt(Chat_t^{ii} Chat_t^{jj})

    Parameters
    ----------
    rescaled_returns:
        T x n DataFrame of volatility-rescaled (weekly) returns, in
        chronological order.
    eta_prime:
        EMA parameter for the correlation estimator (paper's eta').

    Returns
    -------
    Dict mapping each timestamp in ``rescaled_returns.index`` to the n x n
    normalised correlation matrix C_t estimated up to and including that date.
    """
    assert 0.0 < eta_prime < 1.0, "eta' must be in (0, 1)"
    values = rescaled_returns.to_numpy()
    n = values.shape[1]
    cov_hat = np.zeros((n, n))
    path: dict[pd.Timestamp, np.ndarray] = {}
    for t, date in enumerate(rescaled_returns.index):
        r_t = values[t]
        valid = ~np.isnan(r_t)
        outer = np.outer(r_t, r_t)
        outer = np.where(np.outer(valid, valid), outer, 0.0)
        if t == 0:
            cov_hat = outer.copy()
        else:
            cov_hat = (1.0 - eta_prime) * cov_hat + eta_prime * outer
        diag = np.diag(cov_hat).copy()
        diag[diag <= 0] = np.nan
        denom = np.sqrt(np.outer(diag, diag))
        corr = cov_hat / denom
        np.fill_diagonal(corr, 1.0)
        path[date] = corr
    return path


def final_correlation(rescaled_returns: pd.DataFrame, eta_prime: float) -> np.ndarray:
    """Correlation matrix estimated at the last available date (Eq. (13))."""
    path = ema_correlation_path(rescaled_returns, eta_prime)
    last_date = rescaled_returns.index[-1]
    return path[last_date]
