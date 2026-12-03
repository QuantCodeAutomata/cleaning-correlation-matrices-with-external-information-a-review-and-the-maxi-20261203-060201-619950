"""Risk parity portfolio of Eq. (14), Section 4.1:

    Pi_t propto Sigma_t^{-1} C_t^{-1} e

Custom implementation: Eq. (14) only fixes the direction of the portfolio
(proportional to), not an overall scale; the Sharpe ratio used to compare
estimators (Section 4.3, Table 3) is invariant to any constant scale factor.
To keep the exposure comparable through time, the weights are additionally
scaled, period by period and using only information available at that date,
to a constant ex-ante annualised volatility target
(``src.config.PORTFOLIO_TARGET_VOL_ANNUAL``, not specified by the paper
beyond "proportional to"); this time-varying scalar does not depend on any
realised future return, so it does not introduce look-ahead and does not
change the ranking of estimators by Sharpe ratio when the ex-ante volatility
estimate is itself estimator-dependent only through C_t, as here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def raw_risk_parity_weights(corr: np.ndarray, vol: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    """Un-normalised weights w = Sigma^{-1} C^{-1} e (Eq. (14))."""
    corr_inv_e = np.linalg.solve(corr, exposure)
    return corr_inv_e / vol


def ex_ante_volatility(weights: np.ndarray, corr: np.ndarray, vol: np.ndarray) -> float:
    """Ex-ante portfolio volatility sqrt(w^T Sigma C Sigma w) implied by the
    same volatilities and correlation matrix used to build ``weights``."""
    cov = np.outer(vol, vol) * corr
    variance = weights @ cov @ weights
    assert variance >= -1e-10, "portfolio variance must be non-negative"
    return float(np.sqrt(max(variance, 0.0)))


def risk_parity_portfolio_returns(
    corr_by_date: dict[pd.Timestamp, np.ndarray],
    volatility: pd.DataFrame,
    weekly_returns: pd.DataFrame,
    exposure: np.ndarray,
    target_vol_annual: float,
    periods_per_year: int,
) -> pd.Series:
    """Out-of-sample weekly returns of the risk parity portfolio (Eq. (14)).

    At each date t with a correlation estimate C_t, weights are built from
    C_t and the volatilities v_t (known at t), scaled to a constant ex-ante
    annualised volatility target, and applied to the *next* week's realised
    returns r_{t+1} — preventing look-ahead, since nothing at or after t+1 is
    used to build the weights held over [t, t+1].

    Parameters
    ----------
    corr_by_date:
        Mapping date -> n x n correlation matrix (empirical, RIE- or
        MaxVar-cleaned), estimated using only data up to and including that
        date (:func:`src.correlation.ema_correlation_path`).
    volatility:
        T x n DataFrame of EMA volatilities v_t^j (Eq. (12)), aligned on the
        same dates as ``weekly_returns``.
    weekly_returns:
        T x n DataFrame of realised weekly returns, same dates/columns.
    exposure:
        Length-n vector e (1 for stock indices and bonds, 0 for currencies).
    target_vol_annual:
        Constant ex-ante annualised volatility target.
    periods_per_year:
        Number of return periods per year (52 for weekly returns).

    Returns
    -------
    Series of portfolio returns indexed by the date of the *return*, i.e.
    the weights computed at date t generate the return dated t+1.
    """
    dates = [d for d in weekly_returns.index if d in corr_by_date]
    target_vol_period = target_vol_annual / np.sqrt(periods_per_year)
    port_returns: dict[pd.Timestamp, float] = {}
    for i in range(len(dates) - 1):
        t, t_next = dates[i], dates[i + 1]
        corr_t = corr_by_date[t]
        vol_t = volatility.loc[t].to_numpy()
        if np.any(~np.isfinite(vol_t)) or np.any(vol_t <= 0):
            continue
        w = raw_risk_parity_weights(corr_t, vol_t, exposure)
        ex_ante_vol = ex_ante_volatility(w, corr_t, vol_t)
        if not np.isfinite(ex_ante_vol) or ex_ante_vol <= 0:
            continue
        scale = target_vol_period / ex_ante_vol
        w_scaled = scale * w
        r_next = weekly_returns.loc[t_next].to_numpy()
        if np.any(~np.isfinite(r_next)):
            continue
        port_returns[t_next] = float(w_scaled @ r_next)
    return pd.Series(port_returns).sort_index()
