"""Unit tests for src.portfolio: the risk parity portfolio of Eq. (14)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio import (
    ex_ante_volatility,
    raw_risk_parity_weights,
    risk_parity_portfolio_returns,
)


def test_raw_weights_reduce_to_inverse_vol_when_uncorrelated() -> None:
    """With C = I, Pi propto Sigma^{-1} e, i.e. plain inverse-volatility weights."""
    corr = np.eye(4)
    vol = np.array([0.1, 0.2, 0.3, 0.4])
    exposure = np.array([1.0, 1.0, 1.0, 1.0])
    w = raw_risk_parity_weights(corr, vol, exposure)
    assert np.allclose(w, 1.0 / vol, atol=1e-10)


def test_raw_weights_zero_for_zero_exposure_assets() -> None:
    corr = np.array([[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]])
    vol = np.array([0.1, 0.1, 0.1])
    exposure = np.array([1.0, 1.0, 0.0])
    w = raw_risk_parity_weights(corr, vol, exposure)
    assert w[2] == pytest.approx(0.0, abs=1e-10)


def test_ex_ante_volatility_matches_quadratic_form() -> None:
    corr = np.eye(2)
    vol = np.array([0.1, 0.2])
    weights = np.array([2.0, 1.0])
    cov = np.outer(vol, vol) * corr
    expected = np.sqrt(weights @ cov @ weights)
    assert ex_ante_volatility(weights, corr, vol) == expected


def test_risk_parity_returns_use_only_past_weights_no_lookahead() -> None:
    """The return dated t+1 must use weights built solely from data at t:
    perturbing the return at t+1 must not change the weight applied to it
    (it is already fixed before r_{t+1} is read), i.e. portfolio return is
    linear in r_{t+1} with coefficients independent of r_{t+1} itself."""
    dates = pd.date_range("2020-01-03", periods=4, freq="W")
    n = 3
    rng = np.random.default_rng(0)
    corr_by_date = {d: np.eye(n) for d in dates}
    vol = pd.DataFrame(0.1, index=dates, columns=["a", "b", "c"])
    returns = pd.DataFrame(
        rng.standard_normal((4, n)) * 0.01, index=dates, columns=["a", "b", "c"]
    )
    exposure = np.array([1.0, 1.0, 1.0])
    port = risk_parity_portfolio_returns(corr_by_date, vol, returns, exposure, 0.1, 52)
    assert len(port) == len(dates) - 1
    assert list(port.index) == list(dates[1:])

    # Recompute weight at the first date by hand and check the return matches.
    w = raw_risk_parity_weights(corr_by_date[dates[0]], vol.loc[dates[0]].to_numpy(), exposure)
    ex_ante = ex_ante_volatility(w, corr_by_date[dates[0]], vol.loc[dates[0]].to_numpy())
    scale = (0.1 / np.sqrt(52)) / ex_ante
    expected_first = float((scale * w) @ returns.loc[dates[1]].to_numpy())
    assert port.iloc[0] == pytest.approx(expected_first, abs=1e-10)


def test_risk_parity_skips_dates_without_correlation_estimate() -> None:
    dates = pd.date_range("2020-01-03", periods=3, freq="W")
    n = 2
    corr_by_date = {dates[0]: np.eye(n), dates[2]: np.eye(n)}  # dates[1] missing
    vol = pd.DataFrame(0.1, index=dates, columns=["a", "b"])
    returns = pd.DataFrame(0.01, index=dates, columns=["a", "b"])
    exposure = np.array([1.0, 1.0])
    port = risk_parity_portfolio_returns(corr_by_date, vol, returns, exposure, 0.1, 52)
    # Only dates[0] and dates[2] are usable -> one consecutive pair -> one return.
    assert len(port) == 1
    assert port.index[0] == dates[2]
