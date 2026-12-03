"""Unit tests for src.correlation: EMA volatility and correlation estimators
(Eq. (12)-(13))."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.correlation import (
    ema_correlation_path,
    ema_volatility,
    final_correlation,
    rescale_returns,
)


def _returns_df(seed: int, T: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=T, freq="D")
    data = rng.standard_normal((T, n)) * 0.01
    return pd.DataFrame(data, index=dates, columns=[f"a{i}" for i in range(n)])


def test_ema_volatility_matches_recursion_by_hand() -> None:
    returns = _returns_df(0, 5, 2)
    eta = 0.25
    vol = ema_volatility(returns, eta)
    assert vol.shape == returns.shape
    # Manual recursion check for column 0.
    sq = returns.iloc[:, 0].pow(2).to_numpy()
    var = np.empty(5)
    var[0] = sq[0]
    for t in range(1, 5):
        var[t] = (1 - eta) * var[t - 1] + eta * sq[t]
    assert np.allclose(vol.iloc[:, 0].to_numpy(), np.sqrt(var), atol=1e-12)


def test_ema_volatility_positive_and_rejects_bad_eta() -> None:
    returns = _returns_df(1, 20, 3)
    vol = ema_volatility(returns, 0.1)
    assert np.all(vol.to_numpy() >= 0.0)
    try:
        ema_volatility(returns, 1.5)
        raise AssertionError("expected AssertionError for eta outside (0,1)")
    except AssertionError:
        pass


def test_rescale_returns_uses_lagged_volatility_no_lookahead() -> None:
    returns = _returns_df(2, 10, 2)
    vol = ema_volatility(returns, 0.2)
    rescaled = rescale_returns(returns, vol)
    # First row dropped (no lagged vol); length T-1.
    assert len(rescaled) == len(returns) - 1
    # Check rescaling uses vol at t-1, not t.
    expected = returns.iloc[1] / vol.iloc[0]
    assert np.allclose(rescaled.iloc[0].to_numpy(), expected.to_numpy())


def test_ema_correlation_path_unit_diagonal_and_valid_corr() -> None:
    returns = _returns_df(3, 60, 4)
    vol = ema_volatility(returns, 0.1)
    rescaled = rescale_returns(returns, vol)
    path = ema_correlation_path(rescaled, 0.05)
    assert len(path) == len(rescaled)
    for date, corr in path.items():
        assert corr.shape == (4, 4)
        assert np.allclose(np.diag(corr), 1.0, atol=1e-8)
        assert np.allclose(corr, corr.T, atol=1e-10)
        assert np.all(np.abs(corr) <= 1.0 + 1e-8)


def test_final_correlation_is_last_date_of_path() -> None:
    returns = _returns_df(4, 30, 3)
    vol = ema_volatility(returns, 0.1)
    rescaled = rescale_returns(returns, vol)
    path = ema_correlation_path(rescaled, 0.1)
    final = final_correlation(rescaled, 0.1)
    assert np.allclose(final, path[rescaled.index[-1]])


def test_ema_correlation_path_converges_to_population_structure() -> None:
    """With enough observations drawn from a known correlated population, the
    EMA correlation estimate at the last date should be close to the true
    correlation (no look-ahead, consistent estimator for small eta')."""
    rng = np.random.default_rng(5)
    n, T = 3, 3000
    true_corr = np.array([[1.0, 0.6, 0.0], [0.6, 1.0, 0.0], [0.0, 0.0, 1.0]])
    chol = np.linalg.cholesky(true_corr)
    data = rng.standard_normal((T, n)) @ chol.T
    dates = pd.date_range("2000-01-01", periods=T, freq="D")
    returns = pd.DataFrame(data, index=dates, columns=["a", "b", "c"])
    vol = ema_volatility(returns, 1.0 / 100)
    rescaled = rescale_returns(returns, vol)
    final = final_correlation(rescaled, 1.0 / 250)
    assert np.allclose(final, true_corr, atol=0.15)
